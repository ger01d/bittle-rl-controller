"""Soft mirror symmetry for the policy (Yu, Turk & Liu 2018, "Learning Symmetric and Low-Energy
Locomotion"): an extra PPO loss term

    L_sym = weight * mean_batch  sum_j ( mu(o)_j - [P mu(M o)]_j )^2

mu = action mean (pre-tanh), M = mirror map of the policy observation, P = mirror map of the
action. The policy is pushed to act mirrored in mirrored states -- no preferred side -- while
time-shifted gaits (a 4-beat walk: the left legs do what the right legs did half a cycle
earlier) stay possible. The network stays one ordinary MLP: export and firmware are unchanged.

Mirror plane = the body's x-z plane (y -> -y):
  * quaternion (w, x, y, z) -> (w, -x, y, -z), roll rate flips
  * joints keep their sign and swap sides: [LFs,LFe,RFs,RFe,LBh,LBk,RBh,RBk] -> [RFs,RFe,LFs,LFe,RBh,RBk,LBh,LBk]
  * gait parameters: step lengths and phase shifts swap sides; heights, T, s, lam stay
  * gait phase: the mirrored gait is the same gait half a cycle later -> sin, cos flip sign
  * command: speed stays, yaw rate flips

Hooked in by wrapping brax.training.agents.ppo.losses.compute_ppo_loss, which
brax/training/agents/ppo/train.py looks up when train() builds its loss -- no copy of brax.
"""
import functools

import jax.numpy as jp
import numpy as np

JOINT_PERM = np.array([2, 3, 0, 1, 6, 7, 4, 5])
LEG_PERM = np.array([1, 0, 3, 2])                      # LF RF LB RB -> RF LF RB LB
# action: [L LF RF LB RB, H_front, H_rear, T, s, lam, dphi LF RF LB RB]
ACT_PERM = np.concatenate([LEG_PERM, [4, 5, 6, 7, 8], 9 + LEG_PERM])
# policy obs (39): quat 4 | angvel 2 | joint pos 8 | joint vel 8 | params 9 | phase sin/cos 2 | dphi 4 | cmd 2
OBS_PERM = np.concatenate([np.arange(6), 6 + JOINT_PERM, 14 + JOINT_PERM, 22 + ACT_PERM[:9], [31, 32],
                           33 + LEG_PERM, [37, 38]])
OBS_SIGN = np.ones(39, np.float32)
OBS_SIGN[[1, 3, 4, 31, 32, 38]] = -1.0                 # quat x, quat z, roll rate, phase sin/cos, yaw rate
# with the body height (command.drop_max_cm > 0, 40 obs): drop at [37], unchanged by the mirror; cmd at [38:40]
OBS_PERM_DROP = np.concatenate([OBS_PERM[:37], [37, 38, 39]])
OBS_SIGN_DROP = np.insert(OBS_SIGN, 37, 1.0)
# with the higher steps (command.lift_max_cm > 0, 41 obs): lift at [38], unchanged too; cmd at [39:41]
OBS_PERM_LIFT = np.concatenate([OBS_PERM_DROP[:38], [38, 39, 40]])
OBS_SIGN_LIFT = np.insert(OBS_SIGN_DROP, 38, 1.0)
_OBS_MAPS = {39: (OBS_PERM, OBS_SIGN), 40: (OBS_PERM_DROP, OBS_SIGN_DROP), 41: (OBS_PERM_LIFT, OBS_SIGN_LIFT)}


def layout_maps(n_params=9, drop=False, lift=False):
    """Mirror maps for an env layout: (obs perm, obs sign, action perm, action sign).
    n_params = 9 gait parameters (+ lean_fwd: unchanged, + lean_side: flips sign, model.ik_lean)."""
    if n_params not in (9, 10, 11):
        raise ValueError(f"no mirror map for {n_params} gait parameters")
    par_perm = np.concatenate([LEG_PERM, [4, 5, 6, 7, 8], np.arange(9, n_params)]).astype(int)
    par_sign = np.ones(n_params, np.float32)
    if n_params == 11:
        par_sign[10] = -1.0                               # lean sideways: the other side
    act_perm = np.concatenate([par_perm, n_params + LEG_PERM])
    act_sign = np.concatenate([par_sign, np.ones(4, np.float32)])
    ph = 22 + n_params                                    # phase sin / cos, then the 4 shifts
    perm = [np.arange(6), 6 + JOINT_PERM, 14 + JOINT_PERM, 22 + par_perm, [ph, ph + 1], ph + 2 + LEG_PERM]
    sign = [np.array([1, -1, 1, -1, -1, 1], np.float32), np.ones(16, np.float32), par_sign, -np.ones(2, np.float32),
            np.ones(4, np.float32)]
    c = ph + 6
    extra = int(drop) + int(lift)                         # drop, lift: unchanged
    perm.append(c + np.arange(extra + 2))
    sign.append(np.array([1.0] * (extra + 1) + [-1.0], np.float32))   # speed stays, yaw rate flips
    return np.concatenate(perm).astype(int), np.concatenate(sign).astype(np.float32), act_perm, act_sign


def paw_layout_maps(drop=False, lift=False, rhythm=False, loop=False, clocks=False):
    """Mirror maps for model.ik_mode "paws": action [paw_x 4, paw_up 4, phase shifts 4],
    obs [head 22, paw_x 4, paw_up 4, phase sin / cos, shifts 4, (drop, lift), cmd 2]. rhythm (model.ik_rhythm): one more
    action at the end and one more obs after the shifts, unchanged by the mirror; model.ik_air_time has the same layout. loop (model.ik_loop): then 4 more of both,
    the positions of the loops, per leg. clocks (model.ik_leg_clocks): sin 4, cos 4 of every leg's phase instead of the shifts; the
    legs swap sides."""
    act_perm = np.concatenate([LEG_PERM, 4 + LEG_PERM, 8 + LEG_PERM, *([[12]] if rhythm else []),
                               *([12 + int(rhythm) + LEG_PERM] if loop else [])])
    s = 36 + 4 * int(clocks)                              # after the shifts or the phases of the legs
    c = s + int(rhythm)
    perm = [np.arange(6), 6 + JOINT_PERM, 14 + JOINT_PERM, 22 + LEG_PERM, 26 + LEG_PERM, [30, 31], 32 + LEG_PERM, *([36 + LEG_PERM] if clocks else []),
            np.arange(s, c), *([c + LEG_PERM] if loop else []), c + 4 * int(loop) + np.arange(int(drop) + int(lift) + 2)]
    sign = np.ones(sum(map(len, perm)), np.float32)
    sign[[1, 3, 4, 30, 31, -1]] = -1.0                    # quat x, quat z, roll rate, phase sin / cos, yaw rate
    return np.concatenate(perm).astype(int), sign, act_perm.astype(int), np.ones(len(act_perm), np.float32)


def env_maps(env):
    """The mirror maps of an env."""
    if env._paw_mode:
        return paw_layout_maps(env._drop_on, env._lift_on, env._rhythm or env._air, env._loop, env._clocks > 0.0)
    return layout_maps(env._ik_npar, env._drop_on, env._lift_on)


def mirror_policy_obs(obs, maps=None):
    """Mirror image of a policy observation (..., 39 / 40 / 41, or any layout with maps = layout_maps(...))."""
    if maps is None:
        if obs.shape[-1] not in _OBS_MAPS:
            raise ValueError(f"no mirror map for policy obs size {obs.shape[-1]}")
        perm, sign = _OBS_MAPS[obs.shape[-1]]
    else:
        perm, sign = maps[0], maps[1]
    return obs[..., perm] * sign


def mirror_action(act, maps=None):
    """Mirror image of an action / action mean (..., 13, or any layout with maps)."""
    if maps is None:
        return act[..., ACT_PERM]
    return act[..., maps[2]] * maps[3]


def mirror_obs_dict(obs, maps=None):
    """Mirror the policy part of an observation dict; the critic's privileged obs is unused by
    the policy network and passed through unchanged."""
    out = dict(obs)
    out["state"] = mirror_policy_obs(obs["state"], maps)
    return out


def symmetry_loss(policy_apply, normalizer_params, policy_params, obs, action_size=13, maps=None):
    """Mean over the batch of the squared mirror-equivariance error of the action mean."""
    mu = policy_apply(normalizer_params, policy_params, obs)[..., :action_size]
    mu_m = policy_apply(normalizer_params, policy_params, mirror_obs_dict(obs, maps))[..., :action_size]
    return jp.mean(jp.sum(jp.square(mu - mirror_action(mu_m, maps)), axis=-1))


_ORIGINAL = None


def install(weight, action_size=13, maps=None):
    """Wrap brax's PPO loss with + weight * L_sym (metric 'sym_loss'). Call before ppo.train().
    maps: layout_maps(...) of the env (None: chosen by the obs size, the layouts without lean)."""
    global _ORIGINAL
    from brax.training.agents.ppo import losses as ppo_losses

    if _ORIGINAL is None:
        _ORIGINAL = ppo_losses.compute_ppo_loss
    original = _ORIGINAL

    @functools.wraps(original)
    def compute_ppo_loss_sym(params, normalizer_params, data, rng, ppo_network, **kwargs):
        loss, metrics = original(params, normalizer_params, data, rng, ppo_network, **kwargs)
        l_sym = symmetry_loss(ppo_network.policy_network.apply, normalizer_params, params.policy,
                              data.observation, action_size, maps)
        metrics = dict(metrics)
        metrics["sym_loss"] = l_sym
        return loss + weight * l_sym, metrics

    ppo_losses.compute_ppo_loss = compute_ppo_loss_sym


def uninstall():
    global _ORIGINAL
    if _ORIGINAL is not None:
        from brax.training.agents.ppo import losses as ppo_losses
        ppo_losses.compute_ppo_loss = _ORIGINAL
        _ORIGINAL = None
