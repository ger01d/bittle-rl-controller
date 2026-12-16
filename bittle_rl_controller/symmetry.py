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


def mirror_policy_obs(obs):
    """Mirror image of a policy observation (..., 39 / 40 / 41)."""
    if obs.shape[-1] not in _OBS_MAPS:
        raise ValueError(f"no mirror map for policy obs size {obs.shape[-1]}")
    perm, sign = _OBS_MAPS[obs.shape[-1]]
    return obs[..., perm] * sign


def mirror_action(act):
    """Mirror image of an action / action mean (..., 13)."""
    return act[..., ACT_PERM]


def mirror_obs_dict(obs):
    """Mirror the policy part of an observation dict; the critic's privileged obs is unused by
    the policy network and passed through unchanged."""
    out = dict(obs)
    out["state"] = mirror_policy_obs(obs["state"])
    return out


def symmetry_loss(policy_apply, normalizer_params, policy_params, obs, action_size=13):
    """Mean over the batch of the squared mirror-equivariance error of the action mean."""
    mu = policy_apply(normalizer_params, policy_params, obs)[..., :action_size]
    mu_m = policy_apply(normalizer_params, policy_params, mirror_obs_dict(obs))[..., :action_size]
    return jp.mean(jp.sum(jp.square(mu - mirror_action(mu_m)), axis=-1))


_ORIGINAL = None


def install(weight, action_size=13):
    """Wrap brax's PPO loss with + weight * L_sym (metric 'sym_loss'). Call before ppo.train()."""
    global _ORIGINAL
    from brax.training.agents.ppo import losses as ppo_losses

    if _ORIGINAL is None:
        _ORIGINAL = ppo_losses.compute_ppo_loss
    original = _ORIGINAL

    @functools.wraps(original)
    def compute_ppo_loss_sym(params, normalizer_params, data, rng, ppo_network, **kwargs):
        loss, metrics = original(params, normalizer_params, data, rng, ppo_network, **kwargs)
        l_sym = symmetry_loss(ppo_network.policy_network.apply, normalizer_params, params.policy,
                              data.observation, action_size)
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
