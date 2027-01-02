"""Run configuration. DEFAULTS is the version 1.0 walk with the measured robot model of version 1.2
(configs/bittle_walk.yaml sets the model of 1.0 / 1.1); configs/bittle_crawl.yaml adds the body height (version 1.1),
configs/bittle_step.yaml is the released version 1.2 (pretrained/bittle_step).

A config is a nested dict:
    reward     -- reward weights (env.BittleEnv)
    command    -- walking command sampled during training (speed, curvature, backward)
    model      -- robot model and the IK gait layer
    ppo        -- arguments of brax.training.agents.ppo.train
    network    -- policy / value MLP layout
    symmetry   -- weight of the mirror-symmetry loss (symmetry.py)
    early_stop -- stop collapsed runs early

YAML files may `extends: other.yaml` (relative to the file) and list only what they change.
CLI overrides use dotted keys: `--set ppo.num_timesteps=1000000`.
"""
import copy
import json
import os

DEFAULTS = {
    "description": "bittle_walk: forward 0.03-0.20 m/s, backward 0.03-0.20 m/s, curves R >= 0.4 m",
    "reward": {
        # Speed tracking: tent around the commanded speed (max at the command, 0 at standing and
        # at twice the command), measured along the moving heading reference.
        "fac_vel_tracking": 5.0,
        # Yaw-rate tracking: fac * exp(-(EMA yaw rate - commanded)^2 / sigma^2)
        "fac_yaw_track": 2.0,
        "yaw_track_sigma": 0.08,       # [rad/s]
        "yaw_track_tau_s": 0.25,       # EMA time constant of the body yaw rate [s]
        # Heading error to the reference (yaw^2, clipped to 0.5 rad) and sideways speed^2
        "fac_heading": 50.0,
        "fac_lateral": 10.0,
        "fac_orient_roll": 25.0,       # body roll (up-vector y component squared)
        "fac_slew": 0.016,             # commanded joint speed above slew_limit_deg_s, squared
        "slew_limit_deg_s": 900.0,
        "fac_wobble": 0.0,             # rocking of the body: roll rate^2 + pitch rate^2 [1/(rad/s)^2], less with R2, none with full R2
        "fac_jitter": 0.0,             # back and forth of the servo targets: squared second difference per control step [1/rad^2],
                                       # summed over the joints. 0 = off
        "fac_ik_smooth": 5.0,          # squared step change of the applied gait parameters
        "fac_body_height": 0.0,        # "paws": mean of the four paw heights squared [1/cm^2]: walking lower (or higher)
                                       # than normal costs, a single short leg hardly does. Without it the policy ducks
                                       # by 1.2 cm everywhere
        "fac_clearance": 0.0,          # "paws" on terrain: paws that swing lower than the edges or bumps just ahead of them (Lee et al. 2020);
                                       # mean over the swinging paws, 1 = at least 1 cm too low. Flat ground and smooth slopes cost nothing
        "fac_paw_smooth": 1.0,         # the same for the paw corrections (model.ik_mode "paws")
        # Termination
        "fallen_up_threshold": 0.0,    # body up-vector z below this = fallen
        "fall_cost": 20.0,             # reward on the falling step (not * dt; ~ a good episode)
        "lift_height": 0.008,          # paw height [m] that counts as lifted (critic features)
    },
    "command": {
        "vx_range": [0.03, 0.20],      # forward speed [m/s]
        "resample_s": [2.0, 5.0],      # a new command every U(resample_s) seconds
        "obs_scale": 0.1,              # obs = vx / obs_scale (firmware CMD_OBS_SCALE)
        "curv_max": 2.5,               # curvature kappa ~ U(+-curv_max) [1/m] (+ = left); 0 = straight only
        "p_straight": 0.25,            # probability of kappa = 0
        "yaw_obs_scale": 0.25,         # obs = omega / yaw_obs_scale, omega = kappa * vx
        # Tight turns and turning on the spot: with yaw_max > 0 the turning command is a yaw rate of its own instead of a
        # curvature. |omega| <= yaw_max - yaw_max_per_v * |vx|, with full R2 only yaw_lift_factor of it.
        "yaw_max": 0.0,                # highest yaw rate [rad/s], on the spot; 0 = off (curvature up to curv_max)
        "yaw_max_per_v": 3.5,          # less by this much per m/s [rad/m]
        "yaw_lift_factor": 0.45,
        "p_spin": 0.0,                 # probability of turning on the spot (vx = 0) with +-U(spin_min, yaw_max)
        "spin_min": 0.2,
        "yaw_track_rel": 0.0,          # yaw reward: fast turns may miss by this fraction more
        "vx_back_range": [-0.20, -0.03],   # backward speed [m/s]; [] = forward only
        "p_back": 0.3,                 # probability of a backward command
        "curv_back": True,             # curves also when walking backward
        # Body height (L2 trigger): "drop" = body this much below the default stance. Adds one
        # policy input (40 instead of 39). 0 = off.
        "drop_max_cm": 0.0,            # lowest body position [cm below the default stance]
        "p_drop_zero": 0.35,           # probability of normal height
        "p_drop_full": 0.2,            # probability of the lowest position; else U(0, drop_max_cm)
        "drop_resample_s": [1.0, 4.0],  # a new height every U(...) seconds, independent of the speed command
        # Higher steps (R2 trigger): "lift" = paws this much higher during the swing (front; rear 0.75x).
        # Only at normal height: 0 while the body is lowered. Needs drop_max_cm > 0; adds one more
        # policy input (41). 0 = off.
        "lift_max_cm": 0.0,            # highest step [cm above the normal swing height]
        "p_lift_zero": 0.45,           # probability of normal steps
        "p_lift_full": 0.2,            # probability of the highest steps; else U(0, lift_max_cm)
        "lift_resample_s": [1.0, 4.0],  # a new lift every U(...) seconds, independent of speed and height
        "lift_vx_range": [],           # [min, max] forward speed at full lift [m/s]: the speed range narrows
                                       # linearly with the lift, as the firmware's stick range; [] = off
        "lift_backward": True,         # False: no higher steps while walking backward (firmware: R2 off there)
        "lift_slow_power": 1.0,        # > 1: with higher steps, random forward speeds lean to the slow end of the
                                       # narrowed range (u -> u ** (1 + (p - 1) * lift fraction)); training only
        "p_lift_edges": 0.0,           # > 0: a virtual driver. On paving, cables and stairs (terrain) R2 is fully pulled
                                       # with this probability, else not at all, decided anew every lift_resample_s;
                                       # and the body is not lowered while it is pulled. 0 = R2 ignores the ground
        "lift_from_cm": 0.0,           # > 0: p_lift_edges holds for all rough ground, bumps too, that is at least this high [cm];
                                       # 0: for paving, cables and stairs of any height
    },
    "model": {
        # Robot model = model/bittle.xml (values measured on Bittle, 2026-12-21; see the comment there). Servo: top
        # speed ~1320 deg/s without load (servo test), set to 1000 = forcerange / damping; it slows down over the
        # last 26 deg = forcerange / kp. Versions 1.0 / 1.1 used other values: configs/bittle_walk.yaml.
        "kp": 0.661,                   # servo position gain [N m/rad]
        "forcerange": 0.3,             # servo torque limit [N m] (P1S datasheet)
        "damping": 0.01719,            # joint damping [N m s/rad]
        "armature": 0.00005,           # rotor + gear inertia [kg m^2]
        "frictionloss": 0.02,          # joint friction [N m]
        "battery_pos": [0.0056, -0.0056, -0.015],   # battery in the body frame [m]: placed so that the whole robot's centre
                                       # of gravity is the weighed one (bittle.xml)
        # Soft legs (from finger taps on the standing robot: 0.8 / 0.0005 swings 6 times per second). Sideways: one passive hinge per shoulder / hip, 0 = rigid.
        "leg_flex_stiffness": 0.0,     # [N m/rad]
        "leg_flex_damping": 0.003,     # [N m s/rad]
        "knee_flex_stiffness": 0.0,    # the same at the knee: the shin gives way sideways, 0 = rigid [N m/rad]
        "knee_flex_damping": 0.001,    # [N m s/rad]
        "leg_play_deg": 0.0,           # free play of the shoulder / hip sideways, +- [deg] (a second hinge)
        # Grip. MuJoCo uses the higher value of the two touching geoms, so paw_friction acts only up to
        # floor_friction (measured: Bittle's paws slide at 30 deg -> 0.58 for both).
        "paw_friction": 0.58,
        "floor_friction": 0.58,        # floor and every robot geom except the paws
        # Masses [g] (kitchen scale): main body (plastic, board, 4 shoulder servos) and battery; legs as in bittle.xml.
        # No explicit inertials: brax merges the battery into the main body and must still count it.
        "body_mass_g": 101.0,
        "battery_mass_g": 58.0,
        "cog_offset_mm": [0.0, 0.0],   # fixed shift of the whole robot's centre of gravity from the weighed one in bittle.xml
                                       # (moves the battery) [front-back, sideways (+ = left)] [mm]
        # Angle error of every servo, U(+- this) [deg], drawn once per episode. The policy does not see it.
        "servo_error_deg": 0.0,
        # Centre of gravity of the whole robot: moved by U(+- this) [front-back, sideways] in mm, drawn
        # once per episode (the body's mass moves). The policy does not see it. [0, 0] = off.
        "cog_rand_mm": [0.0, 0.0],
        "control_hz": 50,              # control steps per second (the firmware runs 50)
        "timestep": 0.004,             # physics step [s]; a whole number of them must fit into a control step
        # Friction. The defaults are fast and fine on flat ground, but on slopes the walking robot slips too much: errors of
        # 2.2 cm/s on 6 - 12 degrees against a much finer calculation. bittle_rough_hard (0.002 s, contacts "legs", friction
        # * 1.2): 0.7 cm/s. "elliptic" with 6 / 20 steps is as good, but 4.5 times slower on the GPU.
        "friction_cone": "pyramidal",
        "solver_steps": 4,
        "solver_ls_steps": 8,
        "impratio": 1.0,
        "contacts": "all",             # "legs": only paws and shins touch the ground (half the contacts, faster)
        "act_delay_steps": 2,          # dead time of the joint targets, control steps (20 ms each)
        "act_delay_ms": None,          # the same in ms, rounded to physics steps; replaces act_delay_steps if set
        # What a real Bittle does not have exactly; new for every episode, 0 = off. The policy does not see the values.
        "servo_strength_rand": 0.0,    # torque and top speed of all servos times U(1 +- this) (battery voltage)
        "tilt_bias_deg": 0.0,          # constant error of the measured roll and pitch, U(+- this)
        "tilt_noise_deg": 0.0,         # noise of roll and pitch, standard deviation
        "gyro_noise": 0.0,             # noise of the roll / pitch rates, standard deviation [rad/s]
        "joint_vel_obs": "firmware",   # "firmware": joint-velocity obs from the firmware's actuator
                                       # model of the commands (as on the robot) | "sim": true velocity
        # Default stance [deg] and action range, env joint order [LFs, LFe, RFs, RFe, LBh, LBk, RBh, RBk]
        "default_pose_deg": [51.0, -5.0, 51.0, -5.0, 72.0, 3.0, 72.0, 3.0],
        "joint_range_deg": [40.0, 20.0, 40.0, 20.0, 40.0, 50.0, 40.0, 50.0],
        # IK gait layer (ik_gait_gen): rate limits of the gait parameters and per-leg phase shifts
        "ik_param_rate_s": 0.3,        # time for L, H, T to move through their full range [s]
        "ik_phase_shift": 0.1,         # per-leg phase shift +- this many cycles
        "ik_phase_shift_rate_s": 0.3,  # time for a shift to move through its full range [s]
        "ik_lean": 0,                  # balance parameters of the gait: 0 none, 1 lean forward/backward (paws
                                       # shift +-1.5 cm), 2 + lean sideways (one side +-1 cm lower); firmware IK_LEAN
        # "params": the policy corrects the 9 (+ lean) gait parameters and the 4 phase shifts.
        # "paws": the gait parameters come from the command only; the policy moves every paw forward / back and up / down
        # (also on the ground) and shifts its phase: 4 + 4 + 4 = 12 outputs. Not in the firmware yet.
        "ik_mode": "params",
        "ik_lag": 0.25,                # "paws", basic gait without R2: hind leg this much of a cycle behind the front leg of its side ...
        "ik_lag_gain": 1.0,            # ... and the way per cycle it gives, against 0.25 (0.34: 1.3, much calmer). With R2 always 0.25
        "ik_average": False,           # "paws": the mean of this and the last network output moves the paws: trembling cancels out,
                                       # the corrections come 10 ms later
        "ik_rhythm": False,            # "paws": one more output (rhythm +- 40 %, the step length follows, so the speed stays) and one more input
        "ik_paw_range_cm": 2.0,        # "paws": largest paw correction, both directions
        "ik_march": False,             # "paws": the basic gait only lifts the paws in turn, on the spot (as in Lee et al. 2020); the steps
                                       # forward and back come from the network alone
        "ik_leg_clocks": 0.0,          # > 0, "paws": every leg has its own clock (Lee et al. 2020) and runs up to this share faster or slower than
                                       # the gait: the timing outputs are speeds, the legs can drift apart as far as the network wants. The
                                       # observation has sin / cos of every leg's phase (8) instead of the shifts (4)
        "ik_air_time": False,          # "paws": one more output, the share of the cycle a paw is in the air: 0.25 at 0, up to 0.5 (a trot needs
                                       # about half), at least 0.2. The cycle gets longer with it, so the speed stays (ik_gait_gen.air_time)
        "ik_loop": False,              # "paws": the network shapes the loops and the step clock draws them: its forward outputs are the step
                                       # lengths (+- ik_step_range_cm, < 0 = backward), 4 more outputs how far forward the loops lie (+-
                                       # ik_paw_range_cm). The step lengths of the basic gait are not used. Up / down and timing as before
        "ik_loop_rate_s": 0.5,         # time for a step length or position to move through its full range [s]: too slow to tremble forward
        "ik_step_range_cm": 0.0,       # "paws": range of the forward / backward outputs if it differs; 0 = ik_paw_range_cm
        "ik_paw_rate_s": 0.15,         # time for a paw correction to move through its full range [s]
        "ik_swing_h_cm": [1.5, 2.0],   # "paws": normal swing height front, rear (R2 still ends at the same height)
        "ik_level": False,             # "paws": paw targets are turned back by the body's pitch, so the paws stay below
                                       # the shoulders / hips as seen from gravity (the "horizontal frame" of Lee et al.)
        "ik_swing_min": 0.2,           # lowest swing fraction (share of the cycle a paw is in the air); the servos
                                       # need ~0.15 s for a high step up and down (firmware IK_S_MIN)
    },
    "terrain": {                       # uneven ground (terrain.py), new for every episode
        "enabled": False,
        "slope_max_deg": 10.0,         # steepest hill (difficulty 1)
        "bump_max_cm": 1.0,            # highest roughness (difficulty 1); in 5 levels
        # Difficulty per env, 0 .. 1: after an episode without a fall and with most of the commanded way it goes up by
        # level_step, after a fall or little progress down; above 1 it starts again anywhere (Lee et al. 2020 adapt
        # the ground too: fixed random ground trained clearly worse). false: random difficulty (evaluation).
        "curriculum": True,
        # Real edges: paving and stairs stop a paw that arrives too low (a second, movable plane per paw). false: only the
        # ground's height under each paw counts, so a low paw is lifted up through the edge. true also adds stairs.
        "walls": False,
        "stair_max_cm": 0.0,           # with walls: highest step of the stairs, 0 = bump_max_cm
        "stair_share": 0.0,            # with walls: stairs in this share of the rough ground, 0 = 1/4
        "level_start": 0.3,            # first difficulty: U(0, this)
        "level_step": 0.1,
        "shares": [0.25, 0.25, 0.25, 0.25],   # flat, slope, rough, slope + rough
        "p_between_plates": 0.5,       # paving: share of starts along a row with the joint under the middle of the body,
                                       # so that the left and right paws walk on plates of different height
        # The critic also gets the ground's height at these distances in front of (< 0: behind) every paw [cm], so that it
        # sees a step coming. The policy never gets it: Bittle has no sensor for it. [] = off
        "critic_ahead_cm": [],
        "grip": [],                    # [min, max] friction of paws and ground, new for every episode; [] = the model's.
                                       # Slopes stay below 0.6 * grip (tangent), where Bittle can still stand
        "grip_any": False,             # true: any of these frictions on every ground. false: more slippery with the difficulty
    },
    "ppo": {
        "num_timesteps": 60_000_000,
        "episode_length": 250,
        "action_repeat": 1,
        "num_envs": 8192,
        "unroll_length": 20,
        "num_minibatches": 32,
        "num_updates_per_batch": 4,
        "batch_size": 256,
        "clipping_epsilon": 0.2,
        "learning_rate": 3e-4,
        "entropy_cost": 0.005,
        "discounting": 0.97,
        "gae_lambda": 0.95,            # brax's default
        "normalize_observations": False,
        "num_evals": 13,
        "num_eval_envs": 128,
        "max_grad_norm": 1.0,
        "learning_rate_schedule": None,
        "desired_kl": 0.01,
        "bootstrap_on_timeout": True,
        "seed": 0,
        "log_training_metrics": True,
        "training_metrics_steps": 1_000_000,
    },
    "network": {
        "policy_layers": [128, 64, 32],
        "value_layers": [128, 64, 32],
        "activation": "leaky_relu",
        "state_dependent_std": True,   # exploration noise per action while training: True = second half of the policy
                                       # outputs (brax's default); False = one learned number per action, the same in
                                       # every state (standard PPO): the policy has only the action outputs
    },
    "symmetry": {
        "weight": 4.0,                 # mirror-symmetry loss (symmetry.py); 0 = off
    },
    "early_stop": {                    # stop when an eval drops > drop below the best (once best >= min_best)
        "enabled": True,
        "drop": 10.0,
        "min_best": 3.0,
    },
}


def _deep_merge(base, update):
    out = copy.deepcopy(base)
    for key, val in update.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _check_keys(cfg, ref=DEFAULTS, path=""):
    """Reject keys that do not exist in DEFAULTS -- a typo would otherwise be silently ignored."""
    for key, val in cfg.items():
        if key in ("extends", "run_name", "versions"):
            continue
        if key not in ref:
            raise KeyError(f"unknown config key: {path}{key}")
        if isinstance(val, dict) and isinstance(ref[key], dict):
            _check_keys(val, ref[key], f"{path}{key}.")


def load_file(path):
    """Load a YAML (or JSON) config file, resolving `extends` chains."""
    with open(path) as f:
        if path.endswith(".json"):
            data = json.load(f)
        else:
            import yaml
            data = yaml.safe_load(f) or {}
    parent = data.pop("extends", None)
    base = load_file(os.path.join(os.path.dirname(os.path.abspath(path)), parent)) if parent else {}
    return _deep_merge(base, data)


def _parse_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_overrides(cfg, overrides):
    """Apply `section.key=value` overrides; values are parsed as JSON where possible."""
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value: {item!r}")
        parts = key.split(".")
        node = cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(raw)
    return cfg


def build(path=None, overrides=None):
    """DEFAULTS <- file (with extends) <- CLI overrides, validated."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        file_cfg = load_file(path)
        _check_keys(file_cfg)
        cfg = _deep_merge(cfg, file_cfg)
    ov = apply_overrides({}, overrides)
    _check_keys(ov)
    return _deep_merge(cfg, ov)
