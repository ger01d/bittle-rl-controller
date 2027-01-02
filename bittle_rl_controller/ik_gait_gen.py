"""IK gait generator: a buildGait-style foot path + analytic 2-link IK, as JAX functions.

The kinematic model and the original gait come from github.com/ger01d/kinematic-model-opencat
(kinematics_bittle.py: link lengths, angle conventions, foot path). The policy does not command
joints: it steers this gait through 9 gait parameters plus 4 per-leg phase shifts.

Per leg, with the leg phase p in [0, 1) and the swing fraction s:
  swing  p <= s:  lon = -cos(pi p / s),              ver = sin(pi p / s)   (-1 -> +1, lifted)
  sweep  p >  s:  lon =  cos(pi (p - s) / (1 - s)),  ver = 0               (+1 -> -1, planted)
Paw target relative to the shoulder/hip joint [cm]:  x = centre_x + L * lon,  height = centre_h - H * ver.
L < 0 walks backward (the swing carries the paw back, the sweep pushes forward).

Gait parameters (order of the policy's first 9 outputs):
  L_LF, L_RF, L_LB, L_RB   step length per leg [cm]       -4 .. 4
  H_front, H_rear          swing height [cm]               0 .. 1.5, 0 .. 2.5
  T                        cycle time [s]                  0.4 .. 2.5
  s                        swing fraction                  0.2 .. 0.5
  lam                      rear lag: 0.25 = lateral-sequence walk .. 0.5 = trot (no pace: an
                           8-DOF Bittle cannot balance on the two legs of one side)
Body height: `drop` [cm] lowers the body below the default stance (lowered_stance): the stance
height shrinks, the paws move forward and the rear swing gets flatter, which keeps the shoulders
and hips inside their limits.
Higher steps: `lift` [cm] raises the paws further during the swing (swing_heights), on top of the
policy's own swing heights. It is 0 while the body is lowered (lift_step).
The policy output is a correction around a feed-forward gait for the command
(params_ff_residual); all parameters are rate-limited.

Joint angles (OpenCat degrees, env order [LFs, LFe, RFs, RFe, LBh, LBk, RBh, RBk]):
  upper = q1 - 90 deg, lower = q2 + 90 deg, (q1, q2) from ik_2link.
"""
import jax.numpy as jp
import numpy as np

UPPER_CM, LOWER_CM = 4.5, 5.0           # kinematics_bittle.py upperArmLength, lowerArmLength
LEGS = ("LF", "RF", "LB", "RB")
DIR_L0_CM = 1.0                         # |mean step length| above which the sequence is fully fwd/back
DIR_RATE_S = 0.5                        # time for the footfall order to turn over completely [s]

N_PARAMS = 9
L_MAX = 4.0                             # [cm]
H_MAX_FRONT, H_MAX_REAR = 1.5, 2.5      # [cm]
T_MIN, T_MAX = 0.4, 2.5                 # [s]
T_INIT = 1.75                           # cycle time while standing (reset)
S_MIN, S_MAX, S_FF = 0.2, 0.5, 0.25
LAM_MIN, LAM_MAX, LAM_FF = 0.25, 0.5, 0.25
PARAM_LO = np.array([-L_MAX] * 4 + [0.0, 0.0, T_MIN, S_MIN, LAM_MIN], np.float32)
PARAM_HI = np.array([L_MAX] * 4 + [H_MAX_FRONT, H_MAX_REAR, T_MAX, S_MAX, LAM_MAX], np.float32)
# policy corrections (action +-1) around the feed-forward: L, H, s, lam additive; T relative (+-30 %)
RESIDUAL = np.array([2.0, 2.0, 2.0, 2.0, 0.75, 1.25, 0.3, 0.25, 0.25], np.float32)
PATTERN_RATE_S = 1.0                    # rate limit of s and lam (full range in 1 s)
# Optional balance parameters after the 9 above (model.ik_lean: 0 none, 1 lean_fwd, 2 + lean_side), feed-forward 0:
#   lean_fwd  [cm]  all stance centres x - lean_fwd (+ = body forward over the paws)
#   lean_side [cm]  stance heights: left legs - lean_side, right legs + lean_side (+ = body lower on the left)
LEAN_FWD_MAX, LEAN_SIDE_MAX = 1.5, 1.0
LEAN_LO = np.array([-LEAN_FWD_MAX, -LEAN_SIDE_MAX], np.float32)
LEAN_HI = -LEAN_LO
LEAN_SIDE_SIGN = np.array([1.0, -1.0, 1.0, -1.0], np.float32)     # LF RF LB RB: left legs lower for + lean_side


def n_params(lean=0):
    """Number of gait parameters (= policy outputs before the 4 phase shifts) for model.ik_lean."""
    if lean not in (0, 1, 2):
        raise ValueError("model.ik_lean must be 0, 1 or 2")
    return N_PARAMS + int(lean)


def _bounds(n):
    lo = np.concatenate([PARAM_LO, LEAN_LO])[:n]
    hi = np.concatenate([PARAM_HI, LEAN_HI])[:n]
    return jp.asarray(lo), jp.asarray(hi)

# Feed-forward (the original gait scaled to the command). Fitted in the sim:
#   speed      v ~= K_SPEED * L / T at s = 0.25 (L cm, T s)
#   curvature  kappa ~= KAPPA_PIVOT * (1 - r), r = inner / outer step length
K_SPEED = 0.0265            # [m/s per cm/s]
KAPPA_PIVOT = 4.5           # [1/m] curvature with the inner legs standing (r = 0)
#   tighter, down to turning on the spot (v = 0): the inner side steps the other way. Side speeds v +- (TURN_ARM * |yaw|
#   + (1 - KAPPA_PIVOT * TURN_ARM) * v), without a jump at KAPPA_PIVOT
TURN_ARM = 0.1325           # [m] on the spot: side speed / yaw rate (yaw rate ~= 0.2 rad/cm * L / T)
FF_T = 1.5                  # the original cycle [s]; shorter only when the outer step would exceed FF_L_OUT_MAX
FF_L_OUT_MAX = 3.5          # the original step length [cm]
FF_H = (0.5, 2.0)           # the original swing heights front / rear [cm]

# Lowered body, per cm of drop (scanned in the sim at 1 and 2 cm: least clipping, best speed)
DROP_SHIFT = (1.0, 0.25)    # paws forward, front / rear [cm/cm]
DROP_H_REAR = 0.25          # rear swing height smaller by [cm/cm]
DROP_RATE_S = 0.3           # time for the full drop range [s]

# Higher steps, per cm of lift (front / rear; the robot walks steadily with up to 2 cm, but the
# knee servos touch the body now and then: configs/bittle_step.yaml uses 1.75 cm)
LIFT_GAIN = (1.0, 0.75)     # extra swing height front / rear [cm/cm]
LIFT_H_REAR_MAX = 2.7       # total rear swing height [cm]; above about 3 cm the hips reach their 110 deg limit
LIFT_RATE_S = 0.3           # time for the full lift range [s]


def direction_target(params):
    """Walking direction from the mean step length: clip(mean L / DIR_L0_CM, -1, 1)."""
    return jp.clip(jp.mean(params[0:4]) / DIR_L0_CM, -1.0, 1.0)


def direction_step(d_prev, params, dt):
    """Rate-limited walking direction (full turn-over -1 -> +1 in DIR_RATE_S)."""
    step = 2.0 * dt / DIR_RATE_S
    return d_prev + jp.clip(direction_target(params) - d_prev, -step, step)


def gait_path(p, s):
    """Leg phase p (cycles) and swing fraction s -> (lon, ver) of the foot path."""
    p = jp.mod(p, 1.0)
    swing = p <= s
    a_sw = jp.pi * p / s
    lon = jp.where(swing, -jp.cos(a_sw), jp.cos(jp.pi * (p - s) / (1.0 - s)))
    ver = jp.where(swing, jp.sin(a_sw), 0.0)
    return lon, ver


def rear_lag(direction, lam):
    """Hind leg behind the front leg of its side [cycles]: lam forward, 1 - lam backward (reversed
    footfall order). In between it passes the trot (0.5), never the pace."""
    d = jp.clip(direction, -1.0, 1.0)
    return lam + 0.5 * (1.0 - d) * (1.0 - 2.0 * lam)


def gait_offsets(direction, lam):
    """Leg phase offsets (LF RF LB RB) [cycles]: left/right half a cycle apart, hind legs lag the
    front leg of their side by rear_lag. d = +1, lam = 0.25: (0.5, 0, 0.75, 0.25) = the 4-beat walk."""
    lag = rear_lag(direction, lam)
    return jp.stack([jp.asarray(0.5), jp.asarray(0.0), 0.5 + lag, lag])


def ik_2link(dx, dz):
    """Paw target relative to the joint (cm, z up) -> (q1, q2) rad. Out-of-reach targets are
    clamped by the arccos clips (the leg stretches toward the target)."""
    d = jp.maximum(jp.hypot(dx, dz), 1e-6)
    theta = jp.arctan2(-dz, dx)
    alpha = jp.arccos(jp.clip((UPPER_CM**2 + d**2 - LOWER_CM**2) / (2 * UPPER_CM * d), -1.0, 1.0))
    beta = jp.arccos(jp.clip((UPPER_CM**2 + LOWER_CM**2 - d**2) / (2 * UPPER_CM * LOWER_CM), -1.0, 1.0))
    return theta + alpha, -(jp.pi - beta)


def fk_2link(q1, q2):
    x = UPPER_CM * jp.cos(q1) + LOWER_CM * jp.cos(q1 + q2)
    z = -(UPPER_CM * jp.sin(q1) + LOWER_CM * jp.sin(q1 + q2))
    return x, z


def leg_xh(upper_deg, lower_deg):
    """OpenCat (upper, lower) degrees -> paw (x, height) cm relative to the joint (numpy)."""
    q1, q2 = np.radians(upper_deg + 90.0), np.radians(lower_deg - 90.0)
    x = UPPER_CM * np.cos(q1) + LOWER_CM * np.cos(q1 + q2)
    z = -(UPPER_CM * np.sin(q1) + LOWER_CM * np.sin(q1 + q2))
    return float(x), float(-z)


def stance_centres(pose_deg):
    """Default pose (8 deg, env order) -> per-leg (centre_x, centre_h) [cm], arrays of 4 (numpy)."""
    xs, hs = [], []
    for k in range(4):
        x, h = leg_xh(pose_deg[2 * k], pose_deg[2 * k + 1])
        xs.append(x)
        hs.append(h)
    return np.array(xs, np.float32), np.array(hs, np.float32)


def lowered_stance(centre_x, centre_h, drop):
    """Stance centres (4 legs, LF RF LB RB) with the body `drop` cm lower."""
    shift = jp.asarray([DROP_SHIFT[0]] * 2 + [DROP_SHIFT[1]] * 2, dtype=jp.float32)
    return centre_x + drop * shift, centre_h - drop


def stance_deg(centre_x, centre_h, drop):
    """Joint angles [deg], env order, of standing with the body `drop` cm lower."""
    x, h = lowered_stance(centre_x, centre_h, drop)
    q1, q2 = ik_2link(x, -h)
    return jp.stack([jp.degrees(q1) - 90.0, jp.degrees(q2) + 90.0], axis=-1).reshape(8)


def drop_step(prev, target, drop_max, dt):
    """The applied drop follows its target, full range in DROP_RATE_S."""
    step = drop_max * dt / DROP_RATE_S
    return prev + jp.clip(target - prev, -step, step)


def lift_step(prev, target, lift_max, drop, dt):
    """The applied lift follows its target, full range in LIFT_RATE_S. Crawling has priority: while the
    body is lowered at all (drop > 0) the target is 0."""
    step = lift_max * dt / LIFT_RATE_S
    return prev + jp.clip(jp.where(drop > 0.0, 0.0, target) - prev, -step, step)


def lift_speed(cmd, lift, lift_max, vx_range, lift_vx_range, slow_power=1.0):
    """Command [vx, omega] with the forward speed range narrowed by the lift, as the firmware does with
    the stick (vxFwdMin / vxFwdMax): vx in vx_range = (lo, hi) is mapped linearly into
    (vmin, vmax), which go from vx_range at lift 0 to lift_vx_range at lift_max. The curvature
    stays (omega scales with vx). Backward commands are not changed.
    slow_power > 1 (training only): the position u in the range becomes u ** (1 + (slow_power - 1) * lift
    fraction), so random commands with higher steps are drawn more often at the slow end."""
    lo, hi = vx_range
    llo, lhi = lift_vx_range
    f = jp.clip(lift / lift_max, 0.0, 1.0)
    vmin, vmax = lo + (llo - lo) * f, hi + (lhi - hi) * f
    vx = cmd[0]
    fwd = vx > 0.0
    u = jp.clip((vx - lo) / (hi - lo), 0.0, 1.0) ** (1.0 + (slow_power - 1.0) * f)
    vx_new = jp.where(fwd, vmin + u * (vmax - vmin), vx)
    omega = jp.where(fwd, cmd[1] * vx_new / jp.where(fwd, vx, 1.0), cmd[1])
    return jp.stack([vx_new, omega])


def yaw_limit(v, yaw_max, per_v, lift_fraction=0.0, lift_factor=1.0):
    """Highest turning command [rad/s]: yaw_max on the spot, less with the speed; with full lift only lift_factor of it."""
    f = jp.clip(lift_fraction, 0.0, 1.0)
    return jp.maximum(yaw_max - per_v * jp.abs(v), 0.0) * (1.0 - (1.0 - lift_factor) * f)


def swing_heights(params, lift=None):
    """Swing height per leg (LF RF LB RB) [cm]: the gait parameters plus the lift."""
    front, rear = params[4], params[5]
    if lift is not None:
        front = front + LIFT_GAIN[0] * lift
        rear = jp.minimum(rear + LIFT_GAIN[1] * lift, LIFT_H_REAR_MAX)
    return jp.stack([front, front, rear, rear])


def joint_deg(phase, params, centre_x, centre_h, offsets, lift=None, paw_x=0.0, paw_up=0.0, heights=None, pitch=None,
              stride=1.0):
    """Global phase (cycles), the 9 (+ lean) gait parameters, leg offsets[, lift cm] -> 8 joint angles [deg], env order.
    paw_x, paw_up [cm, per leg]: paw corrections forward and up (leg shorter), in the air and on the ground.
    heights: swing height per leg instead of swing_heights(). pitch [rad, + = nose down]: the paw targets are turned back
    by the body's pitch, so they stay below the shoulders / hips as seen from gravity. stride: share of the gait's own step
    length, 0 = it only lifts the paws on the spot."""
    if params.shape[0] > N_PARAMS:          # lean forward / backward: the body moves over the paws
        centre_x = centre_x - params[N_PARAMS]
    if params.shape[0] > N_PARAMS + 1:      # lean sideways: lower on one side
        centre_h = centre_h - params[N_PARAMS + 1] * jp.asarray(LEAN_SIDE_SIGN)
    p = phase + jp.asarray(offsets)
    lon, ver = gait_path(p, params[7])
    L = params[0:4]
    H = swing_heights(params, lift) if heights is None else heights
    x = centre_x + stride * L * lon + paw_x
    h = centre_h - H * ver - paw_up
    if pitch is not None:
        c, s = jp.cos(pitch), jp.sin(pitch)
        x, h = c * x + s * h, c * h - s * x
    q1, q2 = ik_2link(x, -h)
    deg = jp.stack([jp.degrees(q1) - 90.0, jp.degrees(q2) + 90.0], axis=-1)   # (4, 2)
    return deg.reshape(8)


def k_speed(s):
    """Speed model v ~= K(s) * L / T: the planted sweep covers 2 L in (1 - s) T; K(0.25) = K_SPEED."""
    return K_SPEED * (1.0 - S_FF) / (1.0 - s)


def params_from_action(a):
    """Absolute mapping of an action in [-1, 1]^n to the parameter ranges."""
    lo, hi = _bounds(a.shape[-1])
    return lo + (jp.clip(a, -1.0, 1.0) + 1.0) * 0.5 * (hi - lo)


def params_to_norm(params):
    """Gait parameters -> [-1, 1] (inverse of params_from_action), for the observation."""
    lo, hi = _bounds(params.shape[-1])
    return 2.0 * (params - lo) / (hi - lo) - 1.0


def rate_limit(params_prev, target, dt, full_range_s):
    """Move each parameter toward its target: L, H, T through their range in full_range_s,
    s and lam in PATTERN_RATE_S, the lean parameters as L, H, T."""
    n = params_prev.shape[-1]
    rate = jp.asarray(([full_range_s] * 7 + [PATTERN_RATE_S] * 2 + [full_range_s] * 2)[:n], dtype=jp.float32)
    lo, hi = _bounds(n)
    step = (hi - lo) * dt / rate
    return params_prev + jp.clip(target - params_prev, -step, step)


def initial_params(n=N_PARAMS):
    """Standing still: L = 0, H = 0, T = T_INIT, the original s and lam, no lean."""
    return jp.array(([0.0] * 6 + [T_INIT, S_FF, LAM_FF] + [0.0, 0.0])[:n], dtype=jp.float32)


def feedforward_params(v_cmd, yaw_cmd, drop=None, n=N_PARAMS, lag=LAM_FF, gain=1.0):
    """Commanded speed [m/s] and yaw rate [rad/s] -> the original gait as 9 parameters.
    Curvature kappa = yaw / v (+ = left); the inner side steps r times as far as the outer. The
    cycle stays FF_T unless the outer step would exceed FF_L_OUT_MAX, then it gets shorter
    (down to T_MIN). lag: the hind leg this much of a cycle behind the front leg of its side; gain: the way per cycle that this
    lag gives, against LAM_FF (straight forward; it fades to 1 towards
    KAPPA_PIVOT, and is 1 backward). Tighter than KAPPA_PIVOT, or on the spot (v = 0): the inner side steps backward. drop [cm]: lowered body, flatter rear swing."""
    av = jp.abs(v_cmd)
    sgn = jp.where(v_cmd < 0, -1.0, 1.0)
    kappa = jp.where(av > 1e-4, yaw_cmd / jp.where(av > 1e-4, v_cmd, 1.0), 0.0)
    r = jp.clip(1.0 - jp.abs(kappa) / KAPPA_PIVOT, 0.0, 1.0)
    l_mean_max = FF_L_OUT_MAX * (1.0 + r) / 2.0
    k_speed = K_SPEED if isinstance(gain, float) and gain == 1.0 else K_SPEED * (1.0 + (gain - 1.0) * r * (v_cmd > 0))
    T = jp.clip(l_mean_max * k_speed / jp.maximum(av, 1e-4), T_MIN, FF_T)
    l_mean = av * T / k_speed
    outer, inner = 2.0 * l_mean / (1.0 + r), 2.0 * l_mean * r / (1.0 + r)
    tight = jp.abs(yaw_cmd) > KAPPA_PIVOT * av + 1e-6
    d = TURN_ARM * jp.abs(yaw_cmd) + (1.0 - KAPPA_PIVOT * TURN_ARM) * av
    T_tight = jp.clip(FF_L_OUT_MAX * K_SPEED / jp.maximum(av + d, 1e-4), T_MIN, FF_T)
    T = jp.where(tight, T_tight, T)
    outer = jp.where(tight, (av + d) * T_tight / K_SPEED, outer)
    inner = jp.where(tight, (av - d) * T_tight / K_SPEED, inner)
    to_left = jp.where(av > 1e-4, kappa > 0, yaw_cmd > 0)
    left = jp.where(to_left, inner, outer)
    right = jp.where(to_left, outer, inner)
    L = sgn * jp.stack([left, right, left, right])
    h_rear = jp.asarray(FF_H[1]) if drop is None else FF_H[1] - DROP_H_REAR * drop
    rest = jp.stack([jp.asarray(FF_H[0]), h_rear, T, jp.asarray(S_FF), jp.asarray(lag, jp.float32)])
    return jp.concatenate([L, rest, jp.zeros(n - N_PARAMS)]).astype(jp.float32)


RHYTHM_REL = 0.4                         # model.ik_rhythm: cycle time +- 40 %


def rhythm(params, a):
    """model.ik_rhythm: one more output changes the rhythm of all legs together, + = slower. The steps get longer or shorter
    with it (up to L_MAX), so the speed stays."""
    T = jp.clip(params[6] * (1.0 + RHYTHM_REL * jp.clip(a, -1.0, 1.0)), T_MIN, T_MAX)
    return params.at[0:4].set(jp.clip(params[0:4] * (T / params[6]), -L_MAX, L_MAX)).at[6].set(T)


def rhythm_obs(params):
    """What the policy sees of it: the applied cycle time, T_MIN .. T_MAX -> -1 .. 1."""
    return 2.0 * (params[6:7] - T_MIN) / (T_MAX - T_MIN) - 1.0


AIR_RANGE = 0.25                         # model.ik_air_time: swing fraction S_FF + 0.25 a, within S_MIN .. S_MAX


def air_time(params, a, s_prev, dt):
    """model.ik_air_time: one more output sets the swing fraction of all legs (rate-limited as in rate_limit). The planted paws then have
    less of the cycle for the same way, so the cycle gets longer by as much: the speed stays (k_speed)."""
    target = jp.clip(S_FF + AIR_RANGE * jp.clip(a, -1.0, 1.0), S_MIN, S_MAX)
    step = (S_MAX - S_MIN) * dt / PATTERN_RATE_S
    s = s_prev + jp.clip(target - s_prev, -step, step)
    return params.at[6].set(jp.clip(params[6] * (1.0 - S_FF) / (1.0 - s), T_MIN, T_MAX)).at[7].set(target)


def air_obs(params):
    """What the policy sees of it: the applied swing fraction, S_MIN .. S_MAX -> -1 .. 1."""
    return 2.0 * (params[7:8] - S_MIN) / (S_MAX - S_MIN) - 1.0


def params_ff_residual(v_cmd, yaw_cmd, a, drop=None, s_min=S_MIN):
    """Feed-forward + policy correction a in [-1, 1]^n: L, H, s, lam, lean additive (* RESIDUAL, lean * its max),
    T relative (T_ff * (1 + 0.3 a)), clipped to PARAM_LO .. PARAM_HI. s_min: lowest swing fraction
    (model.ik_swing_min; only this clip changes, not the observation scale or the rate limit)."""
    n = a.shape[-1]
    ff = feedforward_params(v_cmd, yaw_cmd, drop, n)
    a = jp.clip(a, -1.0, 1.0)
    p = ff + a * jp.asarray(np.concatenate([RESIDUAL, LEAN_HI])[:n])
    p = p.at[6].set(ff[6] * (1.0 + a[6] * RESIDUAL[6]))
    lo, hi = _bounds(n)
    return jp.clip(p, lo.at[7].set(s_min), hi)


N_PAW_ACTIONS = 12                      # model.ik_mode "paws": paw_x 4, paw_up 4, phase shifts 4


def correction_step(prev, a, max_corr, dt, full_range_s):
    """Rate-limited corrections toward a * max_corr: -max .. +max in full_range_s."""
    step = 2.0 * max_corr * dt / full_range_s
    return prev + jp.clip(jp.clip(a, -1.0, 1.0) * max_corr - prev, -step, step)


def paw_mode_heights(params, swing_h, lift, lift_max):
    """Swing height per leg [cm] for ik_mode "paws": swing_h = (front, rear) at lift 0, and at full lift the same height
    as in the other mode (front FF_H + LIFT_GAIN * lift_max). Follows params[4], [5]: grows from 0 at the start, and the
    rear gets flatter with the lowered body."""
    front, rear = swing_h[0] * params[4] / FF_H[0], swing_h[1] * params[5] / FF_H[1]
    if lift is not None:
        front = front + lift * max(FF_H[0] + LIFT_GAIN[0] * lift_max - swing_h[0], 0.0) / lift_max
        rear = jp.minimum(rear + LIFT_GAIN[1] * lift, max(LIFT_H_REAR_MAX, swing_h[1]))
    return jp.stack([front, front, rear, rear])


def phase_shift_step(prev, a, max_shift, dt, full_range_s):
    """Applied per-leg phase shifts move toward a * max_shift, at most 2 max_shift dt / full_range_s per step."""
    target = jp.clip(a, -1.0, 1.0) * max_shift
    step = 2.0 * max_shift * dt / full_range_s
    return prev + jp.clip(target - prev, -step, step)
