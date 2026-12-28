"""Uneven ground for training and tests: slopes (hills with a flat top) and rough patches (bumps, paving, cables).

No height-field collisions: every paw gets its own plane (physics.build_model_xml, terrain=True), which is moved under the
paw before every physics step, to the height and slope of the surface there. For a round paw of radius PAW_R that is exact
when the surface is the one its centre rolls on, so the rough patches are stored "dilated" by the paw's radius. A fifth
plane under the body carries everything else (belly, legs). Costs hardly more than the flat floor.

One episode's ground is a dict of numbers (sample), with a random spot and direction of the field at the start. Its
difficulty follows the env's success (next_level). brax restores the state of the env's very first reset at every
episode start, so env.step puts the robot onto the new ground at the first step (start).
"""
import functools
import math

import jax
import jax.numpy as jp
import numpy as np

PAW_R = 0.006                 # paw radius [m] (model/bittle.xml)
PATCH = 1.44                  # rough patches repeat after this length [m]
CELL = 0.004                  # their grid [m]
LEVELS = 5                    # roughness levels 1/5 .. 5/5 of bump_max_cm
ROUGH = ("bumps", "paving", "cables", "small paving")
PLATE = {"paving": 0.12, "small paving": 0.06}           # [m]; Bittle's left and right paws are 0.065 apart
TILE = 3.0                    # one hill per tile [m]
HILL_TOP, HILL_BORDER, HILL_SOFT = 0.35, 0.12, 0.015     # half width of the flat top, flat border, rounding [m]


def _patch(kind, h, seed, fine):
    """Heights [m] of a rough patch on a grid of `fine` m, 0 .. h, periodic."""
    from scipy.ndimage import gaussian_filter
    n = int(round(PATCH / fine))
    c = np.arange(n) * fine
    X, Y = np.meshgrid(c, c, indexing="ij")
    rng = np.random.default_rng(seed)
    if kind == "bumps":                                   # rounded, about 8 cm from bump to bump
        z = gaussian_filter(rng.standard_normal((n, n)), 0.022 / fine, mode="wrap")
        lo, hi = np.percentile(z, [0.5, 99.5])
        return h * np.clip((z - lo) / (hi - lo), 0, 1)
    if kind in PLATE:                                     # plates in rows along x, joints 8 mm
        a = PLATE[kind]
        m = int(round(PATCH / a))
        r = np.floor(Y / a + 1e-9).astype(int)
        u = X / a + 0.5 * (r % 2)
        col = np.floor(u + 1e-9).astype(int) % m
        # high and low rows in turn: a joint between two rows has a high side and a low side
        high = np.where(np.arange(m)[:, None] % 2 == 0, rng.uniform(0.5, 1.0, (m, m)), rng.uniform(0.0, 0.5, (m, m)))
        high[2 * rng.integers(m // 2), rng.integers(m)] = 1.0
        joint = (np.abs(u - np.round(u)) * a < 0.004) | (np.abs(Y / a - np.round(Y / a)) * a < 0.004)
        return np.where(joint, 0.0, h * high[r % m, col])
    z = np.zeros((n, n))                                  # cables: rounded, 2 cm wide at the floor, straight or diagonal
    for k in range(10):
        slope = (0, 1, 0, -1, 0)[k % 5]
        d = np.mod(X - slope * Y - (k + rng.uniform(0.2, 0.8)) * PATCH / 10 + PATCH / 2, PATCH) - PATCH / 2
        d = np.abs(d) / math.hypot(1, slope)
        z = np.maximum(z, h * (1.0 if k == 0 else rng.uniform(0.5, 1)) * np.cos(np.pi / 2 * np.clip(d / 0.010, 0, 1)))
    return z


@functools.lru_cache(maxsize=4)
def rough_patches(bump_max_cm):
    """(dilated heights [kinds * LEVELS, n, n], mean heights [kinds * LEVELS]) in m. Dilated: how much higher the
    centre of a paw sits than on the flat floor."""
    from scipy.ndimage import grey_dilation
    fine = CELL / 3
    k = int(PAW_R / fine)
    d = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) * fine
    ball = np.where(d <= PAW_R, np.sqrt(np.maximum(PAW_R ** 2 - d ** 2, 0)) - PAW_R, -1.0)
    out, mean = [], []
    for i, kind in enumerate(ROUGH):
        for level in range(LEVELS):
            z = _patch(kind, bump_max_cm * 0.01 * (level + 1) / LEVELS, 10 + i, fine)
            out.append(grey_dilation(z, structure=ball, mode="wrap")[::3, ::3])
            mean.append(z.mean())
    return np.array(out, np.float32), np.array(mean, np.float32)


def _hill(p):
    """Height of the hill for slope 1 at the tile position p = (x, y) [m]."""
    d = TILE / 2 - HILL_BORDER - jp.max(jp.abs(jp.mod(p, TILE) - TILE / 2))
    top = TILE / 2 - HILL_BORDER - HILL_TOP
    return HILL_SOFT * (jax.nn.softplus(d / HILL_SOFT) - jax.nn.softplus((d - top) / HILL_SOFT))


class Terrain:
    """cfg = the config's `terrain` section."""

    def __init__(self, cfg):
        self.slope_max = math.tan(math.radians(float(cfg["slope_max_deg"])))
        self.shares = np.array(cfg["shares"], float)      # flat, slope, rough, slope + rough
        if self.shares.shape != (4,) or (self.shares < 0).any() or self.shares.sum() <= 0:
            raise ValueError("terrain.shares: four values >= 0 [flat, slope, rough, slope + rough]")
        self.shares = self.shares / self.shares.sum()
        patches, mean = rough_patches(float(cfg["bump_max_cm"]))
        self.patches, self.mean = jp.asarray(patches), jp.asarray(mean)
        self.curriculum = bool(cfg.get("curriculum", False))
        self.p_between = float(cfg.get("p_between_plates", 0.0))
        self.grip = tuple(float(v) for v in cfg.get("grip") or ())
        if self.grip and not (len(self.grip) == 2 and 0 < self.grip[0] <= self.grip[1]):
            raise ValueError("terrain.grip: [min, max] > 0 or []")
        self.level_start, self.level_step = float(cfg.get("level_start", 0.3)), float(cfg.get("level_step", 0.1))

    def first_level(self, key):
        return jax.random.uniform(key, (), maxval=self.level_start if self.curriculum else 1.0)

    def next_level(self, key, level, fell, way, way_commanded):
        """Difficulty of the next episode. way: distance walked along the commanded path [m]."""
        if not self.curriculum:
            return jax.random.uniform(key, ())
        good = ~fell & (way > 0.75 * way_commanded)
        bad = fell | (way < 0.4 * way_commanded)
        level = jp.maximum(level + self.level_step * (good.astype(jp.float32) - bad.astype(jp.float32)), 0.0)
        return jp.where(level > 1.0, jax.random.uniform(key, ()), level)

    def sample(self, key, level):
        """The ground of one episode, difficulty 0 .. 1."""
        k = jax.random.split(key, 9)
        group = jp.searchsorted(jp.asarray(np.cumsum(self.shares)[:3], jp.float32), jax.random.uniform(k[0], ()), side="right")
        kind = jp.minimum((jax.random.uniform(k[1], ()) * 5).astype(int), 4)         # 2/5 bumps, 1/5 each paving, small paving, cables
        kind = jp.array([0, 0, 1, 2, 3])[kind]
        rough = jp.minimum((level * LEVELS).astype(int), LEVELS - 1)
        slope = self.slope_max * jp.clip(level + jax.random.uniform(k[2], (), minval=-0.1, maxval=0.1), 0.0, 1.0)
        grip = jp.array(0.0)
        if self.grip:                                      # more slippery with the level, never steeper than it can stand
            grip = self.grip[1] - (self.grip[1] - self.grip[0]) * jp.maximum(level, 0.3) * jax.random.uniform(k[6], ())
            slope = jp.minimum(slope, 0.6 * grip)
        turn = jax.random.uniform(k[7], (), minval=-jp.pi, maxval=jp.pi)
        at = jax.random.uniform(k[5], (2,)) * PATCH
        plate = jp.array([PLATE.get(n, 0.0) for n in ROUGH])[kind]
        between = (plate > 0.0) & (jax.random.uniform(k[8], ()) < self.p_between)
        off = 0.01 * (2.0 * at[1] / PATCH - 1.0)           # along a row, the joint within 1 cm of the middle
        on_joint = jp.array([at[0], jp.round(at[1] / jp.maximum(plate, 0.01)) * plate + off])
        turn, at = jp.where(between, 0.0, turn), jp.where(between, on_joint, at)
        return self.make(jp.where((group == 1) | (group == 3), slope, 0.0), jp.where(group >= 2, 1.0, 0.0), kind * LEVELS + rough,
                         jax.random.uniform(k[3], (), minval=-jp.pi, maxval=jp.pi), jax.random.uniform(k[4], (2,)) * TILE,
                         at, turn, grip)

    @staticmethod
    def make(slope=0.0, rough=0.0, patch=0, yaw=0.0, hill_at=(0.0, 0.0), patch_at=(0.0, 0.0), patch_yaw=None, grip=0.0):
        """slope = tan(angle) of the hills, rough 0 / 1, patch = kind * LEVELS + level, yaw / patch_yaw = direction of the
        hills / of the rough patch seen from the start (patch_yaw None: the same), hill_at / patch_at = where on the hill
        tile / rough patch the robot starts [m], grip = friction (0: the model's)."""
        return {"slope": jp.asarray(slope, jp.float32), "rough": jp.asarray(rough, jp.float32), "patch": jp.asarray(patch, jp.int32),
                "yaw": jp.asarray(yaw, jp.float32), "hill_at": jp.asarray(hill_at, jp.float32),
                "patch_at": jp.asarray(patch_at, jp.float32), "grip": jp.asarray(grip, jp.float32),
                "patch_yaw": jp.asarray(yaw if patch_yaw is None else patch_yaw, jp.float32)}

    @staticmethod
    def _turn(yaw, xy):
        c, s = jp.cos(yaw), jp.sin(yaw)
        return jp.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])

    def smooth(self, g, xy):
        """Height of the ground without the roughness [m]."""
        return g["slope"] * _hill(self._turn(g["yaw"], xy) + g["hill_at"])

    def paw(self, g, xy):
        """How much higher the centre of a paw sits at xy than on the flat floor [m]."""
        u = (self._turn(g["patch_yaw"], xy) + g["patch_at"]) / CELL
        i = jp.floor(u)
        f = u - i
        n = self.patches.shape[1]
        i0 = jp.mod(i.astype(int), n)
        i1 = jp.mod(i0 + 1, n)
        k = g["patch"]                                    # single look-ups: a whole patch per env would be 0.5 MB
        t = self.patches[jp.array([k, k, k, k]), jp.array([i0[0], i1[0], i0[0], i1[0]]), jp.array([i0[1], i0[1], i1[1], i1[1]])]
        z = (t[0] * (1 - f[0]) + t[1] * f[0]) * (1 - f[1]) + (t[2] * (1 - f[0]) + t[3] * f[0]) * f[1]
        return self.smooth(g, xy) + g["rough"] * z

    def normal(self, g, xy):
        """Upward normal of the ground without the roughness."""
        return _unit_normal(jax.grad(lambda p: self.smooth(g, p))(xy))

    def paw_height(self, g, paw_pos):
        """Height of the paw centres (4, 3) above the point where they would touch, + PAW_R: as z on the flat floor."""
        return paw_pos[:, 2] - jax.vmap(lambda p: self.paw(g, p))(paw_pos[:, :2])

    def planes(self, g, paw_pos, body_pos):
        """Position (5, 3) and quaternion (5, 4) of the planes under the four paws and the body."""
        def under(p):
            z, grad = jax.value_and_grad(lambda q: self.paw(g, q))(p[:2])
            n = _unit_normal(grad)
            return jp.array([p[0], p[1], z + PAW_R]) - PAW_R * n, _tilt(n)
        pos, quat = jax.vmap(under)(paw_pos)
        z, grad = jax.value_and_grad(lambda q: self.smooth(g, q))(body_pos[:2])
        n = _unit_normal(grad)
        return (jp.concatenate([pos, jp.array([[body_pos[0], body_pos[1], z + g["rough"] * self.mean[g["patch"]]]])]),
                jp.concatenate([quat, _tilt(n)[None]]))

    def start(self, g, paw_xy, height):
        """Start pose on this ground: (body z, quaternion) so that no paw starts inside the ground. paw_xy: paws of the
        default stance (4, 2), height: body height above the flat floor [m]."""
        z = jax.vmap(lambda p: self.paw(g, p))(paw_xy)
        a = jp.concatenate([paw_xy, jp.ones((4, 1))], axis=1)
        fit = jp.linalg.pinv(a) @ z
        n = _unit_normal(fit[:2])
        # the paws of the tilted robot stand a little nearer to the slope: lift by the largest gap
        return fit[2] + jp.max(z - a @ fit) + height / n[2], _tilt(n)


def _unit_normal(grad):
    n = jp.array([-grad[0], -grad[1], 1.0])
    return n / jp.linalg.norm(n)


def _tilt(n):
    """Quaternion that turns the vertical into the unit vector n."""
    q = jp.array([1.0 + n[2], -n[1], n[0], 0.0])
    return q / jp.linalg.norm(q)
