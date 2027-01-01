"""The anime look: flat tones, ink lines, white contours and evening haze, from the plain colours and the depth of a picture."""
import jax
import jax.numpy as jp
import numpy as np

SKY_KEY = (13, 19, 34)                        # colour of the empty sky in the plain picture (draw.SKY)
HAZE = jp.array([255.0, 186.0, 150.0])
INK = jp.array([40.0, 26.0, 66.0])
FAR_AWAY = 60.0


def _widen(x, k):
    return jax.lax.reduce_window(x, -jp.inf, jax.lax.max, (k, k), (1, 1), "SAME")


def _widen_round(x, r):
    """Like a disc of radius r, from three boxes."""
    boxes = (2 * r + 1, 2 * (r // 3) + 1), (2 * (r // 3) + 1, 2 * r + 1), (2 * int(0.75 * r) + 1,) * 2
    wide = [jax.lax.reduce_window(x, -jp.inf, jax.lax.max, b, (1, 1), "SAME") for b in boxes]
    return jp.maximum(jp.maximum(wide[0], wide[1]), wide[2])


def _blend(c, colour, share):
    return c * (1 - share[..., None]) + jp.asarray(colour) * share[..., None]


def _near(rgb, colour, tol):
    return jp.all(jp.abs(rgb - jp.array(colour)) < tol, axis=-1)


@jax.jit
def look(rgb, depth, focal, first_row, mid_row, right, up, forward, near, far):
    """rgb, depth: rows first_row .. of the picture (depth buffer, reversed z). Returns RGBA, alpha 0 = sky."""
    rgb = rgb.astype(jp.int32)
    z = near * far / (far - near) / (depth + near / (far - near))
    sky = (depth <= 0) | (z > 40) | (_near(rgb, SKY_KEY, 4) & (z > 12))
    z = jp.where(sky, FAR_AWAY, z)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    body = (r > 240) & (jp.abs(g - 178) < 10) & (b < 14) & ~sky
    dark = (r < 58) & (jp.abs(r - g) < 4) & (b - r < 18) & (b >= r - 3) & ~sky
    robot = body | dark
    part = jp.where(body, 3, jp.where(dark, 1 + (r > 35), 0))

    # surface normals in the world, from the depth
    h, w = z.shape
    x, y = jp.meshgrid(jp.arange(w) - w / 2 + 0.5, jp.arange(h) + first_row - mid_row + 0.5)
    p = jp.stack([x / focal * z, -y / focal * z, -z], -1)
    n = jp.cross(jp.roll(p, -2, 0) - jp.roll(p, 2, 0), jp.roll(p, -2, 1) - jp.roll(p, 2, 1))
    n = n / (jp.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
    n = n * jp.sign(-(n * p).sum(-1, keepdims=True))
    n = n[..., :1] * right + n[..., 1:2] * up - n[..., 2:] * forward

    # robots in three tones, the ground softly shaded: a tile keeps its colour while the ground below it turns
    sun = jp.array([-0.45, -0.35, 0.82])
    light = n @ (sun / jp.linalg.norm(sun))
    hi, mid = (light > 0.74)[..., None], (light > 0.35)[..., None]
    tone = jp.where(hi, jp.array([1.123, 1.08, 1.015]),
                    jp.where(mid, jp.array([0.806, 0.756, 0.857]), jp.array([0.416, 0.374, 0.582])))
    s = jp.clip((light - 0.15) / 0.7, 0, 1)
    s = (s * s * (3 - 2 * s))[..., None]
    c = rgb.astype(jp.float32)
    grey = c.mean(-1, keepdims=True)
    c = jp.clip(grey + 1.12 * (c - grey), 0, 255)
    c = jp.where(dark[..., None], jp.array([64.0, 58.0, 104.0]), c)
    c = jp.where(body[..., None], jp.array([255.0, 204.0, 34.0]), c)
    shade = jp.array([0.60, 0.56, 0.80]) * (1 - s) + jp.array([1.09, 1.06, 1.03]) * s
    c = jp.clip(jp.where(robot[..., None], c * tone, c * shade), 0, 255)

    # ink: outlines of robots and tiles; folds of the ground only as a hint
    step = jp.maximum(jp.abs(z - jp.roll(z, 2, 0)), jp.abs(z - jp.roll(z, 2, 1)))
    bend = jp.maximum(1 - (n * jp.roll(n, 3, 0)).sum(-1), 1 - (n * jp.roll(n, 3, 1)).sum(-1))
    other = (part != jp.roll(part, 2, 0)) | (part != jp.roll(part, 2, 1))
    at_robot = robot | jp.roll(robot, 2, 0) | jp.roll(robot, 2, 1)
    edge = (step > 0.05 + 0.03 * z) | (at_robot & ((step / jp.maximum(z, 0.1) > 0.03) | other | ((bend > 0.45) & (z < 9))))
    fold = ((bend > 0.35) & ~at_robot & ~edge) * jp.clip((4.2 - z) / 2.2, 0, 1) * 0.38
    fold = jax.lax.reduce_window(fold, 0.0, jax.lax.add, (3, 3), (1, 1), "SAME") / 9
    ink = jp.where(z < 2.6, _widen(edge.astype(jp.float32), 3) > 0, edge)
    cols = jp.arange(w)
    ink = ink & (jp.arange(h)[:, None] < h - 6) & (cols > 6) & (cols < w - 6)

    # white contour of the near robots
    mask = robot.astype(jp.float32)
    robot_z = -_widen(jp.where(robot, -z, -99.0), 13)
    rim = (_widen_round(mask, 6) > 0) & (_widen_round(mask, 3) <= 0) & ~robot & (robot_z < 3.6) & (z > robot_z - 0.02)

    c = jp.where(rim[..., None], jp.array([255.0, 250.0, 255.0]), c)
    c = _blend(c, [52.0, 34.0, 84.0], fold)
    c = _blend(c, INK, jp.clip((10.5 - z) / 7.5, 0, 1) * ink)
    c = _blend(c, HAZE, jp.clip((z - 3.4) / 14.5, 0, 1) ** 0.8)
    return jp.concatenate([jp.clip(c, 0, 255), (~sky)[..., None] * 255.0], -1).astype(jp.uint8)


def apply(rgb, depth, cam, focal, first_row, near, far):
    """Anime picture from row first_row on (numpy RGBA)."""
    vec = [jp.asarray(v, jp.float32) for v in (cam.right, cam.up, cam.forward)]
    return np.asarray(look(rgb[first_row:], depth[first_row:], np.float32(focal), np.float32(first_row),
                           np.float32(len(rgb) / 2), *vec, np.float32(near), np.float32(far)))
