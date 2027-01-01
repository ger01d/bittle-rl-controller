"""Step 3, only for the anime look: the sun, a stream of light from every robot into it, and a wave of light that brings the
next stage -> final/s_<m>.jpg. Works on the finished pictures of step 2, about 1 s per picture.
"""
import math
import os

import cv2
import numpy as np

from . import scene
from .draw import evening
from .scene import BLOCK, FPS, ORDERS, PLACES, ROBOTS, STAGE, SUBSTEPS

W, H = 1080, 1920
GROUND_ROW = 442                      # where the field meets the sky
TEXT_TOP, TEXT_BOTTOM = 203, 1830     # rows with text: they stay where they are
SUN_ROW, SUN_R = 428.0, 124.0
BREATH = 0.18                         # the sun's glow [1/s]
WARM = np.array([255, 214, 110], np.float32)
XX, YY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def add(img, light):
    """Light on light: gets brighter, never burns out."""
    return 255 - (255 - img) * (1 - np.clip(light, 0, 255) / 255)


def sun_x(k, n):
    """The sun stands still in the sky while the camera turns."""
    return W / 2 + scene.focal(H) * math.tan(scene.camera(k, n).azimuth - math.pi / 2)


def flash(p):
    """The sun lights up at the start of a wave."""
    return math.sin(math.pi * min(1.0, p / 0.55)) if 0 < p < 0.55 else 0.0


def paint_sun(img, x, t, burst):
    """Calm glowing sun behind the field, half below the horizon."""
    a, b = 200, 480
    old, yy, xx = img[a:b].astype(np.float32), YY[a:b], XX[a:b]
    field = cv2.GaussianBlur(((old[..., 1] < 191.5) & (yy > 431)).astype(np.float32), (3, 3), 0)     # the haze over the field
    field = np.where(yy > 468, 1.0, field)[..., None]
    r = np.hypot(xx - x, yy - SUN_ROW) / SUN_R
    beat = float(smooth(0.5 + 0.5 * math.sin(2 * math.pi * BREATH * t)))
    glow = np.exp(-np.maximum(r - 1, 0) / (0.62 + 0.16 * beat + 0.4 * burst)) * (0.62 + 0.12 * beat + 0.25 * burst)
    sky = add(old, (glow * smooth((yy - 204) / 120))[..., None] * WARM)
    d = np.sqrt(np.clip(1 - r * r, 0, 1))[..., None]
    calm = np.array([255, 204, 82]) * (1 - d) + np.array([255, 232, 142]) * d
    bright = np.array([255, 216, 102]) * (1 - d) + np.array([255, 246, 188]) * d
    disc = calm + (bright - calm) * min(1.6, beat + 0.6 * burst)
    edge = np.clip((1 - r) * SUN_R + 0.5, 0, 1)[..., None]
    out = img.copy()
    out[a:b] = ((sky * (1 - edge) + disc * edge) * (1 - field) + old * field).clip(0, 255)
    return out


def wave_row(p, x):
    """Row of the wave of light at the columns x, and how near it is (0 horizon .. 1 bottom)."""
    row = GROUND_ROW - 6 + (H - GROUND_ROW + 190) * np.clip((p - 0.06) / 0.88, 0, 1) ** 2.1
    near = max(row - GROUND_ROW, 1) / (H - GROUND_ROW)
    return row - 150 * near * ((np.asarray(x) - W / 2) / (W / 2)) ** 2, near


def blend_stages(old, new, shift, p):
    """A wave of light rolls from the horizon to the camera, behind it is the next stage. shift: way of the sun between both."""
    e = float(smooth(p))
    fixed = np.where(YY < TEXT_TOP, 0, np.clip((TEXT_BOTTOM - YY) / 900, 0, 1))

    def moved(img, d):
        return cv2.remap(img, XX - (d * fixed).astype(np.float32), YY, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    old, new = moved(old, -shift * e), moved(new, shift * (1 - e))
    row, near = wave_row(p, XX)
    width, sky, q = 5 + 70 * near, YY < GROUND_ROW, np.clip((p - 0.06) / 0.88, 0, 1)
    share = np.where(sky, smooth((p - 0.3) / 0.4), np.clip((row - YY) / (0.22 * width) + 0.5, 0, 1))
    share = np.where(YY < TEXT_TOP, np.clip((p - 0.43) / 0.14, 0, 1), share)[..., None]
    img = old * (1 - share) + new * share
    d, on = (YY - row) / width, ~sky * min(1, q * 12) * min(1, (1 - q) * 14)
    core = (np.exp(-(d / 0.2) ** 2) * on)[..., None]
    halo = (np.exp(-np.abs(np.where(d < 0, d / 2.6, d / 0.8))) * on * 0.55)[..., None]
    img = img * (1 - core) + np.array([255, 252, 226]) * core + np.array([255, 196, 70]) * halo * (1 - core)
    if p < 0.45:                      # it rises at the horizon
        img += (np.exp(-((YY - GROUND_ROW) / 26) ** 2) * math.sin(math.pi * p / 0.45) * 0.55)[..., None] * np.array([255, 230, 170])
    return img.clip(0, 255)


class Streams:
    """One thread from every robot into the sun. It belongs to the place on the field and stays there through all stages."""

    def __init__(self, stages, n):
        self.n, self.z, self.fell = n, [], []
        for path in stages:
            data = dict(np.load(path))
            self.z.append(scene.body_height(data) + 0.016)
            fade = np.exp(-np.arange(90) / 28.0)                          # a fall makes the thread brighter for a while
            self.fell.append(np.stack([np.convolve(f, fade)[:len(data["fell"])] for f in data["fell"].T], 1))
        self.blocks = {}

    def _block(self, b):
        """x, y, robot and the look of the threads of a block: start, bend, speed, angle and distance in the sun."""
        if b not in self.blocks:
            rng = np.random.default_rng([b[0] + 1000, b[1] + 1000])
            u = rng.random((ROBOTS, 5)) * [1, 2, 0.5, 2 * math.pi, 1] + [0, -1, 0.75, 0, 0]
            u[:, 4] = np.sqrt(u[:, 4])
            self.blocks[b] = np.column_stack([np.array(b) * BLOCK + PLACES, ORDERS[scene.order(*b)], u])
        return self.blocks[b]

    def _ends(self, k, threads):
        robots, s, t = threads[:, 2].astype(int), k // STAGE, k % STAGE * SUBSTEPS
        x, y, z = scene.camera(k, self.n).project(np.column_stack([threads[:, :2], self.z[s][t, robots]]), W, H)
        return np.stack([x, y, z, self.fell[s][t, robots]])

    def draw(self, img, k, k2, p, sun, t):
        """k2, p: next stage and position in a wave (None: no wave). During a wave the light runs back to the robots."""
        cam, burst = scene.camera(k, self.n), flash(p)
        threads = np.concatenate([self._block(b) for b in cam.blocks(W / H) if math.dist(np.array(b) * BLOCK, cam.pos[:2]) < 19])
        ends = self._ends(k, threads)
        if k2 is not None:
            ends = np.where(ends[1] < wave_row(p, ends[0])[0], self._ends(k2, threads), ends)
        lines, light, s = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32), np.linspace(0, 1, 40)[:, None]
        for (x, y, z, fell), (start, bend, speed, angle, dist) in zip(ends.T, threads[:, 3:]):
            if not (0.9 < z < 15 and -60 < x < W + 60 and GROUND_ROW + 12 < y < H + 80):
                continue
            end = np.array([sun + 0.84 * SUN_R * dist * math.cos(angle), SUN_ROW - 6 - 0.8 * SUN_R * dist * abs(math.sin(angle))])
            rise = y - end[1]
            c1 = (x + 60 * bend + 14 * math.sin(1.1 * t + angle), y - 0.48 * rise)
            c2 = (end[0] + 0.13 * (x - sun) + 16 * bend, max(end[1] + 0.15 * rise, 452))
            curve = ((1 - s) ** 3 * (x, y) + 3 * (1 - s) ** 2 * s * c1 + 3 * (1 - s) * s ** 2 * c2 + s ** 3 * end)
            pts = np.round(curve * 16).astype(np.int32)
            fade = min(1, (15 - z) / 4) * min(1, (z - 0.9) / 0.35) * float(np.clip(1.25 - 0.105 * z, 0.27, 1))
            wide, fell = 1 if z > 2 else 2, min(1, fell)
            colour = np.array([255, 214, 120]) * (1 - fell) + np.array([255, 244, 190]) * fell
            colour = colour * fade * (0.46 + 0.22 * burst + 0.34 * fell)
            cv2.polylines(lines, [pts], False, colour.tolist(), wide, cv2.LINE_AA, 4)
            for i in range(2 if z < 5 else 1):                            # a shimmer runs along the thread
                a = (0.42 * speed * t + start + i / 2) % 1
                if k2 is not None and p < 0.9:
                    a = 1 - (1.35 * p + 0.25 * start + 0.12 * i) % 1
                j = int(a * 39)
                shine = 0.5 * min(1, 1.1 * fade) * min(1, 9 * a) * min(1, 9 * (1 - a))
                bit = pts[max(0, j - 3):min(39, j + 3) + 1]
                cv2.polylines(light, [bit], False, (shine * np.array([255, 236, 170])).tolist(), wide, cv2.LINE_AA, 4)
        glow = (cv2.GaussianBlur(light, (0, 0), 8) * 2.3 * np.array([1, 0.78, 0.45])
                + cv2.GaussianBlur(lines, (0, 0), 6) * 1.3 * np.array([1, 0.72, 0.40]))
        inside = (np.clip((1 - np.hypot(XX - sun, YY - SUN_ROW) / SUN_R) / 0.05, 0, 1) * np.clip((444 - YY) / 5, 0, 1))[..., None]
        out = add(img, lines + glow * (1 - 0.82 * inside))                # in the sun the threads melt into its light
        out = add(out, 0.55 * lines * inside)
        return add(out, light * (1 - 0.6 * inside))


def pictures(frames, stages, out, which):
    n, streams = len(stages) * STAGE, None
    for m in which:
        path = os.path.join(out, f"s_{m:04d}")
        if os.path.exists(path + ".jpg"):
            continue
        streams = streams or Streams(stages, n)
        t, (k, k2, p) = m / FPS, scene.moment(m, n)

        def sunny(i):
            return paint_sun(cv2.imread(os.path.join(frames, f"f_{i:04d}.jpg"))[..., ::-1], sun_x(i, n), t, flash(p))
        img, sun = sunny(k), sun_x(k, n)
        if k2 is not None:
            shift = sun - sun_x(k2, n)
            img, sun = blend_stages(img, sunny(k2), shift, p), sun - shift * float(smooth(p))
        img = streams.draw(img.astype(np.float32), k, k2, p, sun, t)
        cv2.imwrite(path + ".tmp.jpg", img[..., ::-1].clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        os.replace(path + ".tmp.jpg", path + ".jpg")
        print("finished", m, flush=True)
