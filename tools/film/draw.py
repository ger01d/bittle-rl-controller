"""Step 2: the field of robots, one picture after the other -> frames/f_<k>.jpg.

MuJoCo draws ~1300 robots from the 64 simulated ones. look "plain" is the fast check (1.5 s per picture), "anime" the film.
"""
import math
import os
import re

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import scene
from .scene import BLOCK, ORDERS, PITCH, PLACES, ROBOTS, STAGE, SUBSTEPS

FLOOR, RANGE = -0.50, 0.80                    # height field: lowest point, range [m]
SKY = (0.050, 0.075, 0.135)                   # of the plain picture
COLOURS = np.array([[132, 138, 182], [96, 134, 204], [88, 168, 178], [208, 146, 122], [176, 116, 164], [214, 176, 124],
                    [138, 120, 198]], float)  # one per scene.KINDS
GAP = (30.0, 12.0, 46.0)
EVENING = (np.array([0, 0.35, 0.62, 0.82, 1.0]),
           np.array([(24, 14, 58), (74, 32, 122), (178, 58, 142), (248, 120, 128), (255, 196, 150)], float))


class Detail:
    """Resolution of the blocks: cells per tile, cells between two tiles."""

    def __init__(self, cells, gap, lines):
        self.cells, self.gap, self.lines = cells, gap, lines
        self.step, self.n = cells + gap, 8 * (cells + gap)
        self.dx = PITCH / self.step
        o = (np.arange(cells) - (cells - 1) / 2) * self.dx
        self.x, self.y = np.meshgrid(o, o)


def evening(rows, hor):
    """Colours of the evening sky, (rows, 3)."""
    return np.stack([np.interp(rows, EVENING[0] * hor, EVENING[1][:, i]) for i in range(3)], 1)


def font(path, size):
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(int(0.8 * size))


class Field:
    """The field in MuJoCo. Blocks near the camera get the fine height fields."""
    NEAR, ALL = 6, 52

    def __init__(self, xml_path, ground, width, height, plain):
        self.ground, self.plain = ground, plain
        self.size = (width, height) if plain else (2 * width, 2 * height)
        self.details = {"H": Detail(46, 4, True), "L": Detail(16, 2, False)} if plain else \
                       {"H": Detail(60, 5, True), "L": Detail(22, 2, False)}
        xml = re.sub(r'<texture[^>]*type="skybox"[^>]*/>', "", open(xml_path).read())
        assets = f'<texture name="sky" type="skybox" builtin="flat" rgb1="{SKY[0]} {SKY[1]} {SKY[2]}" width="16" height="96"/>'
        for level, d in self.details.items():
            half = (d.n - 1) * d.dx / 2
            for v in range(len(ORDERS)):
                n = f"{level}{v}"
                assets += (f'<texture name="t{n}" type="2d" builtin="flat" rgb1="1 1 1" width="{d.n}" height="{d.n}"/>'
                           f'<material name="m{n}" texture="t{n}" texrepeat="1 1" texuniform="false" specular="0" shininess="0"/>'
                           f'<hfield name="h{n}" nrow="{d.n}" ncol="{d.n}" size="{half} {half} {RANGE} .01"/>')
        blocks = ""
        for i in range(self.ALL):
            n = f'{"H" if i < self.NEAR else "L"}{i % len(ORDERS)}'
            blocks += (f'<geom name="block{i}" type="hfield" hfield="h{n}" material="m{n}" contype="0" conaffinity="0" '
                       'pos="0 0 -50"/>')
        xml = xml.replace("</asset>", assets + "</asset>", 1).replace("<worldbody>", "<worldbody>" + blocks, 1)
        m = self.m = mujoco.MjModel.from_xml_string(xml)
        v = m.vis
        v.global_.offwidth, v.global_.offheight = self.size
        v.global_.fovy = math.degrees(scene.FOV)
        v.headlight.ambient[:], v.headlight.diffuse[:] = 0.58, 0.55
        v.quality.offsamples, v.quality.numquads = (4 if plain else 0), 1
        v.quality.numslices, v.quality.numstacks = (8, 4) if plain else (12, 5)
        m.stat.extent, v.map.znear, v.map.zfar, v.map.fogstart, v.map.fogend = 1.0, 0.05, 60.0, 6.0, 21.0
        v.rgba.fog[:] = [*SKY, 1]
        self.robot = [g for g in range(m.ngeom) if m.geom_bodyid[g] > 0]
        self.blocks = [m.geom(f"block{i}").id for i in range(self.ALL)]
        for g in range(m.ngeom):              # the planes of the training are not shown
            if m.geom_bodyid[g] == 0 and g not in self.blocks:
                m.geom_rgba[g, 3] = 0
        self.static, self.d = mujoco.MjData(m), mujoco.MjData(m)
        self.static.qpos[2] = -40.0           # its own robot out of sight
        self.renderer = mujoco.Renderer(m, self.size[1], self.size[0], max_geom=90000)
        flags = self.renderer.scene.flags
        flags[mujoco.mjtRndFlag.mjRND_SHADOW] = flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        flags[mujoco.mjtRndFlag.mjRND_FOG] = int(plain)

    def _tile(self, d, g, x, y):
        """Heights above the tile's zero and colours."""
        px, py = d.x + x, d.y + y
        rough = self.ground.rough(g, px, py)
        z = scene.hill_height(g, px, py) - scene.hill_height(g, x, y) + rough
        kind = self.ground.kind(g)
        c = COLOURS[kind] * np.where(kind >= 2, 0.90 + 0.13 * np.clip(rough / 0.02, 0, 1.3), 1.0)[..., None]
        if d.lines:                           # every 10 cm
            line = [np.abs(np.mod(p + 0.05, 0.1) - 0.05) < 0.55 * d.dx for p in (px, py)]
            c = np.where((line[0] | line[1])[..., None], 0.89 * c, c)
        return z, c

    def _upload(self, data, t):
        """This moment's ground into the height fields and textures."""
        m, context = self.m, self.renderer._mjr_context
        for level, d in self.details.items():
            tiles = []
            for k in range(ROBOTS):
                z, c = self._tile(d, scene.one(data, t, k), *data["q"][t, k, :2])
                tiles.append((np.clip((z + data["sink"][t, k] - FLOOR) / RANGE, 0, 1), c, 0.52 * c.mean((0, 1))))
            for v, robots in enumerate(ORDERS):
                z, c = np.zeros((d.n, d.n), np.float32), np.full((d.n, d.n, 3), GAP)
                for place, k in enumerate(robots):
                    r, q = (place // 8) * d.step + d.gap // 2, (place % 8) * d.step + d.gap // 2
                    c[r - 1:r + d.cells + 1, q - 1:q + d.cells + 1] = tiles[k][2]               # the sides of the tile
                    z[r:r + d.cells, q:q + d.cells], c[r:r + d.cells, q:q + d.cells] = tiles[k][:2]
                h, tex = m.hfield(f"h{level}{v}").id, m.texture(f"t{level}{v}").id
                m.hfield_data[m.hfield_adr[h]:m.hfield_adr[h] + d.n ** 2] = z.ravel()
                mujoco.mjr_uploadHField(m, context, h)
                c = np.clip(c, 0, 255).astype(np.uint8)[::-1]
                if m.tex_nchannel[tex] == 4:
                    c = np.dstack([c, np.full((d.n, d.n), 255, np.uint8)])
                m.tex_data[m.tex_adr[tex]:m.tex_adr[tex] + c.size] = c.ravel()
                mujoco.mjr_uploadTexture(m, context, tex)

    def draw(self, data, t, cam):
        """-> RGB picture, depth buffer."""
        m, aspect = self.m, self.size[0] / self.size[1]
        self._upload(data, t)
        blocks = cam.blocks(aspect)[:self.ALL]
        for i, g in enumerate(self.blocks):
            m.geom_pos[g] = (0, 0, -50)
            if i < len(blocks):
                n = f'{"H" if i < self.NEAR else "L"}{scene.order(*blocks[i])}'
                m.geom_pos[g] = (blocks[i][0] * BLOCK, blocks[i][1] * BLOCK, FLOOR)
                m.geom_dataid[g], m.geom_matid[g] = m.hfield("h" + n).id, m.material("m" + n).id
        view = mujoco.MjvCamera()
        view.distance, view.azimuth, view.elevation = 3.0, math.degrees(cam.azimuth), -math.degrees(scene.PITCH_DOWN)
        view.lookat[:] = cam.pos + 3.0 * cam.forward
        option, perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
        mujoco.mj_kinematics(m, self.static)
        mujoco.mj_comPos(m, self.static)
        r, d = self.renderer, self.d
        r.update_scene(self.static, view, option)
        z = scene.body_height({n: data[n][t] for n in scene.GROUND + ("q", "sink")})
        places = [np.argsort(o) for o in ORDERS]
        for k in range(ROBOTS):
            d.qpos[:15] = data["q"][t, k]
            d.qpos[:3] = (0, 0, z[k])
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            pos = d.geom_xpos[self.robot].copy()
            for b in blocks:
                at = np.array([*(np.array(b) * BLOCK + PLACES[places[scene.order(*b)][k]]), 0.0])
                if cam.sees(at + (0, 0, z[k]), 0.13, aspect):
                    d.geom_xpos[self.robot] = pos + at
                    mujoco.mjv_addGeoms(m, d, option, perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, r.scene)
        if not self.plain:                    # the anime look does the shading: pure colours
            r.scene.nlight = 1
            light = r.scene.lights[0]
            light.ambient[:], light.diffuse[:], light.specular[:] = 1.0, 0.0, 0.0
        rgb, depth = np.empty((*self.size[::-1], 3), np.uint8), np.empty(self.size[::-1], np.float32)
        r._gl_context.make_current()
        mujoco.mjr_render(r._rect, r.scene, r._mjr_context)
        mujoco.mjr_readPixels(rgb, depth, r._rect, r._mjr_context)
        return rgb[::-1], depth[::-1]


def anime_picture(field, rgb, depth, cam, size):
    from . import anime
    w, h = field.size
    hor, v = scene.horizon(h), field.m.vis.map
    first = int(hor) - 160
    c = anime.apply(rgb, depth, cam, scene.focal(h), first, v.znear, v.zfar)
    sky_rows = int(hor) + 420
    out = np.empty((h, w, 3), np.uint8)
    sky = np.repeat(evening(np.arange(sky_rows), hor)[:, None], w, 1).astype(np.float32)
    drift, rng = scene.focal(h) * math.tan(cam.azimuth - math.pi / 2), np.random.default_rng(4)      # the stars stay in the sky
    xs, ys = (rng.integers(0, int(1.6 * w), 260) + drift) % (1.6 * w) - 0.3 * w, rng.integers(0, int(0.55 * hor), 260)
    for x, y, r in zip(xs, ys, rng.choice([2, 2, 3, 4], 260)):
        cv2.circle(sky, (int(x), int(y)), int(r), (226, 210, 255), -1)
    out[:sky_rows] = sky
    there = c[..., 3] > 0
    out[first:][there] = c[there][:, :3]
    return cv2.resize(out, size, interpolation=cv2.INTER_AREA)


def write(img, text, falls, title, font_path, note):
    """Title, stage, number of falls and a note at the bottom. Sizes for 1080 x 1920."""
    im = Image.fromarray(img)
    d, s, w, h = ImageDraw.Draw(im), im.width / 1080, im.width, im.height
    ink = dict(stroke_width=round(5 * s), stroke_fill=(26, 14, 48))
    d.text((44 * s, 40 * s), title.upper(), font=font(font_path, int(80 * s)), fill=(255, 214, 20), **ink)
    d.text((46 * s, 142 * s), text.upper(), font=font(font_path, int(50 * s)), fill="white", **ink)
    d.text((w - 44 * s, 58 * s), f"FALLS: {falls}", font=font(font_path, int(50 * s)), anchor="ra",
           fill=(255, 122, 110) if falls else (150, 240, 190), **ink)
    d.text((w - 44 * s, h - 40 * s), note.upper(), font=font(font_path, int(27 * s)), fill="white", anchor="rs", **ink)
    return im


def pictures(stages, names, xml_path, ground, out, which, look="anime", title="", font_path=None,
             note=""):
    """Draws the pictures in `which` that are not there yet."""
    which = [k for k in which if not os.path.exists(os.path.join(out, f"f_{k:04d}.jpg"))]
    if not which:
        return
    plain = look == "plain"
    size = (720, 1280) if plain else (1080, 1920)
    field, n, loaded = Field(xml_path, ground, *size, plain), len(stages) * STAGE, None
    for k in which:
        s, t = k // STAGE, k % STAGE * SUBSTEPS
        if loaded != s:
            data, loaded = dict(np.load(stages[s])), s
            falls = np.cumsum(data["fell"].sum(1))
        cam = scene.camera(k, n)
        rgb, depth = field.draw(data, t, cam)
        img = rgb if plain else anime_picture(field, rgb, depth, cam, size)
        path = os.path.join(out, f"f_{k:04d}")
        im = write(np.ascontiguousarray(img), names[s], int(falls[t]), title, font_path, note)
        im.save(path + ".tmp.jpg", quality=95, subsampling=0)
        os.replace(path + ".tmp.jpg", path + ".jpg")
        print("drawn", k, flush=True)
