"""What all steps of the film share: the ground under the robots, their places on the field and the camera's path.

64 robots are simulated, each on its own ground. Every robot stands in the middle of a tile that shows the ground around it, so
the ground moves and the robot stays. 8 x 8 tiles are a block; the field is this block repeated to the horizon, in 4 orders.
"""
import math
from typing import NamedTuple

import numpy as np

from bittle_rl_controller import terrain as T

FPS = 25
STAGE = 200                   # pictures per training stage (8 s)
SUBSTEPS = 2                  # control steps (50 Hz) per picture
OVERLAP = 30                  # pictures in which the next stage takes over
ROBOTS = 64
TILE = 0.35                   # [m]
PITCH = TILE / 0.9            # from tile to tile
BLOCK = 8 * PITCH
ORDERS = [np.random.default_rng(30 + v).permutation(ROBOTS) for v in range(4)]     # ORDERS[v][place] = robot
PLACES = np.array([((i % 8 - 3.5) * PITCH, (i // 8 - 3.5) * PITCH) for i in range(ROBOTS)])
GROUND = ("slope", "rough", "patch", "yaw", "hill_at", "patch_at", "patch_yaw")    # of Terrain.make() that shape the ground
KINDS = ("flat", "slope", "bumps", "plates", "cables", "small plates", "stairs")
PITCH_DOWN, FOV = math.radians(20.0), math.radians(61.0)                            # camera: below the horizon, height of view
FAR = 22.5                    # nothing is drawn further away [m]


def order(ix, iy):
    """Which of the 4 orders the block (ix, iy) has."""
    return (ix * 2 + iy * 3 + (ix * iy) % 3) % len(ORDERS)


class Camera(NamedTuple):
    pos: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    azimuth: float

    def sees(self, p, radius, aspect):
        v, t = np.asarray(p) - self.pos, math.tan(FOV / 2)
        z = v @ self.forward
        return ((z > -radius) & (z < FAR + radius) & (np.abs(v @ self.right) < z * t * aspect + 1.3 * radius)
                & (np.abs(v @ self.up) < z * t + 1.3 * radius))

    def project(self, p, width, height):
        """Points (N, 3) -> x, y in the picture, distance along the view."""
        v, f = np.asarray(p) - self.pos, focal(height)
        z = v @ self.forward
        return width / 2 + v @ self.right / z * f, height / 2 - v @ self.up / z * f, z

    def blocks(self, aspect):
        """Visible blocks, the nearest first."""
        cx, cy = np.round(self.pos[:2] / BLOCK).astype(int)
        b = [(ix, iy) for ix in range(cx - 7, cx + 8) for iy in range(cy - 2, cy + 10)]
        b = [i for i in b if self.sees((i[0] * BLOCK, i[1] * BLOCK, 0.0), 0.72 * BLOCK, aspect)]
        return sorted(b, key=lambda i: math.hypot(i[0] * BLOCK - self.pos[0], i[1] * BLOCK - self.pos[1]))


def camera(k, n):
    """Camera at picture k of n: forward at 12.5 cm/s, turning by 9 degrees over the film."""
    az = math.radians(86.0 + 9.0 * k / n)
    fwd = np.array([math.cos(PITCH_DOWN) * math.cos(az), math.cos(PITCH_DOWN) * math.sin(az), -math.sin(PITCH_DOWN)])
    right = np.array([math.sin(az), -math.cos(az), 0.0])
    return Camera(np.array([0.4 + 0.5 * k / n, 0.005 * k, 1.08]), fwd, right, np.cross(right, fwd), az)


def film_length(n):
    return n - OVERLAP * (n // STAGE - 1)


def moment(m, n):
    """Film picture m -> drawn picture, the one of the next stage (None outside a wave), position in the wave 0 .. 1."""
    for s in range(n // STAGE):
        first = s * STAGE + (OVERLAP if s else 0)
        last = (s + 1) * STAGE - (OVERLAP if (s + 1) * STAGE < n else 0)
        if m < last - first:
            return first + m, None, 0.0
        m -= last - first
        if m < OVERLAP:
            return last + m, last + OVERLAP + m, (m + 0.5) / OVERLAP
        m -= OVERLAP
    raise ValueError("after the end of the film")


def focal(height):
    return height / 2 / math.tan(FOV / 2)


def horizon(height):
    """Row of the horizon."""
    return height / 2 - focal(height) * math.tan(PITCH_DOWN)


def _softplus(a):
    return np.logaddexp(0.0, a)


def _hill(x, y):
    """terrain._hill for numpy arrays."""
    d = T.TILE / 2 - T.HILL_BORDER - np.maximum(np.abs(np.mod(x, T.TILE) - T.TILE / 2), np.abs(np.mod(y, T.TILE) - T.TILE / 2))
    top = T.TILE / 2 - T.HILL_BORDER - T.HILL_TOP
    return T.HILL_SOFT * (_softplus(d / T.HILL_SOFT) - _softplus((d - top) / T.HILL_SOFT))


def _turn(yaw, x, y):
    c, s = np.cos(yaw), np.sin(yaw)
    return c * x - s * y, s * x + c * y


def hill_height(g, x, y):
    """Height of the ground without its roughness [m]. g: GROUND values, arrays as x and y or single ones."""
    a, b = _turn(g["yaw"], x, y)
    return g["slope"] * _hill(a + g["hill_at"][..., 0], b + g["hill_at"][..., 1])


class Ground:
    """The ground as it is, not as the centre of a paw feels it."""

    def __init__(self, terrain_cfg):
        terrain = T.Terrain(terrain_cfg)
        if not terrain.walls:
            raise ValueError("the film needs a run with terrain.walls")
        self.solid = np.asarray(terrain.solid)

    def rough(self, g, x, y):
        if g["rough"] <= 0:
            return np.zeros_like(x)
        a, b = _turn(g["patch_yaw"], x, y)
        n = self.solid.shape[1]
        i = np.mod(np.floor((a + g["patch_at"][0]) / T.CELL).astype(int), n)
        j = np.mod(np.floor((b + g["patch_at"][1]) / T.CELL).astype(int), n)
        return self.solid[int(g["patch"]), i, j]

    def height(self, g, x, y):
        return hill_height(g, x, y) + self.rough(g, x, y)

    @staticmethod
    def kind(g):
        """Index into KINDS."""
        return 2 + int(g["patch"]) // T.LEVELS if g["rough"] > 0 else int(g["slope"] > 0)


def one(data, t, robot):
    """Ground of one robot at control step t."""
    return {n: data[n][t, robot] for n in GROUND}


def body_height(data):
    """Height of every robot above the zero of its tile, (T, robots)."""
    return data["q"][..., 2] - hill_height(data, data["q"][..., 0], data["q"][..., 1]) + data["sink"]
