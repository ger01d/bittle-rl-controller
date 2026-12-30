"""Policy upload of both firmwares (policy_store.h) on the host, against a simulated flash: slots, reboot, broken
and interrupted uploads, back to the compiled-in policy."""
import os
import shutil
import struct
import subprocess
import zlib

import pytest

from bittle_rl_controller import export

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FW = [os.path.join(ROOT, "firmware", d) for d in ("bittle_rl_dualshock", "bittle_rl_dev")]


def renamed(run, name):
    """policy.bin of a released run with another name (32 bytes in front of the test count and the weights)."""
    blob = open(os.path.join(ROOT, "pretrained", run, "export", "policy.bin"), "rb").read()[:-4]
    old = run.encode().ljust(32, b"\0")
    assert blob.count(old) == 1
    blob = blob.replace(old, name.encode().ljust(32, b"\0"))
    return blob + struct.pack("<I", zlib.crc32(blob))


STEP = ["-DIK_LEAN=2"]
PAWS = ["-DIK_PAWS", "-DIK_PAW_RANGE_CM=2.0f", "-DIK_PAW_RATE_S=0.15f", "-DIK_SWING_H_FRONT=1.5f", "-DIK_SWING_H_REAR=2.0f"]


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
@pytest.mark.parametrize("flags, small, big, in_ram", [(STEP, "bittle_step_64_48_32", "bittle_step", False),
                                                       (PAWS, "bittle_stairs_64", "bittle_rough", True)])
def test_uploads_on_a_simulated_flash(tmp_path, flags, small, big, in_ram):
    files = {"policy_a": small, "policy_b": small, "big": big}
    for name, run in files.items():
        (tmp_path / name).write_bytes(renamed(run, name))
    assert (tmp_path / "big").stat().st_size > 65536
    assert ((tmp_path / "policy_a").stat().st_size < 32768) == in_ram     # the harness checks that these weights go to RAM
    exe = str(tmp_path / "store_harness")
    subprocess.run(["g++", "-O1", "-g", "-fsanitize=address,undefined", "-std=c++17", "-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY",
                    "-DIK_DROP_MAX_CM=1.4f", "-DIK_LIFT_MAX_CM=1.75f", *flags, "-I", os.path.join(ROOT, "tests", "esp_stub"),
                    "-o", exe, os.path.join(ROOT, "tests", "store_harness.cpp")], check=True)
    out = subprocess.run([exe] + [str(tmp_path / n) for n in files], capture_output=True, text=True)
    assert out.stdout.startswith("OK"), out.stdout + out.stderr[-2000:]
    assert out.returncode == 0


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_sensor_in_one_transfer(tmp_path):
    exe = str(tmp_path / "imu_harness")
    subprocess.run(["g++", "-O1", "-g", "-fsanitize=address,undefined", "-std=c++17", "-Wall", "-I", os.path.join(ROOT, "tests", "esp_stub"),
                    "-o", exe, os.path.join(ROOT, "tests", "imu_harness.cpp")], check=True)
    out = subprocess.run([exe], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.startswith("OK"), out.stdout + out.stderr[-2000:]


def test_both_firmwares_share_the_store_and_the_flash_layout():
    for f in ("policy_store.h", "imu_burst.h", "step_timing.h", "partitions.csv"):
        assert open(os.path.join(FW[0], f)).read() == open(os.path.join(FW[1], f)).read(), f
    rows = [[c.strip() for c in line.split(",")] for line in open(os.path.join(FW[0], "partitions.csv"))
            if line.strip() and not line.startswith("#")]
    parts = {r[0]: (int(r[3], 0), int(r[4], 0)) for r in rows}
    end = 0x9000
    for off, size in parts.values():
        assert off == end, parts                                  # no gaps, no overlaps
        end = off + size
    assert end == 0x400000                                        # 4 MB flash
    assert parts["nvs"] == (0x9000, 0x5000)                       # calibration and paired controllers stay
    assert parts["policy"][0] % 0x10000 == 0 and parts["policy"][1] == 2 * export.FIRMWARE_BLOB_MAX
