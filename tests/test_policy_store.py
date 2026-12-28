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


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_uploads_on_a_simulated_flash(tmp_path):
    files = {"policy_a": "bittle_step_64_48_32", "policy_b": "bittle_step_64_48_32", "big": "bittle_step"}
    for name, run in files.items():
        (tmp_path / name).write_bytes(renamed(run, name))
    assert (tmp_path / "big").stat().st_size > 69632      # the limit of firmware 1.2
    exe = str(tmp_path / "store_harness")
    subprocess.run(["g++", "-O1", "-g", "-fsanitize=address,undefined", "-std=c++17", "-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY",
                    "-DIK_LEAN=2", "-DIK_DROP_MAX_CM=1.4f", "-DIK_LIFT_MAX_CM=1.75f", "-I", os.path.join(ROOT, "tests", "esp_stub"),
                    "-o", exe, os.path.join(ROOT, "tests", "store_harness.cpp")], check=True)
    out = subprocess.run([exe] + [str(tmp_path / n) for n in files], capture_output=True, text=True)
    assert out.stdout.startswith("OK"), out.stdout + out.stderr[-2000:]
    assert out.returncode == 0


def test_both_firmwares_share_the_store_and_the_flash_layout():
    for f in ("policy_store.h", "partitions.csv"):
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
