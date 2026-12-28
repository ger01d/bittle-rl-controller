"""tools/robot.py against a fake firmware on a pseudo-terminal (host-side protocol only:
`U` upload with chunk ACKs and CRC, `?`/`X` info, `G` run + telemetry + stop)."""
import os
import sys
import threading
import time
import zlib

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
robot_tool = pytest.importorskip("robot")


class FakeFirmware(threading.Thread):
    def __init__(self, fd):
        super().__init__(daemon=True)
        self.fd, self.received, self.stop = fd, b"", False
        self.refuse = False
        self.quat = "1.0 0.0 0.0 0.0"            # upright; tests may set an upside-down one

    def w(self, text):
        os.write(self.fd, text.encode())

    def read_line(self):
        buf = b""
        while not buf.endswith(b"\n"):
            buf += os.read(self.fd, 1)
        return buf.decode().strip()

    def run(self):
        while not self.stop:
            try:
                line = self.read_line()
            except OSError:
                return
            if line == "?":
                self.w("POLICY fake source=flash\nIMU ICM42670\n")
            elif line == "X":
                self.w("SELFTEST fake n=4 max_err=1.0e-07 infer_us=900 PASS\n")
            elif line == "R":
                self.w("DONE fake (compiled-in)\n")
            elif line.startswith("U ") and self.refuse:
                self.w("ERR policy larger than 128 kB\n")
            elif line.startswith("U "):
                size, crc = int(line.split()[1]), int(line.split()[2], 16)
                self.w("READY 256\n")
                data = b""
                while len(data) < size:
                    want = min(256, size - len(data))
                    chunk = b""
                    while len(chunk) < want:
                        chunk += os.read(self.fd, want - len(chunk))
                    data += chunk
                    self.w(f"OK {len(data)}\n")
                self.received = data
                self.w("DONE fake (%d bytes)\n" % size if zlib.crc32(data) == crc else "ERR crc\n")
            elif line == "O":                      # IMU obs stream until any byte
                os.set_blocking(self.fd, False)
                while True:
                    try:
                        if os.read(self.fd, 1):
                            break
                    except BlockingIOError:
                        pass
                    self.w(f"O {self.quat} 0.0 0.0\n")
                    time.sleep(0.05)
                os.set_blocking(self.fd, True)
                self.w("O END\n")
            elif line == "v":
                self.w("streaming ON\n")
            elif line == "V":
                self.w("streaming OFF\n")
            elif line.split()[0] == "G":
                self.w("AUTONOMOUS ON\nPOLICY RUNNING\n")
                os.set_blocking(self.fd, False)
                while True:
                    try:
                        if os.read(self.fd, 1):
                            break
                    except BlockingIOError:
                        pass
                    self.w("T 20 " + " ".join(["0.1"] * 40) + "\n")
                    time.sleep(0.02)
                os.set_blocking(self.fd, True)
                self.w("EMERGENCY STOP (key)\n")


@pytest.fixture()
def robot():
    master, slave = os.openpty()
    fake = FakeFirmware(master)
    fake.start()
    r = robot_tool.Robot(os.ttyname(slave), usb_reset=False)
    yield r, fake
    fake.stop = True
    r.close()


def test_upload_roundtrip(robot, tmp_path):
    r, fake = robot
    run = tmp_path / "run"
    (run / "export").mkdir(parents=True)
    blob = os.urandom(60152)
    (run / "export" / "policy.bin").write_bytes(blob)

    class A:
        pass
    a = A()
    a.run = str(run)
    assert robot_tool.cmd_upload(r, a)
    assert fake.received == blob


def test_upload_refused_by_the_robot(robot):
    r, fake = robot
    fake.refuse = True
    t0 = time.time()
    with pytest.raises(SystemExit, match="larger than 128 kB"):      # its reason, at once instead of a timeout
        robot_tool.upload_blob(r, bytes(300), "x")
    assert time.time() - t0 < 2


def test_back_to_the_compiled_in_policy(robot):
    r, _ = robot
    assert robot_tool.cmd_builtin(r)


def test_run_records_telemetry(robot, tmp_path):
    r, _ = robot

    class A:
        pass
    a = A()
    a.seconds, a.run, a.out = 0.5, None, str(tmp_path / "t.csv")
    robot_tool.cmd_run(r, a)
    rows = open(a.out).read().strip().split("\n")
    assert rows[0].split(",")[0] == "loop_ms" and len(rows[0].split(",")) == 41
    assert rows[0].split(",")[-2:] == ["cmd_vx", "cmd_yaw"]
    assert len(rows) > 5


def test_run_refuses_when_not_upright(robot, tmp_path):
    r, fake = robot
    fake.quat = "0.07 0.996 0.0 -0.06"         # what the IMU reported in the two invalid runs

    class A:
        pass
    a = A()
    a.seconds, a.run, a.out = 0.5, None, str(tmp_path / "t.csv")
    with pytest.raises(SystemExit, match="upright"):
        robot_tool.cmd_run(r, a)
    assert not os.path.exists(a.out)


def test_command_args_for_g_line():
    class A:
        pass
    a = A()
    a.sweep, a.cmd_vx, a.curve, a.curv, a.program = None, None, None, 0.0, None
    assert robot_tool.command_args(a) == ""
    a.cmd_vx = 0.05
    assert robot_tool.command_args(a) == " 0.0500"
    a.curv = 2.0
    assert robot_tool.command_args(a) == " 0.0500 2.000"
    a.curve = [0.055, 2.5, 4]
    assert robot_tool.command_args(a) == " K 0.0550 2.500 4.00"
    a.sweep = [0.03, 0.08, 5, 4]
    assert robot_tool.command_args(a) == " S 0.0300 0.0800 5 4.00"
    a.sweep = None
    a.program = [4, 0.055, 0, 0, 0, -0.04, 0]
    assert robot_tool.command_args(a) == " P 4.00 0.0550 0.0000 0.0000 0.0000 -0.0400 0.0000"


def test_command_args_for_height_and_steps():
    class A:
        sweep = curve = program = None
        cmd_vx, curv, drop, lift = 0.05, 0.0, 1.5, 0.0
    assert robot_tool.command_args(A()) == " H 1.50 0.0500"
    A.drop, A.lift = 0.0, 2.0
    assert robot_tool.command_args(A()) == " U 2.00 0.0500"


def test_tilt():
    """Angle of the body's up axis: the heading does not matter; used to stop a run after a fall."""
    c, s = 0.5 ** 0.5, 0.5 ** 0.5
    assert robot_tool.tilt_deg([1, 0, 0, 0]) == pytest.approx(0)
    assert robot_tool.tilt_deg([c, 0, 0, s]) == pytest.approx(0)
    assert robot_tool.tilt_deg([c, s, 0, 0]) == pytest.approx(90)
    assert robot_tool.tilt_deg([0, 1, 0, 0]) == pytest.approx(180)


def test_run_stops_after_a_fall(robot, tmp_path):
    r, fake = robot

    class A:
        seconds, run, out, tilt_stop = 5.0, None, str(tmp_path / "t.csv"), -1.0    # every row counts as a fall
    robot_tool.cmd_run(r, A())
    assert len(open(A.out).read().strip().split("\n")) == 2
