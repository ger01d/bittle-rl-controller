"""Servo speed test: firmware limits (servo_step.h), host protocol with stop rules (robot.py servospeed), evaluation."""
import csv
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
robot_tool = pytest.importorskip("robot")
import servo_speed  # noqa: E402


def test_firmware_limits(tmp_path):
    (tmp_path / "t.cpp").write_text('#include "servo_step.h"\n#include <iostream>\n#include <string>\nint main() { std::string l; while (std::getline(std::cin, l)) '
                                    '{ ServoStep s; const char *e = parseServoStep(l.c_str(), s); std::cout << (e ? e : "ok") << "\\n"; } }\n')
    exe = str(tmp_path / "t")
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Werror", "-I", os.path.join(ROOT, "firmware", "bittle_rl_dev"), "-o", exe, str(tmp_path / "t.cpp")], check=True)
    good = ["15 -30 30 60", " 8 0 20 0", "12 30 -30 300\r"]
    bad = ["", "7 0 10 50", "16 0 10 50", "4 0 10 50", "15 -31 30 60", "15 0 45 60", "15 nan 10 60", "15 0 nan 60", "15 0 10 -1", "15 0 10 301", "15 0 10", "15 0 10 50 9"]
    out = subprocess.run([exe], input="\n".join(good + bad) + "\n", capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[:3] == ["ok"] * 3 and "ok" not in out[3:3 + len(bad)]


class Fake(threading.Thread):
    """Answers '?', 'c' and 'W' like the firmware; the joint follows step_curve."""

    def __init__(self, fd, volts=8.1, fail_at=None, answer="nan"):
        super().__init__(daemon=True)
        self.fd, self.volts, self.fail_at, self.answer, self.steps, self.log = fd, volts, fail_at, answer, 0, []

    def run(self):
        buf = b""
        while True:
            try:
                buf += os.read(self.fd, 64)
            except OSError:
                return
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.log.append(line.decode())
                f = line.decode().split()
                if f[0] == "?":
                    out = f"BATT {self.volts:.2f} V (raw now {self.volts:.2f} V)\n"
                elif f[0] == "c":
                    out = "Calibration pose\n"
                else:
                    self.steps += 1
                    a, b, w = float(f[2]), float(f[3]), int(f[4])
                    q = a + np.sign(b - a) * servo_speed.step_curve([w], abs(b - a), 900, 4, 14, 8)[0]
                    m = self.answer if self.steps == self.fail_at else f"{q:.2f}"
                    out = f"W {f[1]} {a:.1f} {b:.1f} {w} {w * 1000 + 3} {m} 1500 4\n"
                os.write(self.fd, out.encode())


def run(tmp_path, dof=(15,), wait=robot_tool.SPEED_WAITS, repeat=1, angles=(-30.0, 30.0), one_way=False, **kw):
    master, slave = os.openpty()
    fake = Fake(master, **kw)
    fake.start()
    r = robot_tool.Robot(os.ttyname(slave), usb_reset=False)

    class A:
        pass
    a = A()
    a.dof, a.wait, a.repeat, a.angles, a.one_way, a.out = list(dof), list(wait), repeat, list(angles), one_way, str(tmp_path / "s.csv")
    try:
        robot_tool.cmd_servospeed(r, a)
    finally:
        r.close()
        rows = list(csv.reader(open(a.out))) if os.path.exists(a.out) else []
        fake.result = rows
        run.last = fake
    return rows


def test_records_and_recovers_the_speed(tmp_path, capsys):
    rows = run(tmp_path)
    assert tuple(rows[0]) == robot_tool.SPEED_COLS and len(rows) == 1 + 2 * len(robot_tool.SPEED_WAITS)
    servo_speed.main([str(tmp_path / "s.csv")])
    d = servo_speed.load([str(tmp_path / "s.csv")])
    m = d["to_deg"] > 0
    f = servo_speed.fit(d["waited_us"][m] / 1000, d["measured_deg"][m] + 30, 60.0)
    assert f[0] == pytest.approx(900, rel=0.05) and "lower back left" in capsys.readouterr().out


@pytest.mark.parametrize("answer", ["nan", "80.0", "-60.0"])
def test_stops_at_the_first_bad_reading(tmp_path, answer):
    with pytest.raises(SystemExit, match="STOPPED"):
        run(tmp_path, fail_at=3, answer=answer)
    assert run.last.steps == 3 and len(run.last.result) == 4                 # nothing sent after it, readings kept


def test_refuses_without_moving(tmp_path):
    with pytest.raises(SystemExit, match="battery"):
        run(tmp_path, volts=2.3)
    assert run.last.log == ["?"]
    for bad in ({"angles": (-40.0, 30.0)}, {"dof": (7,)}, {"wait": (400,)}):
        with pytest.raises(SystemExit, match="within"):
            run(tmp_path, **bad)
        assert run.last.log == []


@pytest.mark.parametrize("vmax", [446.0, 890.0, 1430.0])
def test_separates_slow_and_fast(vmax):
    t = np.repeat(np.array(robot_tool.SPEED_WAITS, float), 3)
    y = servo_speed.step_curve(t, 60.0, vmax, 3.0, 25.0, 10.0) + np.random.default_rng(0).normal(0, 1.5, len(t))
    assert servo_speed.slope(t, y, 60.0) == pytest.approx(vmax, rel=0.12)
    assert servo_speed.fit(t, y, 60.0)[0] == pytest.approx(vmax, rel=0.12)


def test_fit_holds_the_measured_servo():
    """fit_modal --vmax / --clip: damping and kp follow the force, so the speed stays the measured one."""
    pytest.importorskip("modal")
    sys.path.insert(0, os.path.join(ROOT, "modal_train"))
    from fit_modal import measured_servo
    for force in (0.2, 0.6):
        c = measured_servo({"force": force, "kp": 5.0, "sdamp": 1.0}, 1322.0, 26.0)
        assert np.degrees(force / (c["sdamp"] * 0.0186)) == pytest.approx(1322) and np.degrees(force / c["kp"]) == pytest.approx(26)
    assert measured_servo({"force": 0.3, "kp": 5.0, "sdamp": 1.0}) == {"force": 0.3, "kp": 5.0, "sdamp": 1.0}
