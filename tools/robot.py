#!/usr/bin/env python3
"""Talk to the Bittle RL firmware over USB or Bluetooth.

    python tools/robot.py [--port /dev/ttyACM0 | --bt] info
    python tools/robot.py [...] upload --run runs/my_walk             # policy.bin -> robot flash (both firmwares)
    python tools/robot.py [...] builtin                               # back to the compiled-in policy
    python tools/robot.py [...] imu [--seconds 30]                    # live IMU obs sign check
    python tools/robot.py [...] jointtest [--dof 9 13] [--amp 20] [--read]   # robot LIFTED: slow single-joint
                                                                    # moves, --read: measured vs commanded
    python tools/robot.py [...] pad [--seconds 20]                    # DualShock firmware: stick -> command live
    python tools/robot.py [...] drive [--seconds 60] [--run runs/X]   # DualShock firmware: telemetry while driving
    python tools/robot.py [...] imucal                                # IMU level calibration: robot ON THE
                                                                    # FLOOR in the zero pose, still
    python tools/robot.py [...] calib [--adjust 13 -3 ...] [--save]
        # smooth ramp to the zero pose, nudge servo zero offsets (OpenCat DOF, degrees, relative;
        # lower legs: negative = up), optionally save to NVS. The robot keeps holding the pose.
        # DOF: 8 LF upper, 9 RF upper, 10 RB upper, 11 LB upper,
        #      12 LF lower, 13 RF lower, 14 RB lower, 15 LB lower
    python tools/robot.py [...] run --seconds 5 [--run runs/X]        # developer firmware: ramp, policy, telemetry CSV
        [--cmd 0.05 [--curv 2] | --sweep 0.03 0.08 5 4 | --curve 0.055 2.5 4]
        [--program 4 0.055 0 0 0 -0.04 0 0 0 0.055 0]
        # speed command: constant (optionally a curve, kappa 1/m, + = left; negative v = backward),
        # on-board speed staircase, curve course (kappa 0, +k/2, +k, 0, -k/2, -k, 0), or a program
        # (HOLD, then v/kappa pairs, v = 0: stand); --seconds = its length

--bt connects to the paired "BittleRLCtrl" robot with a direct RFCOMM socket (no rfcomm/sudo);
pair once with `bluetoothctl pair <MAC>`. --bt-mac overrides the lookup by name.
USB opens reset the ESP32 (DTR); the tool waits for the boot banner. Ctrl-C always stops:
any byte to the firmware during G mode is an emergency stop (the robot parks in the zero pose and
holds it). The servos are never switched off -- power the robot off to relax them.
"""
import argparse
import csv
import datetime
import math
import os
import re
import socket
import subprocess
import sys
import time
import zlib

import serial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAUD = 921600          # firmware fork uses 921600 on USB (telemetry bandwidth)
# Telemetry line during G mode (firmware loop): "T <loop_ms> obs[0:30] action[0:8] cmd_vx cmd_yaw"
T_COLS = (["loop_ms"] + [f"quat_{c}" for c in "wxyz"] + ["angvel_x", "angvel_y"]
          + [f"jpos_{i}" for i in range(8)] + [f"jvel_{i}" for i in range(8)]
          + [f"last_act_{i}" for i in range(8)] + [f"act_{i}" for i in range(8)] + ["cmd_vx", "cmd_yaw"])


# --------------------------------------------------------------------------- link
class BluetoothLink:
    """Serial-like wrapper around an RFCOMM socket (ESP32 BluetoothSerial SPP, channel 1)."""

    def __init__(self, mac, channel=1, timeout=0.2):
        self.sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
        self.sock.settimeout(10.0)
        self.sock.connect((mac, channel))
        self.sock.settimeout(timeout)
        self.buf = b""

    def write(self, data):
        self.sock.sendall(data)

    def flush(self):
        pass

    def readline(self):
        while b"\n" not in self.buf:
            try:
                chunk = self.sock.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            self.buf += chunk
        if b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            return line + b"\n"
        line, self.buf = self.buf, b""
        return line

    def reset_input_buffer(self):
        self.sock.setblocking(False)
        try:
            while self.sock.recv(4096):
                pass
        except (BlockingIOError, socket.timeout):
            pass
        finally:
            self.sock.settimeout(0.2)
        self.buf = b""

    def close(self):
        self.sock.close()


def find_bittle_mac(name="BittleRLCtrl"):
    # `devices Paired` is empty on some bluez versions -> fall back to all known devices
    for cmd in (["bluetoothctl", "devices", "Paired"], ["bluetoothctl", "devices"]):
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            m = re.search(r"Device ([0-9A-F:]{17}) (.+)", line.strip())
            if m and m.group(2).strip() == name:
                return m.group(1)
    return None


class Robot:
    def __init__(self, port, usb_reset, link=None):
        self.ser = link if link is not None else serial.Serial(port, BAUD, timeout=0.2)
        if usb_reset:
            try:
                self.wait_for("Ready.", 8.0, echo=True)    # boot banner after the DTR reset
            except TimeoutError:
                print("  (no boot banner -- board did not reset on open; continuing)")
        self.ser.reset_input_buffer()

    def send(self, text):
        self.ser.write(text.encode() if isinstance(text, str) else text)
        self.ser.flush()

    def readline(self):
        return self.ser.readline().decode(errors="replace").rstrip("\r\n")

    def wait_for(self, prefix, timeout, echo=False):
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = self.readline()
            if line and echo:
                print(f"  < {line}")
            if line and line.startswith(prefix):
                return line
        raise TimeoutError(f"no '{prefix}' within {timeout:.0f}s")

    def lines_for(self, seconds):
        t0 = time.time()
        while time.time() - t0 < seconds:
            line = self.readline()
            if line:
                yield line

    def close(self):
        self.ser.close()


def open_robot(args):
    if args.bt or args.bt_mac:
        mac = args.bt_mac or find_bittle_mac()
        if not mac:
            raise SystemExit("no paired 'BittleRLCtrl' device -- pair once: bluetoothctl pair <MAC>")
        print(f"Bluetooth {mac} ...", flush=True)
        return Robot(None, usb_reset=False, link=BluetoothLink(mac))
    return Robot(args.port, usb_reset=True)


# --------------------------------------------------------------------------- commands
def cmd_info(robot, _args=None):
    robot.send("?\n")
    for line in robot.lines_for(1.0):
        print(f"  {line}")
    robot.send("X\n")
    line = robot.wait_for("SELFTEST", 3.0)
    print(f"  {line}")
    return "PASS" in line


def cmd_upload(robot, args):
    path = os.path.join(args.run, "export", "policy.bin")
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing -- run: python -m bittle_rl_controller.export --run {args.run}")
    final = upload_blob(robot, open(path, "rb").read(), path)
    if final.startswith("ERR"):
        raise SystemExit(1)
    return cmd_info(robot)


def upload_blob(robot, blob, path):
    """`U` upload of a policy.bin (both firmwares, USB or Bluetooth).
    Returns the robot's final DONE/ERR line."""
    crc = zlib.crc32(blob)
    print(f"Uploading {path} ({len(blob):,} bytes, crc {crc:08x})")
    robot.send(f"U {len(blob)} {crc:08x}\n")
    first = robot.wait_for(("READY", "ERR"), 3.0)
    if first.startswith("ERR"):
        raise SystemExit(f"robot: {first}")
    chunk = int(first.split()[1])
    t0 = time.time()
    for off in range(0, len(blob), chunk):
        robot.send(blob[off:off + chunk])
        line = robot.wait_for("", 4.0)
        while not (line.startswith("OK") or line.startswith("ERR")):
            line = robot.wait_for("", 4.0)
        if line.startswith("ERR"):
            raise SystemExit(f"robot: {line}")
        print(f"\r  {int(line.split()[1]):>7,} / {len(blob):,} bytes", end="", flush=True)
    print()
    final = robot.wait_for("", 5.0)
    while not (final.startswith("DONE") or final.startswith("ERR")):
        final = robot.wait_for("", 5.0)
    print(f"  {final}   ({time.time() - t0:.1f} s)")
    return final


def cmd_builtin(robot, _args=None):
    """Back to the policy that is compiled into the firmware."""
    robot.send("R\n")
    print(f"  {robot.wait_for('DONE', 3.0)}")
    return cmd_info(robot)


def cmd_imu(robot, args):
    """Live obs[0:6]; the robot frame of the sim is x forward, y left, z up."""
    import math

    print(__doc__.split("\n")[0])
    print("Heading is zeroed at start. Expected signs (sim convention):")
    print("  nose DOWN        -> pitch > 0, and while moving  rate_y > 0")
    print("  RIGHT side DOWN  -> roll  > 0, and while moving  rate_x > 0")
    print("  turn LEFT (yaw)  -> roll/pitch stay ~0, quat z > 0 (heading is zeroed only at start)")
    print("Ctrl-C to stop.\n")
    robot.send("O\n")
    try:
        t0 = time.time()
        while time.time() - t0 < args.seconds:
            line = robot.readline()
            if not line.startswith("O "):
                continue
            w, x, y, z, rx, ry = (float(v) for v in line.split()[1:7])
            roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
            print(f"\r  roll {roll:+6.1f} deg  pitch {pitch:+6.1f} deg  quat z {z:+.3f}   "
                  f"rate_x {rx:+.2f}  rate_y {ry:+.2f}  (obs units)   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        robot.send("x")
        print()
        robot.wait_for("O END", 2.0)


def imu_attitude(robot, seconds=0.6):
    """Roll/pitch [deg] the policy would see now (firmware `O` stream), median over `seconds`."""
    import math

    robot.send("O\n")
    rows, t0 = [], time.time()
    while time.time() - t0 < seconds:
        line = robot.readline()
        if line.startswith("O ") and len(line.split()) == 7:
            rows.append([float(v) for v in line.split()[1:5]])
    robot.send("x")
    robot.wait_for("O END", 2.0)
    if not rows:
        raise SystemExit("no IMU data from the robot")
    w, x, y, z = (sorted(c)[len(c) // 2] for c in zip(*rows))
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    return roll, pitch


# Default stance per OpenCat DOF 8..15 (= physics.STAND_POSE_DEG mapped through the firmware's
# SERVO_MAP: policy [LFs, LFe, RFs, RFe, LBh, LBk, RBh, RBk] -> DOF [8, 12, 9, 13, 11, 15, 10, 14])
def cmd_imucal(robot, args):
    """IMU level calibration in the zero pose ON THE FLOOR (never at boot: the robot is switched
    on upside down, the battery button is on its belly). Ramps to the zero pose, checks that the
    robot is roughly upright and still, runs the firmware's 'I' (accel + gyro offsets, saved to
    NVS) and waits until the restarted attitude filter has settled near level."""
    robot.send("c\n")
    robot.wait_for("Calibration pose", 4.0)
    time.sleep(1.5)                                   # let the legs and the body settle
    r1, p1 = imu_attitude(robot)
    time.sleep(0.5)
    r2, p2 = imu_attitude(robot)
    print(f"Before: roll {r2:+.1f} deg, pitch {p2:+.1f} deg")
    if max(abs(r2), abs(p2)) > 15:
        raise SystemExit("!! not upright -- put Bittle on a flat floor in the zero pose and retry")
    if max(abs(r2 - r1), abs(p2 - p1)) > 1.0:
        raise SystemExit("!! the robot is moving -- keep it still on the floor and retry")
    print("Calibrating -- do not touch the robot ...", flush=True)
    robot.send("I\n")
    robot.wait_for("ICM calibration done", 15.0)
    t0 = time.time()
    hist = []
    while time.time() - t0 < args.timeout:            # filter restarts at identity: wait for it
        time.sleep(1.0)
        r, p = imu_attitude(robot)
        hist.append((r, p))
        print(f"  t+{time.time() - t0:4.1f}s  roll {r:+5.1f}  pitch {p:+5.1f}", flush=True)
        if len(hist) >= 2 and all(max(abs(a), abs(b)) < 1.0 for a, b in hist[-2:]):
            print(f"IMU level: roll {r:+.1f} deg, pitch {p:+.1f} deg -- saved on the robot.")
            return
    raise SystemExit("!! attitude did not settle within 1 deg of level -- run imucal again "
                     "(robot still and flat?)")


def cmd_calib(robot, args):
    """Calibration pose (all joints 0, smooth ramp), optional relative offset changes, optional
    save. Never sends 'd': switching servos off makes the joints thrash."""
    robot.send("c\n")
    robot.wait_for("Calibration pose", 4.0)
    for joint, off in args.adjust or []:
        robot.send(f"C {joint} {off}\n")
        print("  " + robot.wait_for("Calib[", 3.0))
    if args.save:
        robot.send("K\n")
        print("  " + robot.wait_for("CALIB SAVED", 3.0))
    elif args.adjust:
        print("  (not saved -- the old offsets return at the next reboot; add --save to keep)")
    print("Robot holds the zero pose (servos stay powered until you switch it off).")


JOINT_NAMES = {8: "upper front left", 9: "upper front right", 10: "upper back right", 11: "upper back left",
               12: "lower front left", 13: "lower front right", 14: "lower back right", 15: "lower back left"}


def read_positions(robot, dof=None):
    """Safe servo read-back ('F' / 'F <dof>'): {dof: (measured, commanded)}, measured None = no reply."""
    robot.send("F\n" if dof is None else f"F {dof}\n")
    line = robot.wait_for("FB", 3.0)
    out = {}
    for m in re.finditer(r"(\d+):(\S+) \(cmd (\S+)\)", line):
        meas = None if m.group(2).lower() == "nan" else float(m.group(2))
        out[int(m.group(1))] = (meas, float(m.group(3)))
    return out


def cmd_jointtest(robot, args):
    """Move one joint at a time slowly 0 -> +amp -> -amp -> 0 from the zero pose (robot LIFTED),
    to see or feel a stuck, jerky or weak servo. Commands only ('m DOF angle' in 1 deg steps);
    no position read-back -- that needs detaching the servo, which makes the joints thrash."""
    robot.send("c\n")
    robot.wait_for("Calibration pose", 4.0)
    dt = 1.0 / args.speed                       # seconds per 1-degree step
    for dof in args.dof:
        print(f"DOF {dof:2d} ({JOINT_NAMES[dof]}): 0 -> +{args.amp} -> -{args.amp} -> 0 deg "
              f"(+ = counterclockwise seen from the robot's left side)", flush=True)
        path = (list(range(0, args.amp + 1)) + list(range(args.amp - 1, -args.amp - 1, -1))
                + list(range(-args.amp + 1, 1)))
        errs = []
        for ang in path:
            robot.send(f"m {dof} {ang}\n")
            robot.wait_for(f"j{dof}=", 1.0)
            if ang in (args.amp, -args.amp):
                time.sleep(args.pause)
            if args.read and (ang % 5 == 0):
                meas, _ = read_positions(robot, dof)[dof]
                errs.append((ang, meas))
                print(f"    cmd {ang:+4d}  measured {'nan' if meas is None else f'{meas:+6.1f}'}"
                      f"{'' if meas is None else f'  error {meas - ang:+5.1f}'}", flush=True)
            elif ang in (args.amp, -args.amp):
                print(f"    at {ang:+d} deg", flush=True)
            time.sleep(dt)
        if args.read:
            e = [m - a for a, m in errs if m is not None]
            if e:
                print(f"  => DOF {dof}: mean error {sum(e) / len(e):+.1f}, max |error| {max(abs(x) for x in e):.1f} deg, "
                      f"{len(errs) - len(e)} reads without reply", flush=True)
            else:
                print(f"  => DOF {dof}: NO reply from the servo", flush=True)
        time.sleep(args.pause)
    print("Done -- robot holds the zero pose.")


SPEED_WAITS = (0, 10, 20, 30, 40, 50, 60, 70, 85, 100, 115, 130, 150, 200)      # [ms]
SPEED_COLS = ("dof", "from_deg", "to_deg", "wait_ms", "waited_us", "measured_deg", "pulse_us", "battery_v")


def battery_volts(robot):
    robot.send("?\n")
    volts = None
    for line in robot.lines_for(1.0):
        m = re.match(r"BATT ([\d.]+) V", line)
        volts = float(m.group(1)) if m else volts
    return volts


def cmd_servospeed(robot, args):
    """Servo speed, robot HELD IN THE AIR (developer firmware, 'W'): one joint makes a full-speed step, one position
    reading after a wait, slow way back. Many waits give the curve. Stops at the first reading that is missing or
    implausible; the servos always stay powered."""
    lo, hi = args.angles
    if not (max(abs(lo), abs(hi)) <= 30 and lo < hi and all(8 <= d <= 15 for d in args.dof) and all(0 <= w <= 300 for w in args.wait)):
        raise SystemExit("angles within +-30 deg (low first), DOF 8..15, waits 0..300 ms")
    volts = battery_volts(robot)
    if volts is None or volts < 7.0:
        raise SystemExit(f"battery reads {volts} V -- switch it on / charge it first (nothing was moved)")
    robot.send("c\n")
    robot.wait_for("Calibration pose", 4.0)
    time.sleep(0.5)
    rows, problem = [], None
    try:
        for dof in args.dof:
            print(f"DOF {dof} ({JOINT_NAMES[dof]}), battery {volts:.2f} V", flush=True)
            for rep in range(args.repeat):
                for wait in args.wait:
                    for a, b in ((lo, hi), (hi, lo))[:1 if args.one_way else 2]:
                        robot.send(f"W {dof} {a:g} {b:g} {wait}\n")
                        line = robot.wait_for("W ", 6.0)
                        f = line.split()
                        if f[1] == "ERR" or len(f) != 9:
                            problem = line
                        else:
                            meas = float(f[6])
                            rows.append([dof, a, b, wait, int(f[5]), meas, int(f[7]), volts])
                            print(f"  {a:+.0f} -> {b:+.0f} deg, after {int(f[5]) / 1000:5.1f} ms: {meas:+6.1f}", flush=True)
                            if not lo - 15 <= meas <= hi + 15:           # also true for nan
                                problem = f"no plausible reading: {line}"
                        if problem:
                            return
            volts = battery_volts(robot) or volts
    except TimeoutError as e:
        problem = str(e)
    finally:
        if rows:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", newline="") as fh:
                csv.writer(fh).writerows([SPEED_COLS, *rows])
            print(f"{len(rows)} readings -> {args.out}")
        if problem:
            raise SystemExit(f"!! STOPPED: {problem}")
    print(f"Done, battery {volts:.2f} V -- robot holds the zero pose.")


def cmd_pad(robot, args):
    """DualShock firmware: show the gamepad state and the mapped command live (servos don't move)."""
    t0 = time.time()
    while time.time() - t0 < args.seconds:
        robot.send("p\n")
        try:
            print("  " + robot.wait_for("PAD", 2.0), flush=True)
        except TimeoutError:
            print("  (no answer -- DualShock firmware flashed?)")
        time.sleep(0.1)


def cmd_drive(robot, args):
    """DualShock firmware: record telemetry while you drive with the controller. Turns USB
    streaming on, then only listens; start the session with Options on the pad, stop with Cross.
    At the end of the recording one byte is sent to switch streaming off -- that also stops a
    session that is still running (any byte = stop)."""
    out = args.out
    if out is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(args.run, "robot", f"{stamp}_drive.csv") if args.run else f"drive_{stamp}.csv"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    robot.send("v\n")
    robot.wait_for("streaming ON", 2.0)
    print(f"Recording {args.seconds:.0f} s -- press Options on the controller to start, Cross to stop. Ctrl-C ends.")
    rows = []
    t0 = time.time()
    try:
        while time.time() - t0 < args.seconds:
            line = robot.readline()
            if line.startswith("T "):
                vals = line.split()[1:]
                if len(vals) == len(T_COLS):
                    rows.append([float(v) for v in vals])
            elif line and not line.startswith("v "):
                print(f"  < {line}", flush=True)
    except KeyboardInterrupt:
        print("\n  Ctrl-C")
    finally:
        robot.send("V\n")                   # streaming off (also stops a running session)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(T_COLS)
        w.writerows(rows)
    print(f"Telemetry: {len(rows)} steps -> {out}")


def command_args(args):
    """Command part of the G line: ' [H <cm>] <vx> [kappa]', ' S <v0> <v1> <n> <hold>' or
    ' K <vx> <kmax> <hold>' (none = firmware default)."""
    sweep = getattr(args, "sweep", None)
    if sweep:
        v0, v1, n, hold = sweep
        return f" S {v0:.4f} {v1:.4f} {int(n)} {hold:.2f}"
    program = getattr(args, "program", None)
    if program:
        hold, pairs = program[0], program[1:]
        return f" P {hold:.2f} " + " ".join(f"{v:.4f}" for v in pairs)
    curve = getattr(args, "curve", None)
    if curve:
        v, kmax, hold = curve
        return f" K {v:.4f} {kmax:.3f} {hold:.2f}"
    cmd = getattr(args, "cmd_vx", None)
    if cmd is None:
        return ""
    curv = getattr(args, "curv", 0.0) or 0.0
    drop = getattr(args, "drop", 0.0) or 0.0
    lift = getattr(args, "lift", 0.0) or 0.0
    return (f" H {drop:.2f}" if drop else f" U {lift:.2f}" if lift else "") + f" {cmd:.4f}" + (f" {curv:.3f}" if curv else "")


def tilt_deg(q):
    """Angle between the body's up axis and vertical [deg], from the IMU quaternion (w, x, y, z)."""
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2)))))


def cmd_run(robot, args):
    # The IMU fusion corrects a wrong attitude only slowly (~40 deg/s): right after the robot lay
    # on its back, it can still report "upside down" for seconds. Running the policy on that
    # makes it flail (seen twice). Refuse to start unless the robot reads upright.
    roll, pitch = imu_attitude(robot)
    print(f"IMU attitude before start: roll {roll:+.1f} deg, pitch {pitch:+.1f} deg")
    if abs(roll) > 25 or abs(pitch) > 25:
        raise SystemExit("!! robot does not read upright -- set it upright, wait a few seconds, retry")
    out = args.out
    if out is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(args.run, "robot", f"{stamp}.csv") if args.run else f"robot_{stamp}.csv"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    robot.send("V\n")
    robot.wait_for("streaming OFF", 2.0)
    cmd_info(robot)
    print(f"\nStarting: ramp to stance, hold, then the policy for {args.seconds:.1f} s. Ctrl-C stops.")
    robot.send("v\n")
    robot.wait_for("streaming ON", 2.0)
    # The firmware enforces the duration itself (+0.5 s margin), so the robot stops even if
    # this program or the link dies.
    robot.send(f"G {args.seconds + 0.5:.1f}{command_args(args)}\n")
    rows = []
    stopped = False
    try:
        robot.wait_for("POLICY RUNNING", 5.0, echo=True)
        t0 = time.time()
        stop_file = getattr(args, "stop_file", None)
        if stop_file and os.path.exists(stop_file):
            os.remove(stop_file)
        while time.time() - t0 < args.seconds:
            if stop_file and os.path.exists(stop_file):     # interactive stop (`touch` the file)
                print("  stop file -> stopping")
                os.remove(stop_file)
                break
            line = robot.readline()
            if line.startswith("T "):
                vals = line.split()[1:]
                if len(vals) == len(T_COLS):
                    rows.append([float(v) for v in vals])
                    if tilt_deg(rows[-1][1:5]) > getattr(args, "tilt_stop", 50.0):
                        print(f"  tipped over ({len(rows) * 0.02:.1f} s) -> stopping")
                        break
            elif line:
                print(f"  < {line}")
                if "EMERGENCY" in line or "safety" in line:
                    stopped = True
                    break
    except KeyboardInterrupt:
        print("\n  Ctrl-C")
    except OSError as exc:                   # link lost (robot off, battery empty, out of range)
        print(f"\n  !!! link lost: {exc} -- the firmware stops on Bluetooth disconnect / run limit")
        stopped = True
    finally:
        try:
            if not stopped:
                robot.send("x")              # any byte = emergency stop in G mode
                try:
                    print(f"  < {robot.wait_for('EMERGENCY STOP', 2.0)}")
                except TimeoutError:
                    print("\n  !!! NO STOP CONFIRMATION FROM THE ROBOT -- switch it off if it still moves !!!\n")
            robot.send("V\n")
        except OSError as exc:
            print(f"\n  !!! could not send stop ({exc}) -- check the robot")
    # Telemetry is written in every case, also after a lost link.
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(T_COLS)
        w.writerows(rows)
    hz = len(rows) / args.seconds if rows else 0
    print(f"Telemetry: {len(rows)} steps (~{hz:.0f} Hz) -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/ttyACM0", help="BiBoard USB-C (CH343) = /dev/ttyACM0")
    p.add_argument("--bt", action="store_true", help="Bluetooth (paired 'BittleRLCtrl', RFCOMM socket)")
    p.add_argument("--bt-mac", help="Bluetooth MAC instead of looking up 'BittleRLCtrl'")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    up = sub.add_parser("upload", help="send a trained policy to the robot (kept after power-off)")
    up.add_argument("--run", required=True)
    sub.add_parser("builtin", help="back to the policy compiled into the firmware")
    imu = sub.add_parser("imu")
    imu.add_argument("--seconds", type=float, default=60)
    cal = sub.add_parser("calib")
    cal.add_argument("--adjust", type=int, nargs=2, action="append", metavar=("DOF", "DEG"),
                     help="change a servo zero offset by DEG (relative; repeatable)")
    cal.add_argument("--save", action="store_true", help="write the offsets to the robot's NVS")
    jt = sub.add_parser("jointtest")
    jt.add_argument("--dof", type=int, nargs="+", default=list(range(8, 16)), help="DOFs to move (8..15)")
    jt.add_argument("--amp", type=int, default=20, help="amplitude [deg] around the zero pose")
    jt.add_argument("--speed", type=float, default=20.0, help="deg/s")
    jt.add_argument("--pause", type=float, default=1.0, help="seconds to rest at the ends")
    jt.add_argument("--read", action="store_true", help="read the servo position every 5 deg (safe read-back)")
    ss = sub.add_parser("servospeed", help="robot held in the air: one joint at a time, full-speed steps")
    ss.add_argument("--dof", type=int, nargs="+", required=True, help="joints (8..15)")
    ss.add_argument("--angles", type=float, nargs=2, default=[-30.0, 30.0], metavar=("LOW", "HIGH"), help="step between these [deg]")
    ss.add_argument("--wait", type=int, nargs="+", default=list(SPEED_WAITS), help="reading after this many ms")
    ss.add_argument("--repeat", type=int, default=3)
    ss.add_argument("--one-way", action="store_true", help="only LOW -> HIGH")
    ss.add_argument("--out", required=True, help="CSV path")
    ic = sub.add_parser("imucal")
    ic.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for the filter to settle")
    pd = sub.add_parser("pad")
    pd.add_argument("--seconds", type=float, default=20.0)
    dr = sub.add_parser("drive")
    dr.add_argument("--seconds", type=float, default=60.0)
    dr.add_argument("--run", help="run dir; telemetry goes to <run>/robot/<stamp>_drive.csv")
    dr.add_argument("--out", help="explicit CSV path")
    run = sub.add_parser("run")
    run.add_argument("--seconds", type=float, help="policy time (default 5 s, or the sweep's length)")
    run.add_argument("--cmd", dest="cmd_vx", type=float, metavar="VX", help="constant speed command [m/s]")
    run.add_argument("--sweep", type=float, nargs=4, metavar=("V0", "V1", "N", "HOLD"),
                     help="staircase V0 -> V1 in N levels, HOLD s each, then back down")
    run.add_argument("--curv", type=float, default=0.0, metavar="K",
                     help="with --cmd: curvature [1/m], + = left (curve policies only)")
    run.add_argument("--drop", type=float, default=0.0, metavar="CM",
                     help="with --cmd: body this much lower [cm] (policies with a body height command)")
    run.add_argument("--lift", type=float, default=0.0, metavar="CM",
                     help="with --cmd: higher steps by this much [cm] (policies with a lift command; not with --drop)")
    run.add_argument("--curve", type=float, nargs=3, metavar=("V", "KMAX", "HOLD"),
                     help="curve course at speed V: kappa 0, +K/2, +K, 0, -K/2, -K, 0, HOLD s each")
    run.add_argument("--program", type=float, nargs="+", metavar="HOLD_V_K",
                     help="HOLD then v/kappa pairs (v < 0 backward, v = 0 stand), up to 12 segments")
    run.add_argument("--run", help="run dir; telemetry goes to <run>/robot/<stamp>.csv")
    run.add_argument("--out", help="explicit CSV path")
    run.add_argument("--tilt-stop", type=float, default=50.0, metavar="DEG", help="stop when the body tips further than this")
    run.add_argument("--stop-file", help="stop as soon as this file exists (interactive runs)")
    args = p.parse_args()
    if args.cmd == "run" and args.drop and args.lift:
        p.error("--drop and --lift: the paws only lift higher at normal height")
    if args.cmd == "run" and args.seconds is None:
        if args.program and (len(args.program) < 3 or len(args.program[1:]) % 2 or len(args.program[1:]) > 24):
            p.error("--program takes HOLD then 1..12 v/kappa pairs")
        args.seconds = ((2 * int(args.sweep[2]) - 1) * args.sweep[3] if args.sweep else
                        7 * args.curve[2] if args.curve else
                        len(args.program[1:]) // 2 * args.program[0] if args.program else 5.0)

    robot = open_robot(args)
    try:
        {"info": cmd_info, "upload": cmd_upload, "builtin": cmd_builtin, "imu": cmd_imu, "run": cmd_run,
         "calib": cmd_calib, "jointtest": cmd_jointtest, "imucal": cmd_imucal,
         "servospeed": cmd_servospeed, "pad": cmd_pad, "drive": cmd_drive}[args.cmd](robot, args)
    finally:
        robot.close()


if __name__ == "__main__":
    main()
