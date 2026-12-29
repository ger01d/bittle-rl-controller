#!/usr/bin/env python3
"""Make a copy of a firmware sketch with another pretrained policy compiled in. The normal sketch stays as it is.

    python scripts/make_sketch.py bittle_rough            # DualShock firmware
    python scripts/make_sketch.py bittle_rough --dev      # developer firmware

Writes firmware/build_<policy>/bittle_rl_dualshock (or bittle_rl_dev). Open the .ino in there with the Arduino IDE and
flash it as usual, or let the flash scripts do both: POLICY=bittle_rough firmware/flash_dualshock.sh [PORT].
Needs the third-party drivers (python scripts/fetch_firmware_deps.py). Only the Python standard library is used.
"""
import argparse
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def make(policy, sketch, root=ROOT, need_drivers=True):
    header = os.path.join(root, "pretrained", policy, "export", "policy_weights.h")
    if not os.path.isfile(header):
        have = sorted(d for d in os.listdir(os.path.join(root, "pretrained"))
                      if os.path.isfile(os.path.join(root, "pretrained", d, "export", "policy_weights.h")))
        raise SystemExit(f"no {os.path.relpath(header, root)}; policies with a header: {', '.join(have) or 'none'}")
    src = os.path.join(root, "firmware", sketch)
    if need_drivers and not os.path.isfile(os.path.join(src, "ESP32Servo.h")):
        raise SystemExit("Missing drivers: run python scripts/fetch_firmware_deps.py")
    out = os.path.join(root, "firmware", f"build_{policy}", sketch)
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(src):                 # overwrites its own files of an earlier call
        if os.path.isfile(os.path.join(src, name)) and name != "policy_weights.h":
            shutil.copyfile(os.path.join(src, name), os.path.join(out, name))
    shutil.copyfile(header, os.path.join(out, "policy_weights.h"))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy", help="folder in pretrained/, e.g. bittle_rough")
    p.add_argument("--dev", action="store_true", help="the developer firmware instead of the DualShock firmware")
    args = p.parse_args(argv)
    print(make(args.policy, "bittle_rl_dev" if args.dev else "bittle_rl_dualshock"))


if __name__ == "__main__":
    sys.exit(main())
