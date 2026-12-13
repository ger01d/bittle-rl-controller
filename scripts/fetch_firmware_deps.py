#!/usr/bin/env python3
"""Download the third-party firmware drivers into both firmware sketches.

    python scripts/fetch_firmware_deps.py          # download, check, install
    python scripts/fetch_firmware_deps.py --clean  # remove them again

The firmware needs three driver libraries that are NOT part of this repository (they have their
own licenses, see THIRD_PARTY.md). They are taken from Petoi's OpenCatEsp32 repository at a fixed
commit, checked against SHA-256 hashes, and copied next to the .ino files:

    src/PetoiESP32Servo/  ESP32Servo, ESP32PWM, ESP32Tone, analogWrite   (LGPL-2.1)
    src/mpu6050/src/      I2Cdev, MPU6050 (+ DMP), helper_3dmath          (MIT, Jeff Rowberg)
    src/icm42670/         ICM42670P + InvenSense inv_imu driver           (InvenSense license)
                          petoi_icm42670p (Petoi wrapper)                 (MIT, Petoi)

One small change is applied: petoi_icm42670p.h makes the Madgwick quaternion `q` public (the
firmware reads it). Only the Python standard library is used; no git needed.
"""
import argparse
import hashlib
import os
import sys
import urllib.request

REPO = "PetoiCamp/OpenCatEsp32-Quadruped-Robot"
COMMIT = "161a5c2da5dbcfefeef1125918aa22d3b9219686"
URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SKETCHES = [os.path.join(ROOT, "firmware", "bittle_rl_dualshock"), os.path.join(ROOT, "firmware", "bittle_rl_dev")]

FILES = {   # upstream path -> SHA-256 of the upstream file
    "src/PetoiESP32Servo/analogWrite.cpp": "fe9a1364ac3e1fc851c369c8e6d76ffd7779a81e6517b61afa4766ced865674a",
    "src/PetoiESP32Servo/analogWrite.h": "7adbe2343a59229f870a497452892a84fa9dd309ebcd63e6502138a3404b68cd",
    "src/PetoiESP32Servo/ESP32PWM.cpp": "78705b0ff5b0501328249def17aa33b07c9c0ca2fe7cef9adbb57bb8f952304d",
    "src/PetoiESP32Servo/ESP32PWM.h": "224203056a38dc401fc3ef564b80b4c3707f28c2bfe5d5037f4389147bffedb3",
    "src/PetoiESP32Servo/ESP32Servo.cpp": "805430f84fee0cc495d0ea52d46cb1be66e93b91bc10a793d7ceba7396903111",
    "src/PetoiESP32Servo/ESP32Servo.h": "f3892196dda2bb389330345a380ba9d75e47841c30851077938c595f7e6c88f8",
    "src/PetoiESP32Servo/ESP32Tone.cpp": "f4d04b9b3d39e8067fa477b3b9c69063b305511be62d0337d7861272d9d5a3f9",
    "src/PetoiESP32Servo/ESP32Tone.h": "df5bb8632f276f44bc207199755bdc151e51f6805856e82f8c43b0f78fa0a4b2",
    "src/mpu6050/src/helper_3dmath.h": "29b425b34c05b679a312af745402bb189798f9b1c510fe55f17403cb764f5311",
    "src/mpu6050/src/I2Cdev.cpp": "b15057231b706c9a29620c3014c045248da6be2dab293924132d9d8a8b40999f",
    "src/mpu6050/src/I2Cdev.h": "970a255856b22944f792f1e0e553bd86184871779ec173359ca1010b1eb95277",
    "src/mpu6050/src/MPU6050_6Axis_MotionApps_V6_12.h": "7586abeb5a310f9139d3ee3ce5bf6db4421d23ae2de903d4f3adf4f0b4c93436",
    "src/mpu6050/src/MPU6050.cpp": "2c6c71f0df44c8ec9c1aa248f328c0ae976464f0ae6b92e94f288a7594c5dc03",
    "src/mpu6050/src/MPU6050.h": "51f266c7a00c9272f51c4612318aa9aa2bc0a10f15f12ea79087e720ddd1eabc",
    "src/icm42670/ICM42670P.cpp": "dcb1313042fb8464478d3ae7d5dbdaa443d57d7eeb8f011adfa17203354a8d06",
    "src/icm42670/ICM42670P.h": "f2b190eccb14153123c8e2c657a55c17c904362f966ce06a69cec280541c5fa0",
    "src/icm42670/InvError.h": "c6967f5a4b9378066f8ca372de10899c8ae58855f21b8e221cf6a5cb2ca4bcd2",
    "src/icm42670/InvExport.h": "2d2c3c6ffc6593c07c0676a4e7f289d930c8fefcaf05d7fef7ddcd363f56caf3",
    "src/icm42670/inv_imu_apex.c": "76d4ae1f1e7b674a43b8f6e7a62300e3fbd58f9b5582fd8894b32e119b5ab15a",
    "src/icm42670/inv_imu_apex.h": "a6c900b2beebcf18d097e21aa882ce246a408e377caadc7c604b0ed9d1f0fb31",
    "src/icm42670/inv_imu_defs.h": "4e89138ef678e63b1aa1ace810b808a794af4da65346a616d0161bbe42e24941",
    "src/icm42670/inv_imu_driver.c": "da5714d5323dbb3c49836b690100d6f48173fb1b68b54c19d1b59ef905ca2255",
    "src/icm42670/inv_imu_driver.h": "a59bf5d413943fa0a94de55b1402ecc7e8bf5dec6ad31f220ba3c4e3e860d88f",
    "src/icm42670/inv_imu_extfunc.h": "02102084029058960e7f1b0fc3f472cf1ae0d23ea3334116013a5b3223177522",
    "src/icm42670/inv_imu.h": "44eaf2c54e8009eceff858438aa6e6d702b12986860307f3632937302a3c75ba",
    "src/icm42670/inv_imu_regmap_rev_a.h": "166adb202ff1abc57209f51e2506a54203809da982abdf3399999d6534a90509",
    "src/icm42670/inv_imu_selftest.c": "2112e3edcaf437679d7d0d65c6e8026dd7a89d70a02c757303c47d15aab2aaf9",
    "src/icm42670/inv_imu_selftest.h": "fa8b121bf0ad9cfac59a98e8092e23153177678f5d7c2b6e975f09d143da86cd",
    "src/icm42670/inv_imu_transport.c": "01edf738fe4d721e134a1150b2d27ccad82ebcc791b456e917dc0cbe732196b0",
    "src/icm42670/inv_imu_transport.h": "770c4bf6022911883205b864eb3ccf5d3ab77d745ee9d740e8b755d68b7ee673",
    "src/icm42670/inv_imu_version.h": "a3ef5ae97e7d7479a03fd11fd258365b3ada0389a1fa3ac12cbcce79bafcfda8",
    "src/icm42670/inv_time.c": "f57cdc6a38a8ede970ade44e3dde0b011fc1e36551c3e4061b6e7ca98464dd8c",
    "src/icm42670/petoi_icm42670p.cpp": "e0ec06562af64ce1dd777f9aee97fc899595319722264174ce72c46793082b61",
    "src/icm42670/petoi_icm42670p.h": "e88ac845f2f44ed2b3144b700926bddf2bed0b14488ed55f6f36730ff16b34af",
}

# petoi_icm42670p.h: move the quaternion from private to public (the firmware reads icm.q)
PATCH_FILE = "petoi_icm42670p.h"
PATCH_OLD = ("  void MadgwickQuaternionUpdate(float ax, float ay, float az, float gyrox, float gyroy, float gyroz, "
             "float deltaT);\n\nprivate:")
PATCH_NEW = ("  void MadgwickQuaternionUpdate(float ax, float ay, float az, float gyrox, float gyroy, float gyroz, "
             "float deltaT);\n\n  float q[4] = { 1.0f, 0.0f, 0.0f, 0.0f };  // quaternion from Madgwick filter (w,x,y,z)\n\n"
             "private:")
PATCH_DROP = "  float q[4] = { 1.0f, 0.0f, 0.0f, 0.0f };  // vector to hold quaternion\n"
PATCHED_SHA256 = "3df03fd193df9ffde93d6433e407a49c59135d44bb256021d27a284e5dc6ff94"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def download(path):
    with urllib.request.urlopen(URL + path, timeout=60) as resp:
        return resp.read()


def patch(data):
    text = data.decode()
    if PATCH_OLD not in text or PATCH_DROP not in text:
        raise SystemExit(f"cannot patch {PATCH_FILE}: unexpected content")
    return text.replace(PATCH_DROP, "").replace(PATCH_OLD, PATCH_NEW).encode()


def install():
    print(f"Downloading {len(FILES)} files from github.com/{REPO} @ {COMMIT[:7]} ...")
    files = {}
    for path, want in FILES.items():
        data = download(path)
        if sha256(data) != want:
            raise SystemExit(f"SHA-256 mismatch for {path}: the download is not the expected file")
        name = os.path.basename(path)
        if name == PATCH_FILE:
            data = patch(data)
            if sha256(data) != PATCHED_SHA256:
                raise SystemExit(f"SHA-256 mismatch after patching {name}")
        files[name] = data
    for sketch in SKETCHES:
        for name, data in files.items():
            with open(os.path.join(sketch, name), "wb") as f:
                f.write(data)
        print(f"  {len(files)} files -> {os.path.relpath(sketch, ROOT)}/")
    print("Done. The firmware sketches can now be compiled (see README).")


def clean():
    n = 0
    for sketch in SKETCHES:
        for path in FILES:
            p = os.path.join(sketch, os.path.basename(path))
            if os.path.exists(p):
                os.remove(p)
                n += 1
    print(f"Removed {n} files.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", action="store_true", help="remove the downloaded files from the sketches")
    args = p.parse_args()
    try:
        clean() if args.clean else install()
    except OSError as exc:
        sys.exit(f"Download failed ({exc}). Check the internet connection and try again.")


if __name__ == "__main__":
    main()
