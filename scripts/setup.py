"""One-command setup: python scripts/setup.py [--train]

Creates .venv, installs Python and web packages, and fetches the face detector.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YUNET = ROOT / "models" / "yunet.onnx"
YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def fetch_yunet():
    if not YUNET.exists():
        data = urllib.request.urlopen(YUNET_URL, timeout=60).read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != YUNET_SHA256:
            sys.exit(f"YuNet checksum mismatch: got {digest}")
        YUNET.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="also install training and test packages")
    args = parser.parse_args()

    env_dir = ROOT / ".venv"
    python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.create(env_dir, with_pip=True)
    if args.train and sys.platform != "darwin":
        # From this index alone: next to PyPI, pip prefers PyPI's newer CPU-only build.
        torch_index = "https://download.pytorch.org/whl/cu126"
        subprocess.run(
            [python, "-m", "pip", "install", "torch", "torchvision", "--index-url", torch_index], check=True
        )
    requirements = "requirements-train.txt" if args.train else "requirements.txt"
    subprocess.run([python, "-m", "pip", "install", "-r", ROOT / requirements], check=True)

    fetch_yunet()

    npm = shutil.which("npm")
    if npm:
        subprocess.run([npm, "install"], cwd=ROOT / "web", check=True)
    else:
        print("npm not found: install Node.js, then run `npm install` in web/")
    print(f"Ready. Start the API with: {python} -m app.main")


if __name__ == "__main__":
    main()
