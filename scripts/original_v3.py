"""Reproduce the two unmodified upstream CLI runs, pinned by SHA-256."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from board import ROOT
from scripts.download_assets import fetch
from scripts.download_v3 import COMP, SOLDER


def run():
    with tempfile.TemporaryDirectory() as tmp:
        for name, src, digest, args in [
            (
                "original",
                COMP + "hr/infer/predict.py",
                "47a47dae6a8d125f66feff34af8a3623c66c10b1282a88c6849b1584e908cc50",
                ["--mode", "any", "--any", "models/any_best.pt"],
            ),
            (
                "solder",
                SOLDER + "infer/predict.py",
                "3eddb96b1dbc786f5b5b8b04a6ca3923fcd3b95ac6840882ca7fba2b771656d6",
                ["--batch", "1", "--weights", "models/best.pt"],
            ),
        ]:
            entry = Path(tmp) / (name + ".py")
            fetch(src, entry, digest)
            subprocess.run(
                [
                    sys.executable,
                    str(entry),
                    *args,
                    "--source",
                    "datasets/v3",
                    "--device",
                    "cpu",
                    "--out",
                    str(ROOT / name),
                ],
                check=True,
                env=os.environ
                | {"NO_ALBUMENTATIONS_UPDATE": "1", "YOLO_AUTOINSTALL": "false"},
            )


if __name__ == "__main__":
    run()
