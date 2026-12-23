import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import psutil


def environment():
    cpu = platform.processor()
    if sys.platform == "linux":
        cpu = next(
            (
                x.split(":")[1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            cpu,
        )
    return {
        "cpu": cpu,
        "threads": os.cpu_count(),
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "os": platform.platform(),
        "python": platform.python_version(),
        "packages": {
            k: version(k)
            for k in [
                "torch",
                "torchvision",
                "ultralytics",
                "opencv-python",
                "numpy",
                "PySide6-Essentials",
                "albumentations",
                "matplotlib",
                "psutil",
                "onnxruntime",
            ]
        },
    }


if __name__ == "__main__":
    print(json.dumps(environment(), indent=2))
