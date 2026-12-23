"""Offline Windows preflight. Requires only the Python 3.10+ standard library."""

import ctypes
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
from hashlib import sha256
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def memory():
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (k, ctypes.c_uint64)
                for k in (
                    "total",
                    "free",
                    "page",
                    "pagefree",
                    "virtual",
                    "virtualfree",
                    "ext",
                )
            ]

        s = Status()
        s.length = ctypes.sizeof(s)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            return [round(n / 2**30, 2) for n in (s.total, s.free)]
    elif Path("/proc/meminfo").exists():
        entries = {
            line.split(":")[0]: int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
        }
        return [round(entries[k] / 2**20, 2) for k in ("MemTotal", "MemAvailable")]
    return None


def main():
    bits = 8 * struct.calcsize("P")
    errors = []
    if bits != 64 or sys.version_info[:2] != (3, 12):
        errors.append(
            "Рекомендуется Python 3.12 x64 для проверенного окружения. Версию 3.10 можно оставить."
        )
    info = {
        "python": platform.python_version(),
        "bits": bits,
        "executable": sys.executable,
        "venv": sys.prefix != sys.base_prefix,
        "os": platform.platform(),
        "cpu": platform.processor(),
        "threads": os.cpu_count(),
        "ram_total_available_GiB": memory(),
        "disk_free_GiB": round(shutil.disk_usage(ROOT).free / 2**30, 2),
    }
    if not info["cpu"] and Path("/proc/cpuinfo").exists():
        info["cpu"] = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.machine(),
        )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    info["installed"] = {
        d.metadata["Name"]: d.version
        for d in metadata.distributions()
        if d.metadata["Name"]
    }
    pins = ["torch==2.16.0", "torchvision==0.29.2"]
    manifest = ROOT / "requirements.txt"
    if manifest.exists():
        pins += manifest.read_text(encoding="utf-8").splitlines()
    else:
        pins += [
            "ultralytics==8.4.254",
            "albumentations==2.0.8",
            "PySide6-Essentials==6.12.1",
            "opencv-python==5.1.0.95",
            "numpy==2.3.5",
            "matplotlib==3.10.8",
            "psutil==7.2.2",
            "onnxruntime==1.32.0",
        ]
    info["required"] = dict(line.split("==") for line in pins)
    for line in pins:
        name, expected = line.split("==")
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = "нет"
        print(name, actual, "ожидается", expected)
        if actual.split("+")[0] != expected:
            errors.append(f"{name} требуется {expected}, найдено {actual}")
    for fn, digest in [
        (
            "any_best.pt",
            "1065cdb4a32d65799b6308dc267ec9c66a1a0d261293738417bff316697725ec",
        ),
        (
            "fine_best.pt",
            "79a0f399c2fb33a89c8036f1ebc52a6fa2f1785c520cae53f6dccd8548661208",
        ),
        ("best.pt", "78ab4614411aff641756a077a862749488f30509aa5a06cfacd64f64f44246c6"),
        (
            "assembly.onnx",
            "dc451f9958d6219349db315a8bc405fb9e83b9dfa4a25ff109a6440b33a7dd90",
        ),
    ]:
        path = ROOT / "models" / fn
        if not path.exists() or sha256(path.read_bytes()).hexdigest() != digest:
            errors.append("Проверьте загрузку " + fn)
    for cmd in [
        ["-m", "pip", "check"],
        [
            "-c",
            "import cv2,numpy,torch,torchvision,onnxruntime,ultralytics,albumentations,matplotlib,psutil; from PySide6 import QtWidgets;print(torch.__version__,onnxruntime.get_available_providers())",
        ],
    ]:
        if cmd[0] == "-c" and errors:
            continue
        try:
            result = subprocess.run(
                [sys.executable, *cmd],
                check=False,
                capture_output=True,
                timeout=90,
                env=os.environ
                | {"NO_ALBUMENTATIONS_UPDATE": "1", "YOLO_AUTOINSTALL": "false"},
            )
            log = (result.stdout + result.stderr).decode(errors="replace")
            info[cmd[0]] = log
            print(log)
            if result.returncode:
                errors.append("Ошибка pip check или импорта DLL, см. журнал")
        except (OSError, subprocess.TimeoutExpired) as e:
            errors.append(str(e))
    info["errors"] = errors
    print("\n".join(errors) or "OK — версии, импорты и веса проверены")
    report = ROOT / "pc_check.json"
    report.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8")
    print(report)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
