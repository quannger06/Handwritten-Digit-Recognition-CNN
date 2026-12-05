"""Report the actual interpreter, hardware, installed packages and free storage."""

import ctypes
import importlib.metadata as metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def hardware():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        buffer = ctypes.create_string_buffer(64)
        ctypes.c_ulong.from_buffer(buffer).value = 64
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(buffer):
            raise ctypes.WinError()
        ram = int.from_bytes(buffer.raw[8:16], "little")
    else:
        cpu = platform.processor() or platform.machine()
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return cpu, round(ram / 1024**3, 2)


def environment():
    import torch

    cpu, ram = hardware()
    packages = {}
    for name in (
        "pip",
        "torch",
        "torchvision",
        "numpy",
        "pillow",
        "matplotlib",
        "seaborn",
        "pandas",
        "scikit-learn",
        "fastapi",
        "uvicorn",
        "jinja2",
        "python-multipart",
        "pytest",
        "httpx",
        "ruff",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    gpu = (
        subprocess.getoutput("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")
        if shutil.which("nvidia-smi")
        else None
    )
    return {
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "cpu": cpu,
        "ram_GiB": ram,
        "free_disk_GiB": round(shutil.disk_usage(Path(__file__).resolve().parent).free / 1024**3, 2),
        "gpu": gpu,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "git": subprocess.getoutput("git --version") if shutil.which("git") else None,
        "packages": packages,
    }


if __name__ == "__main__":
    print(json.dumps(environment(), indent=2))
