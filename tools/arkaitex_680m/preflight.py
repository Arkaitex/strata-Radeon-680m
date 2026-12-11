#!/usr/bin/env python3
"""Read-only Radeon 680M / gfx1035 readiness audit, without driver changes."""
import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path


def run(command):
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=8,
                           errors="replace", check=False)
        return p.stdout[:131072] if p.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def architectures(raw):
    return sorted(set(re.findall(r"\bName\s*:\s*(gfx\d{3,5})(?=\s|:|$)", raw, re.I | re.M)))


def adapters(raw):
    try:
        x = json.loads(raw)
        x = x if isinstance(x, list) else [x]
        return any(isinstance(d, dict) and re.search(r"\b680M\b", str(d.get("Name", "")), re.I) for d in x)
    except (ValueError, TypeError):
        return False


def linux_ram(path="/proc/meminfo"):
    try:
        txt = Path(path).read_text(encoding="ascii", errors="replace")
        def one(key):
            m = re.search(r"^" + key + r":\s+(\d+)\s+kB\b", txt, re.M)
            return round(int(m.group(1)) / 1048576, 2) if m else None
        return one("MemTotal"), one("MemAvailable")
    except OSError:
        return None, None


def win_ram():
    class MEM(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "free", "tpage", "fpage", "tvirt", "fvirt", "ext")]
    try:
        m = MEM()
        m.length = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return round(m.total / 1024**3, 2), round(m.free / 1024**3, 2)
    except (AttributeError, OSError):
        pass
    return None, None


def ready(system, gpu, archs, compiler, override):
    return system == "Linux" and gpu and "gfx1035" in archs and compiler and not override


def collect():
    system = platform.system()
    archs = []
    vulkan = bool(shutil.which("vulkaninfo") and run(["vulkaninfo", "--summary"]))
    hipcc = bool(shutil.which("hipcc"))
    if system == "Linux":
        total, free = linux_ram()
        archs = architectures(run(["rocminfo"])) if shutil.which("rocminfo") else []
        lspci = run(["lspci"]) if shutil.which("lspci") else ""
        gpu = bool(re.search(r"(Radeon\s*(?:\(TM\))?\s*680M|Rembrandt)", lspci, re.I)) or "gfx1035" in archs
    elif system == "Windows":
        total, free = win_ram()
        ps = '$ErrorActionPreference="Stop"; @(Get-CimInstance Win32_VideoController | Select-Object Name) | ConvertTo-Json -Compress'
        gpu = adapters(run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps]))
    else:
        total, free, gpu = None, None, False
    override = "HSA_OVERRIDE_GFX_VERSION" in os.environ
    can_build = ready(system, gpu, archs, hipcc, override)
    try:
        disk = round(shutil.disk_usage(Path.home()).free / 1024**3, 1)
    except OSError:
        disk = None
    return {
        "schema": 1, "purpose": "read_only_radeon_680m_audit",
        "system": system, "architecture": platform.machine(),
        "logical_cores": os.cpu_count(), "ram_gib": total, "free_ram_gib": free,
        "free_disk_gib": disk, "rembrandt_or_680m_found": bool(gpu),
        "hip_gfx_architectures": archs, "hipcc_found": hipcc,
        "vulkaninfo_responded": bool(vulkan), "override_present": override,
        "native_hip_build_candidate": bool(can_build),
        "next": ("Native gfx1035 HIP build candidate; compile/runtime/model parity remain unverified."
                 if can_build else "Use Vulkan as a baseline; inspect driver/toolchain before HIP."),
        "privacy": "No hostnames, serials, paths, usernames, keys or process output recorded."
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--require-hip", action="store_true")
    p.add_argument("--out", type=Path, help="Private JSON; do not overwrite existing files")
    args = p.parse_args(argv)
    summary = collect()
    raw = json.dumps(summary, sort_keys=True, indent=2) + "\n"
    if args.out:
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(args.out, flags, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                out.write(raw)
        except OSError:
            p.exit(2, "Report path unavailable; existing data was not overwritten.\n")
    else:
        print(raw, end="")
    return 0 if not args.require_hip or summary["native_hip_build_candidate"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
