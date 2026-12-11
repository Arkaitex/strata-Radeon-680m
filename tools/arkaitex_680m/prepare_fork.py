#!/usr/bin/env python3
"""Apply a pinned, opt-in Radeon 680M bring-up patch to a Strata checkout.

This is a source preparation step, NOT a working HIP runtime or speedup claim.
It refuses unknown file revisions, partial edits and non-clean targets.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

# Fetched from Niko1221/Strata upstream commit
# 7db50583baa0cb355bcb156cd51651260c771546 (2026-12-11).
UPSTREAM_BLOBS = {
    'engine/cmake/hip_backend.cmake': '3c289771fa951a7bc9a3b90c4721ad5b18362509',
    'engine/include/strata/hip_uma_guard.hpp': '81df46ce18004f503045d7b1444289bac5c1ca32',
}
OPT_IN = '''option(STRATA_EXPERIMENTAL_GFX1035 "Build unvalidated Radeon 680M (gfx1035) HIP kernels" OFF)
'''
TARGET_GUARD = '''  elseif(_base STREQUAL "gfx1035")
    if(NOT STRATA_EXPERIMENTAL_GFX1035)
      message(FATAL_ERROR "gfx1035 Radeon 680M is experimental: set -DSTRATA_EXPERIMENTAL_GFX1035=ON explicitly; the ROCm HIP compiler and driver must actually support this target")
    endif()
    message(WARNING "Experimental Radeon 680M gfx1035 target: compile acceptance does not establish correct execution, parity, or improved performance")
'''
PREFILL_GUARD = '''    if (arch_is_exact(gcn_arch, "gfx1035") && integrated) {
        // 680M has 12 CUs sharing host RAM. This limits long GPU submissions;
        // it does not change logits or the model's weights. Device validation
        // is required before claiming either performance or stability.
        g.max_prefill_chunk = windows_wddm ? 256 : 512;
        g.visit_flush_stride = 8;
    } else if (gen == AmdGen::Rdna2) {
'''


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def build_changes(original: dict[str, bytes]) -> dict[str, bytes]:
    for name, blob in UPSTREAM_BLOBS.items():
        if name not in original or git_blob(original[name]) != blob:
            raise ValueError(f'Refusing changed upstream file: {name}. Rebase and review the patch.')
    cmake_path = 'engine/cmake/hip_backend.cmake'
    cmake = original[cmake_path].decode('utf-8')
    anchor = 'set(_strata_hip_validated gfx1100 gfx1103 gfx1151 gfx1201)'
    if cmake.count(anchor) != 1:
        raise ValueError("Expected HIP CMake anchor is absent or ambiguous")
    cmake = cmake.replace(anchor, OPT_IN + anchor)
    anchor = '  elseif(_base IN_LIST _strata_hip_unvalidated)\n'
    if cmake.count(anchor) != 1:
        raise ValueError("Expected HIP CMake anchor is absent or ambiguous")
    cmake = cmake.replace(anchor, TARGET_GUARD + anchor)
    hip_path = 'engine/include/strata/hip_uma_guard.hpp'
    hip = original[hip_path].decode('utf-8')
    anchor = '    if (gen == AmdGen::Rdna2) {\n'
    if hip.count(anchor) != 1:
        raise ValueError("Expected GPU dispatch guard anchor is absent or ambiguous")
    hip = hip.replace(anchor, PREFILL_GUARD)
    return {cmake_path: cmake.encode(), hip_path: hip.encode()}


def prepare(root: Path, dry_run: bool = False) -> list[str]:
    root = root.resolve()
    if not (root / '.git').exists() or not (root / 'LICENSE').is_file():
        raise ValueError('Expected a cloned Strata Git repository; licence and .git must exist')
    if 'MIT License' not in (root / 'LICENSE').read_text(errors='replace'):
        raise ValueError('Expected upstream MIT licence; do not discard the licence')
    originals = {name: (root / name).read_bytes() for name in UPSTREAM_BLOBS}
    output = build_changes(originals)
    for name in UPSTREAM_BLOBS:
        if (root / name).is_symlink():
            raise ValueError('Refusing symlinked source')
        # Source edits must be made on a clean checkout; do not overwrite operator work.
        result = subprocess.run(['git', '-C', str(root), 'status', '--porcelain', '--', name],
                                capture_output=True, text=True, check=True)
        if result.stdout.strip():
            raise ValueError(f'Uncommitted changes detected in {name}')
    if not dry_run:
        for name, data in output.items():
            (root / name).write_bytes(data)
    return list(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strata', required=True, type=Path, help='Clean fork clone')
    parser.add_argument('--check', action='store_true', help='Validate source without changing files')
    args = parser.parse_args()
    try:
        names = prepare(args.strata, args.check)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print('Refused: ' + str(exc), file=sys.stderr)
        return 2
    print(('Validated' if args.check else 'Patched') + ': ' + ', '.join(names))
    print('Unvalidated gfx1035 HIP experiment: verify real hardware, parity and decode throughput before adoption.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
