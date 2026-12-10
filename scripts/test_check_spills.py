#!/usr/bin/env python3
"""Regression tests for scripts/check_spills.py; no CUDA toolkit or GPU required."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check_spills.py"

RES_CLEAN = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:0 SHARED:1024 LOCAL:0")
RES_SPILL = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:24 SHARED:1024 LOCAL:0")
SASS_CLEAN = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       MOV R1, c[0x0][0x28] ;")


@dataclass(frozen=True)
class Case:
    cid: str
    dumper: str
    flags: tuple[str, ...]
    rc: int
    expect: tuple[str, ...]


CASES = (
    Case("clean-strict-all", "clean", ("--strict-all",), 0, ("All inspected kernels compiled",)),
    Case("spill-strict-hot", "spill", ("--strict-hot",), 1, ("FAIL(hot)", "**24**")),
    Case("unparsed-strict-all", "fail", ("--strict-all",), 1, ("could not be inspected", "rc=1")),
    Case("unparsed-opt-out", "fail", ("--strict-all", "--allow-unparsed"), 0, ("could not be inspected",)),
    Case("unparsed-informational", "fail", (), 0, ("could not be inspected",)),
)


def write_stub(work: Path, name: str, res: tuple[str, ...], sass: tuple[str, ...], fail: bool) -> str:
    """Build a fake `cuobjdump` that ignores its input and prints fixed dumps."""
    if os.name == "nt":
        path = work / f"{name}.cmd"
        if fail:
            path.write_text("@echo off\r\nexit /b 1\r\n", encoding="ascii", newline="")
            return str(path)
        body = ["@echo off", 'if "%1"=="--dump-resource-usage" (']
        body += [f"  echo {line}" for line in res] + ["  exit /b 0", ")"]
        body += ['if "%1"=="--dump-sass" (']
        body += [f"  echo {line}" for line in sass] + ["  exit /b 0", ")"]
        body += ["exit /b 1"]
        path.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(path)
    if fail:
        script = "#!/bin/sh\nexit 1\n"
    else:
        script = (
            "#!/bin/sh\n"
            'case "$1" in\n'
            f"--dump-resource-usage) printf '%s\\n' {' '.join(repr(x) for x in res)} ;;\n"
            f"--dump-sass) printf '%s\\n' {' '.join(repr(x) for x in sass)} ;;\n"
            "esac\n"
        )
    path = work / f"{name}.sh"
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def run_gate(dumper: str, flags: tuple[str, ...], work: Path) -> tuple[int, str]:
    target = work / "fake.cu.o"
    target.write_bytes(b"\x7fELF")
    cmd = [sys.executable, str(GATE), str(target), "--cuobjdump", dumper, *flags]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=work)
    return p.returncode, p.stdout + p.stderr


def main() -> int:  # noqa: D103 - repo scripts use plain mains
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stubs = {
            "clean": write_stub(work, "clean", RES_CLEAN, SASS_CLEAN, fail=False),
            "spill": write_stub(work, "spill", RES_SPILL, SASS_CLEAN, fail=False),
            "fail": write_stub(work, "fail", RES_CLEAN, SASS_CLEAN, fail=True),
        }
        for case in CASES:
            rc, out = run_gate(stubs[case.dumper], case.flags, work)
            missing = [e for e in case.expect if e not in out]
            ok = rc == case.rc and not missing
            print(f"{'PASS' if ok else 'FAIL'} {case.cid}: rc={rc} expected={case.rc}")
            if not ok:
                failures += 1
                print(f"  missing={missing}")
                print("\n".join("  | " + line for line in out.strip().splitlines()))
        json_case = work / "report.json"
        rc, _ = run_gate(stubs["clean"], ("--strict-all", "--json", str(json_case)), work)
        report = json.loads(json_case.read_text(encoding="utf-8")) if json_case.is_file() else {}
        ok = rc == 0 and report.get("uninspected") == [] and report.get("empty_targets") == []
        print(f"{'PASS' if ok else 'FAIL'} json-report-clean: "
              f"rc={rc} uninspected={report.get('uninspected')}")
        failures += 0 if ok else 1
    print(f"\n{len(CASES) + 1 - failures}/{len(CASES) + 1} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
