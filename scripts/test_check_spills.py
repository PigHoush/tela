#!/usr/bin/env python3
"""Regression tests for scripts/check_spills.py; no CUDA toolkit or GPU required."""

from __future__ import annotations

import json
import os
import shlex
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
    Case("unparsed-strict-hot", "fail", ("--strict-hot",), 1, ("could not be inspected", "rc=1")),
    Case("unparsed-opt-out", "fail", ("--strict-all", "--allow-unparsed"), 0, ("could not be inspected",)),
    Case("unparsed-informational", "fail", (), 0, ("could not be inspected",)),
    Case("resdump-rc1-strict-all", "resfail", ("--strict-all",), 1,
         ("could not be inspected", "--dump-resource-usage failed (rc=1)")),
    Case("sassdump-rc1-strict-all", "sassfail", ("--strict-all",), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "**24**")),
    Case("empty-strict-all", "empty", ("--strict-all",), 0, ("All inspected kernels compiled",)),
)


def write_stub(work: Path, name: str, res: tuple[str, ...], sass: tuple[str, ...],
               res_rc: int = 0, sass_rc: int = 0) -> str:
    """Build a fake `cuobjdump` that ignores its input and prints fixed dumps with the given exits."""
    if os.name == "nt":
        path = work / f"{name}.cmd"
        body = ["@echo off", 'if "%1"=="--dump-resource-usage" (']
        body += [f"  echo {line}" for line in res] + [f"  exit /b {res_rc}", ")"]
        body += ['if "%1"=="--dump-sass" (']
        body += [f"  echo {line}" for line in sass] + [f"  exit /b {sass_rc}", ")"]
        body += ["exit /b 1"]
        path.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(path)
    path = work / f"{name}.sh"
    script = ['#!/bin/sh', 'case "$1" in']
    script.append("--dump-resource-usage)")
    if res:
        script.append("  printf '%s\\n' " + " ".join(shlex.quote(x) for x in res))
    script += [f"  exit {res_rc}", "  ;;", "--dump-sass)"]
    if sass:
        script.append("  printf '%s\\n' " + " ".join(shlex.quote(x) for x in sass))
    script += [f"  exit {sass_rc}", "  ;;", "esac", "exit 1"]
    path.write_text("\n".join(script) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def run_gate(dumper: str, flags: tuple[str, ...], work: Path) -> tuple[int, str]:
    target = work / "fake.cu.o"
    target.write_bytes(b"\x7fELF")
    cmd = [sys.executable, str(GATE), str(target), "--cuobjdump", dumper, *flags]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=work)
    return p.returncode, p.stdout + p.stderr


def main() -> int:
    failures = 0
    checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stubs = {
            "clean": write_stub(work, "clean", RES_CLEAN, SASS_CLEAN),
            "spill": write_stub(work, "spill", RES_SPILL, SASS_CLEAN),
            # both dumps fail: nothing inspectable at all
            "fail": write_stub(work, "fail", (), (), res_rc=1, sass_rc=1),
            # --dump-resource-usage exits 1 but still prints a row to stdout
            "resfail": write_stub(work, "resfail", RES_SPILL, SASS_CLEAN, res_rc=1),
            # resource-usage fine, --dump-sass exits 1 -> STL/LDL would collapse to 0 silently
            "sassfail": write_stub(work, "sassfail", RES_SPILL, SASS_CLEAN, sass_rc=1),
            # rc=0 with no parsed entries: a host-only / stripped object
            "empty": write_stub(work, "empty", (), (), 0, 0),
        }
        for case in CASES:
            checks += 1
            rc, out = run_gate(stubs[case.dumper], case.flags, work)
            missing = [e for e in case.expect if e not in out]
            ok = rc == case.rc and not missing
            print(f"{'PASS' if ok else 'FAIL'} {case.cid}: rc={rc} expected={case.rc}")
            if not ok:
                failures += 1
                print(f"  missing={missing}")
                print("\n".join("  | " + line for line in out.strip().splitlines()))

        def run_json(cid: str, dumper: str, path: Path, predicate) -> None:
            nonlocal failures, checks
            checks += 1
            rc, _ = run_gate(stubs[dumper], ("--strict-all", "--json", str(path)), work)
            report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            ok, why = predicate(rc, report)
            print(f"{'PASS' if ok else 'FAIL'} {cid}: rc={rc} uninspected={len(report.get('uninspected') or [])} "
                  f"empty={len(report.get('empty_targets') or [])}")
            if not ok:
                failures += 1
                print(f"  {why}\n  report={json.dumps(report, indent=None)[:400]}")

        run_json("json-report-clean", "clean", work / "report.json",
                 lambda rc, r: (rc == 0 and r.get("uninspected") == [] and r.get("empty_targets") == [],
                                "expected rc=0 with empty uninspected/empty_targets"))
        run_json("json-report-empty", "empty", work / "report_empty.json",
                 lambda rc, r: (rc == 0 and r.get("uninspected") == [] and len(r.get("empty_targets") or []) == 1,
                                "expected rc=0, uninspected empty, empty_targets of length 1"))
        run_json("json-report-sassfail", "sassfail", work / "report_bad.json",
                 lambda rc, r: (rc == 1 and len(r.get("uninspected") or []) == 1
                                and "dump-sass" in ((r.get("uninspected") or [{}])[0].get("error") or ""),
                                "expected rc=1 and one uninspected entry mentioning dump-sass"))

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
