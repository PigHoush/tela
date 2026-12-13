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
sys.path.insert(0, str(GATE.parent))
import check_spills as gate

RES_CLEAN = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:0 SHARED:1024 LOCAL:0")
RES_SPILL = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:24 SHARED:1024 LOCAL:0")
# A reserved ABI frame with zero local traffic: ptxas allocates `IADD3 R1, R1, -0x8` for an out-of-line
# block and never stores anything, so this must not be reported as a register spill.
RES_FRAME = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:8 SHARED:1024 LOCAL:0")
SASS_CLEAN = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       MOV R1, c[0x0][0x28] ;")
SASS_FRAME = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       LDC R1, c[0x0][0x37c] ;",
              "        /*0060*/       IADD3 R1, PT, PT, R1, -0x8, RZ ;",
              "        /*02a0*/       R2UR UR4, R1 ;",
              "        /*0070*/       CALL.REL.NOINC 0xc0 ;")
SASS_SPILL = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       MOV R1, c[0x0][0x28] ;",
              "        /*fff0*/       STL [R1+0x8], R44 ;",
              "        /*ffe0*/       LDL R16, [R1+0x8] ;")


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
    # A reserved frame is not a spill: --strict-hot must stay green, but the row keeps being reported.
    Case("frame-strict-hot", "frame", ("--strict-hot",), 0,
         ("No kernel moves a value through local memory", "reserved stack frame(s) without local traffic")),
    # --strict-all keeps its previous reach and still rejects the unused frame.
    Case("frame-strict-all", "frame", ("--strict-all",), 1,
         ("Reserved stack frames", "reserved stack frame(s) without local traffic")),
    Case("unparsed-strict-all", "fail", ("--strict-all",), 1, ("could not be inspected", "rc=1")),
    Case("unparsed-strict-hot", "fail", ("--strict-hot",), 1, ("could not be inspected", "rc=1")),
    Case("unparsed-opt-out", "fail", ("--strict-all", "--allow-unparsed"), 0, ("could not be inspected",)),
    Case("unparsed-informational", "fail", (), 0, ("could not be inspected",)),
    Case("resdump-rc1-strict-all", "resfail", ("--strict-all",), 1,
         ("could not be inspected", "--dump-resource-usage failed (rc=1)")),
    Case("sassdump-rc1-strict-all", "sassfail", ("--strict-all",), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "**24**")),
    Case("sassdump-clean-strict-all", "sassfail_clean", ("--strict-all",), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "cuobjdump: error: sass dump failed")),
    Case("sassdump-clean-strict-hot", "sassfail_clean", ("--strict-hot",), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "cuobjdump: error: sass dump failed")),
    Case("empty-strict-all", "empty", ("--strict-all",), 0, ("All inspected kernels compiled",)),
)


def write_stub(work: Path, name: str, res: tuple[str, ...], sass: tuple[str, ...],
               res_rc: int = 0, sass_rc: int = 0, stderr_line: str = "") -> str:
    """Build a fake `cuobjdump` that ignores its input and prints fixed dumps with the given exits.

    `stderr_line` is echoed to stderr on the failing dump so `_first_stderr_line()` is exercised.
    """
    if os.name == "nt":
        path = work / f"{name}.cmd"
        body = ["@echo off", 'if "%1"=="--dump-resource-usage" (']
        body += [f"  echo {line}" for line in res]
        if stderr_line and res_rc != 0:
            body += [f"  echo {stderr_line} 1>&2"]
        body += [f"  exit /b {res_rc}", ")"]
        body += ['if "%1"=="--dump-sass" (']
        body += [f"  echo {line}" for line in sass]
        if stderr_line and sass_rc != 0:
            body += [f"  echo {stderr_line} 1>&2"]
        body += [f"  exit /b {sass_rc}", ")"]
        body += ["exit /b 1"]
        path.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(path)
    path = work / f"{name}.sh"
    script = ['#!/bin/sh', 'case "$1" in']
    script.append("--dump-resource-usage)")
    if res:
        script.append("  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in res))
    if stderr_line and res_rc != 0:
        script.append("  printf -- '%s\\n' " + shlex.quote(stderr_line) + " >&2")
    script += [f"  exit {res_rc}", "  ;;", "--dump-sass)"]
    if sass:
        script.append("  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in sass))
    if stderr_line and sass_rc != 0:
        script.append("  printf -- '%s\\n' " + shlex.quote(stderr_line) + " >&2")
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
            "spill": write_stub(work, "spill", RES_SPILL, SASS_SPILL),
            # reserved ABI frame, zero local traffic: a false positive under the old stack-only rule
            "frame": write_stub(work, "frame", RES_FRAME, SASS_FRAME),
            # both dumps fail: nothing inspectable at all
            "fail": write_stub(work, "fail", (), (), res_rc=1, sass_rc=1),
            # --dump-resource-usage exits 1 but still prints a clean row to stdout
            "resfail": write_stub(work, "resfail", RES_CLEAN, SASS_CLEAN, res_rc=1),
            # resource-usage fine, --dump-sass exits 1 -> STL/LDL would collapse to 0 silently
            "sassfail": write_stub(work, "sassfail", RES_SPILL, SASS_CLEAN, sass_rc=1),
            # same, but the resource row itself is clean: only the uninspected gate can fail it
            "sassfail_clean": write_stub(work, "sassfail_clean", RES_CLEAN, SASS_CLEAN, sass_rc=1,
                                         stderr_line="cuobjdump: error: sass dump failed"),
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
        run_json("json-report-sassfail-clean", "sassfail_clean", work / "report_bad_clean.json",
                 lambda rc, r: (rc == 1 and len(r.get("uninspected") or []) == 1
                                and "dump-sass" in ((r.get("uninspected") or [{}])[0].get("error") or "")
                                and all((x.get("stack") or 0) == 0 for x in (r.get("spills") or [])),
                                "expected rc=1, one uninspected entry mentioning dump-sass, no spill rows"))

        # Directory discovery must accept both POSIX (*.cu.o) and MSVC/Ninja (*.cu.obj) naming.
        checks += 1
        scan = work / "scan"
        scan.mkdir()
        (scan / "posix.cu.o").write_bytes(b"\x7fELF")
        (scan / "msvc.cu.obj").write_bytes(b"\x7fELF")
        (scan / "test_ignored.cu.obj").write_bytes(b"\x7fELF")
        p = subprocess.run([sys.executable, str(GATE), str(scan), "--cuobjdump", stubs["clean"]],
                           capture_output=True, text=True, cwd=work)
        out = p.stdout + p.stderr
        ok = p.returncode == 0 and "2 target(s)" in out and "test_ignored" not in out
        print(f"{'PASS' if ok else 'FAIL'} dir-discovery-both-suffixes: rc={p.returncode}")
        if not ok:
            failures += 1
            print("\n".join("  | " + line for line in out.strip().splitlines()))

        # Windows toolchains ship no demangler, so the cold allowlist must also match mangled
        # identifiers: `ns::sym` hits only when every part is present. Tokens are also matched
        # case-insensitively, or the mixed-case `DeviceRadixSort` entry could never hit a lowercased row.
        checks += 1
        ok = (gate.is_cold_allowlisted("_ZN4tela5embed11rope_kernelEPKf")
              and gate.is_cold_allowlisted("tela::embed::rope_kernel")
              and not gate.is_cold_allowlisted("_ZN4tela5embed4copyEPf")
              and not gate.is_cold_allowlisted("_ZN4tela6linear4int413gemm_swiglu_quant128_kernel")
              and gate.is_cold_allowlisted(
                  "cub::cub_200700_860_890_1200_ns::deviceradixsortdownsweepkernel<policy900,false,"
                  "float,int,unsigned int,detail::identity_decomposer_t> color_fix.cu.obj")
              and gate.is_cold_allowlisted(
                  "cub_200700_860_890_1200_ns::deviceradixsortonesweepkernel<policy900,false,float,int,"
                  "unsigned int,int,int,detail::identity_decomposer_t> color_fix.cu.obj"))
        print(f"{'PASS' if ok else 'FAIL'} allowlist-mangled-fallback")
        if not ok:
            failures += 1

        # A reserved frame is not a spill; an unreadable SASS dump must not be read as an unused frame.
        checks += 1
        ok = (not gate.has_spill({"stack": 8, "local": 0, "stl": 0, "ldl": 0})
              and gate.has_frame({"stack": 8, "local": 0, "stl": 0, "ldl": 0})
              and gate.has_spill({"stack": 0, "local": 0, "stl": 1, "ldl": 0})
              and gate.has_spill({"stack": 0, "local": 16, "stl": 0, "ldl": 0})
              and gate.has_spill({"stack": 8, "local": 0, "stl": 0, "ldl": 0, "sass_unknown": True}))
        print(f"{'PASS' if ok else 'FAIL'} spill-vs-frame-semantics")
        if not ok:
            failures += 1

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
