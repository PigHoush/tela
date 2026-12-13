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
# `--dump-elf` excerpt: one `.nv.info.<mangled>` section per kernel, then numbered attributes.
ELF_AT_CAP = (".nv.info._Z6kernelPf", "    Attribute: EIATTR_MAXREG_COUNT", "    Format: EIFMT_HVAL",
              "    Value: 0x28", ".nv.info._Z6kernelPf", "    Attribute: EIATTR_MAX_THREADS",
              "    Format: EIFMT_SVAL", "    Value: 0x100 0x1 0x1")
# No `__launch_bounds__` budget: ptxas reports the architectural maximum (255) for anything uncapped.
ELF_HEAD_ROOM = (".nv.info._Z6kernelPf", "    Attribute: EIATTR_MAXREG_COUNT", "    Format: EIFMT_HVAL",
                 "    Value: 0xff")


@dataclass(frozen=True)
class Case:
    cid: str
    dumper: str
    flags: tuple[str, ...]
    rc: int
    expect: tuple[str, ...]
    absent: tuple[str, ...] = ()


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
    Case("empty-strict-all", "empty", ("--strict-all",), 0, ("All inspected kernels",)),
    # 40 registers used of a 40-register `__launch_bounds__` budget: the spill can only be cleared
    # by fewer live values, so the row must say so instead of implying ptxas had head-room.
    Case("ceiling-strict-hot", "ceiling", ("--strict-hot",), 1,
         ("FAIL(hot)", "40/40", "256", "at their register budget")),
    # Same spill with no explicit budget (0xff): reported, but not blamed on a register ceiling.
    Case("headroom-strict-hot", "headroom", ("--strict-hot",), 1,
         ("FAIL(hot)", "40/255"), ("register budget",)),
    # An unreadable `--dump-elf` is an annotation gap, not a gate failure.
    Case("elfdump-fail-strict-hot", "elffail", ("--strict-hot",), 1,
         ("FAIL(hot)", "| 40 |"), ("register budget",)),
)


def write_stub(work: Path, name: str, res: tuple[str, ...], sass: tuple[str, ...],
               res_rc: int = 0, sass_rc: int = 0, stderr_line: str = "",
               elf: tuple[str, ...] = (), elf_rc: int = 0) -> str:
    """Build a fake `cuobjdump` that ignores its input and prints fixed dumps with the given exits.

    `stderr_line` is echoed to stderr on the failing dump so `_first_stderr_line()` is exercised;
    `elf` feeds the `--dump-elf` branch that carries the per-kernel register budget.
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
        body += ['if "%1"=="--dump-elf" (']
        body += [f"  echo {line}" for line in elf]
        body += [f"  exit /b {elf_rc}", ")"]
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
    script += [f"  exit {sass_rc}", "  ;;", "--dump-elf)"]
    if elf:
        script.append("  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in elf))
    script += [f"  exit {elf_rc}", "  ;;", "esac", "exit 1"]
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
            # spilling kernel compiled under a 40-register launch-bounds budget
            "ceiling": write_stub(work, "ceiling", RES_SPILL, SASS_SPILL, elf=ELF_AT_CAP),
            # same spill, but ptxas was never held to a budget (0xff = architectural maximum)
            "headroom": write_stub(work, "headroom", RES_SPILL, SASS_SPILL, elf=ELF_HEAD_ROOM),
            # `--dump-elf` unsupported / failing: the gate still judges, it just cannot say "at cap"
            "elffail": write_stub(work, "elffail", RES_SPILL, SASS_SPILL, elf_rc=1),
        }
        for case in CASES:
            checks += 1
            rc, out = run_gate(stubs[case.dumper], case.flags, work)
            missing = [e for e in case.expect if e not in out]
            leaked = [e for e in case.absent if e in out]
            ok = rc == case.rc and not missing and not leaked
            print(f"{'PASS' if ok else 'FAIL'} {case.cid}: rc={rc} expected={case.rc}")
            if not ok:
                failures += 1
                print(f"  missing={missing} leaked={leaked}")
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
        run_json("json-report-register-ceiling", "ceiling", work / "report_ceiling.json",
                 lambda rc, r: (rc == 1 and r.get("register_ceiling_count") == 1
                                and any(x.get("at_cap") and x.get("max_regs") == 40 and x.get("threads") == 256
                                        for x in (r.get("spills") or [])),
                                "expected one row at its 40-register ceiling with 256 threads/block"))
        run_json("json-report-register-headroom", "headroom", work / "report_headroom.json",
                 lambda rc, r: (rc == 1 and r.get("register_ceiling_count") == 0
                                and all(not x.get("at_cap") for x in (r.get("spills") or [])),
                                "expected an uncapped (0xff) budget to clear at_cap"))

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

        # `--dump-elf` caps: the budget and the launch-block shape come from different attributes,
        # a fatbin re-declares the same section once per cubin (so the arch has to key the lookup),
        # and a spilling row within one register of its budget is a ceiling case (ptxas keeps 1 spare).
        checks += 1
        caps = gate.parse_elf_caps("\n".join(ELF_AT_CAP))
        two_archs = gate.parse_elf_caps("\n".join((
            ".nv.info._Za", "Attribute: EIATTR_MAXREG_COUNT", "Format: EIFMT_HVAL", "Value: 0x20",
            "Fatbin elf code:", "arch = sm_120",
            ".nv.info._Za", "Attribute: EIATTR_MAXREG_COUNT", "Format: EIFMT_HVAL", "Value: 0x40")))
        ok = (caps == {(None, "_Z6kernelPf"): (40, 256)}
              and gate.parse_elf_caps("\n".join(ELF_HEAD_ROOM)) == {(None, "_Z6kernelPf"): (255, None)}
              and two_archs == {(None, "_Za"): (32, None), ("sm_120", "_Za"): (64, None)}
              and gate.lookup_caps(two_archs, "sm_120", "_Za") == (64, None)
              and gate.lookup_caps(two_archs, "sm_89", "_Za") == (32, None)
              and gate.lookup_caps({}, "sm_89", "_Za") == (None, None)
              and gate.at_register_ceiling({"regs": 40, "max_regs": 40})
              and gate.at_register_ceiling({"regs": 55, "max_regs": 56})
              and not gate.at_register_ceiling({"regs": 40, "max_regs": 255})
              and not gate.at_register_ceiling({"regs": 40, "max_regs": None}))
        print(f"{'PASS' if ok else 'FAIL'} elf-register-budget-parsing caps={caps}")
        if not ok:
            failures += 1

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
