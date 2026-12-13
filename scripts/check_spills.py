#!/usr/bin/env python3
"""Law 4 Zero-Spill Gate (cuobjdump --dump-resource-usage + --dump-sass + --dump-elf).

A spill means a value moved through local memory, so the gate keys on `STL`/`LDL` (plus static
`LOCAL` bytes). A non-zero `STACK` that no SASS instruction ever touches is a ptxas reservation —
it is reported in its own section instead of being counted as a spill.

Each hot row is annotated with the register budget ptxas was held to (`EIATTR_MAXREG_COUNT` from
`--dump-elf`), so a reviewer can tell "ptxas left registers unused" from "this kernel is already at
its `__launch_bounds__` ceiling, so only fewer live values can clear it".
"""

from __future__ import annotations

import argparse, concurrent.futures, json, os, re, shutil, subprocess, sys
from pathlib import Path

ARCH_RE = re.compile(r"^\s*(?:arch\s*=\s*|code for\s+)(sm_\w+)\s*$")
RES_FUNC_RE = re.compile(r"^\s*Function\s+([^\s:]+)\s*:\s*$")
RES_LINE_RE = re.compile(r"REG:(\d+).*?STACK:(\d+).*?SHARED:(\d+).*?LOCAL:(\d+)")
SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
SASS_OP_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)")
ELF_SECTION_RE = re.compile(r"^\.nv\.info\.(\S+)$")
ELF_ATTR_RE = re.compile(r"^Attribute:\s+(EIATTR_[A-Z0-9_]+)$")
ELF_VALUE_RE = re.compile(r"^Value:\s+(.*)$")
# `EIATTR_MAXREG_COUNT` is the budget ptxas was held to (255 when the kernel has none) and
# `EIATTR_MAX_THREADS` the launch-block shape it was compiled for.
ELF_REG_BUDGET = "EIATTR_MAXREG_COUNT"
ELF_BLOCK_SHAPE = "EIATTR_MAX_THREADS"

COLD_ALLOWLIST = (
    "calibrate_", "hessian_", "gptq", "quantize_weight", "dequantize_weight",
    "quantize_residual_weight", "add_dequant_residual_weight", "quantize_res_err",
    "eval_weight_mse", "eval_act_mse", "quantize_w4", "pack_weight_scales",
    "unpack_weight_scales", "fold_smooth", "build_rope", "embed::rope_kernel",
    "fill_gaussian_", "DeviceRadixSort", "stream_read_f4",
    "stream_copy_f4", "fill_pattern_u32", "fill_bf16_small", "fill_f16_small",
    "fill_f32_const", "fill_identity_i32", "fill_small", "test_",
)


def find_tool(name: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for cand in (shutil.which(name), f"/usr/local/cuda/bin/{name}", f"/usr/bin/{name}"):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"Required tool '{name}' not found in PATH or /usr/local/cuda/bin")


# MSVC/Ninja (Windows) names CUDA objects `*.cu.obj`; POSIX toolchains use `*.cu.o`.
CU_OBJECT_GLOBS = ("*.cu.o", "*.cu.obj")


def _discover_cuda_objects(root: Path) -> list[Path]:
    found: dict[Path, None] = {}
    for pattern in CU_OBJECT_GLOBS:
        for c in root.rglob(pattern):
            found[c] = None
    return sorted(found)


def discover_targets(paths: list[str], include_tests: bool) -> list[Path]:
    out: dict[Path, None] = {}
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {raw}")
        for c in ([p] if p.is_file() else _discover_cuda_objects(p)):
            if not p.is_file() and not include_tests and ("/test_" in c.as_posix() or "CMakeFiles/test_" in c.as_posix()):
                continue
            out[c.resolve()] = None
    return list(out)


def parse_resource_usage(text: str) -> dict[tuple[str, str], tuple[int, int, int, int]]:
    res, arch, fn = {}, "unknown", None
    for line in text.splitlines():
        if m := ARCH_RE.match(line):
            arch, fn = m.group(1), None
        elif m := RES_FUNC_RE.match(line):
            fn = m.group(1)
        elif fn is not None and (m := RES_LINE_RE.search(line)):
            regs, stack, smem, local = (int(m.group(i)) for i in range(1, 5))
            res[(arch, fn)], fn = (regs, smem, stack, local), None
    return res


def parse_sass_spills(text: str) -> dict[tuple[str, str], tuple[int, int]]:
    counts: dict[tuple[str, str], list[int]] = {}
    arch, fn = "unknown", None
    for line in text.splitlines():
        if m := ARCH_RE.match(line):
            arch, fn = m.group(1), None
        elif m := SASS_FUNC_RE.match(line):
            fn = m.group(1)
            counts.setdefault((arch, fn), [0, 0])
        elif fn is not None and (m := SASS_OP_RE.search(line)):
            root = m.group(1).split(".", 1)[0]
            if root in ("STL", "LDL"):
                counts[(arch, fn)][root == "LDL"] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


def _first_stderr_line(p: subprocess.CompletedProcess[str]) -> str:
    """First non-empty stderr line, so the gate can report cuobjdump's own reason."""
    return next((line.strip() for line in (p.stderr or "").splitlines() if line.strip()), "")


def rel_name(path: Path, base_dir: Path | None) -> str:
    return str(path.relative_to(base_dir)) if base_dir and path.is_relative_to(base_dir) else path.name


def parse_elf_caps(text: str) -> dict[tuple[str | None, str], tuple[int | None, int | None]]:
    """Per-kernel `(register budget, launch-block threads)` from `cuobjdump --dump-elf`.

    The dump lists one `.nv.info.<mangled>` section per kernel followed by numbered attributes; a
    fatbin object repeats that block once per embedded cubin, each introduced by its own
    `arch = sm_XX` line, so the returned keys are `(arch, mangled)` — a kernel can be held to a
    different budget on sm_89 than on sm_120.

    `EIATTR_MAXREG_COUNT` is what `__launch_bounds__` (or `-maxrregcount`) held ptxas to, and 255
    means "no explicit budget". Together with the allocated `REG:` count it separates a spill caused
    by pressure (`regs == budget`) from one ptxas could have avoided.
    """
    caps: dict[tuple[str | None, str], dict[str, int]] = {}
    arch: str | None = None
    sym: str | None = None
    attr: str | None = None
    for line in text.splitlines():
        s = line.strip()
        if m := ARCH_RE.match(s):
            arch, sym, attr = m.group(1), None, None
        elif m := ELF_SECTION_RE.match(s):
            sym, attr = m.group(1), None
        elif m := ELF_ATTR_RE.match(s):
            attr = m.group(1)
        elif attr is not None and sym is not None and (m := ELF_VALUE_RE.match(s)):
            if attr in (ELF_REG_BUDGET, ELF_BLOCK_SHAPE):
                value = m.group(1).split()
                if value:
                    key = "regs" if attr == ELF_REG_BUDGET else "threads"
                    caps.setdefault((arch, sym), {})[key] = int(value[0], 16)
            attr = None
    return {k: (v.get("regs"), v.get("threads")) for k, v in caps.items()}


def lookup_caps(caps: dict[tuple[str | None, str], tuple[int | None, int | None]],
                arch: str, mangled: str) -> tuple[int | None, int | None]:
    """Caps for one row, falling back to the arch-less key of a dump that never named its cubin."""
    return caps.get((arch, mangled)) or caps.get((None, mangled)) or (None, None)


def elf_caps_of(cuobjdump: str, path: Path) -> dict[tuple[str | None, str], tuple[int | None, int | None]]:
    """Best-effort `--dump-elf` caps; an unreadable dump leaves the annotation off, never fails the gate."""
    p = subprocess.run([cuobjdump, "--dump-elf", str(path)], capture_output=True, text=True)
    return parse_elf_caps(p.stdout) if p.returncode == 0 and p.stdout else {}


def at_register_ceiling(r: dict) -> bool:
    """True when a spilling kernel already spends its ptxas register budget (one slot of slack).

    ptxas keeps one register of slack in practice (`55` used of a `56` budget on
    `nvfp4::quantize_norm_fast_120a_kernel`), so a row within one register of its budget is a
    ceiling case, not a compiler that forgot to allocate.
    """
    budget = r.get("max_regs")
    return budget is not None and r["regs"] >= budget - 1


def inspect_file(cuobjdump: str, path: Path, base_dir: Path | None) -> tuple[list[tuple], str, str]:
    """Return (rows, rel, error). A non-empty error means cuobjdump produced no usable dump."""
    rel = rel_name(path, base_dir)
    res_p = subprocess.run([cuobjdump, "--dump-resource-usage", str(path)], capture_output=True, text=True)
    # Fail on any non-zero exit, even when partial stdout was emitted: real cuobjdump returns 0
    # on every valid .cu.o (host-only units included), so rc!=0 means the dump is untrustworthy.
    if res_p.returncode != 0:
        detail = _first_stderr_line(res_p)
        err = f"--dump-resource-usage failed (rc={res_p.returncode})"
        return [], rel, err + (f": {detail}" if detail else "")
    res_map = parse_resource_usage(res_p.stdout)
    sass_p = subprocess.run([cuobjdump, "--dump-sass", str(path)], capture_output=True, text=True)
    sass_map = parse_sass_spills(sass_p.stdout) if sass_p.stdout else {}
    rows = [
        (rel, arch, fn, *res_map.get((arch, fn), (0, 0, 0, 0)), *sass_map.get((arch, fn), (0, 0)))
        for arch, fn in sorted(res_map.keys() | sass_map.keys())
    ]
    # A failed SASS dump would silently collapse STL/LDL to 0; keep the parsed resource-usage
    # rows visible but still record the target as uninspected so --strict-* cannot pass.
    if sass_p.returncode != 0:
        detail = _first_stderr_line(sass_p)
        err = f"--dump-sass failed (rc={sass_p.returncode})"
        return rows, rel, err + (f": {detail}" if detail else "")
    return rows, rel, ""


def demangle_batch(symbols: list[str]) -> dict[str, str]:
    unique = sorted(set(symbols))
    if not unique:
        return {}
    # `c++filt` ships with binutils; Windows toolchains usually only have `llvm-cxxfilt`.
    cppfilt = next((p for name in ("c++filt", "llvm-cxxfilt") if (p := shutil.which(name))), None)
    if cppfilt is None:
        print("check_spills: no c++filt/llvm-cxxfilt on PATH; cold-spill allowlist is matched against mangled identifiers",
              file=sys.stderr)
        return {s: s for s in unique}
    p = subprocess.run([cppfilt], input="\n".join(unique) + "\n", capture_output=True, text=True)
    lines = p.stdout.splitlines() if p.returncode == 0 else []
    return dict(zip(unique, lines)) if len(lines) == len(unique) else {s: s for s in unique}


def shorten_symbol(name: str) -> str:
    clean = re.sub(r"_GLOBAL__N_[A-Za-z0-9_]+::", "", name.replace("(anonymous namespace)::", ""))
    depth = 0
    for i, ch in enumerate(clean):
        depth += (ch == "<") - (ch == ">" and depth > 0)
        if ch == "(" and depth == 0:
            clean = clean[:i]
            break
    return re.sub(r"^void\s+", "", clean.strip())


def is_cold_allowlisted(low: str) -> bool:
    """Match a COLD_ALLOWLIST token against demangled or, without a demangler, mangled identifiers.

    Windows toolchains ship neither `c++filt` nor `llvm-cxxfilt`, so `demangle_batch` returns the
    mangled name and `embed::rope_kernel` becomes `_ZN4tela5embed...11rope_kernelE...`; requiring
    every `::` part to be present keeps that row on the cold allowlist instead of a false hot spill.

    Callers always pass a lowercased haystack, so tokens are lowered too: `DeviceRadixSort` is the
    only mixed-case entry, and case-sensitive matching left the two vendored CUB radix-sort
    instantiations in `seedvr2/kernels/color_fix.cu` reported as hot on `sm_120`.
    """
    for tok in COLD_ALLOWLIST:
        tok = tok.lower()
        if tok in low:
            return True
        if "::" in tok and all(part in low for part in tok.split("::")):
            return True
    return False


def has_spill(r: dict) -> bool:
    """True only when a value actually moves through local memory.

    `STACK` alone is ptxas' *reservation*, not traffic: on sm_120 the compiler splits
    `vae::prepare_qkv_dec_quant_kernel<true>` into an out-of-line block, allocates an 8 B ABI frame
    for it (`IADD3 R1, R1, -0x8` on the stack pointer, then `R2UR UR4, R1`) and never writes to it —
    the whole object holds 0 STL and 0 LDL. Counting such a reservation as a register spill is a
    false positive that no kernel edit can remove; the same kernel is `STACK:0` on sm_86.

    When `--dump-sass` failed, `stl`/`ldl` are unknown rather than zero, so the reservation is
    still treated as a spill: a missing dump must never be read as proof of an unused frame.
    """
    if r.get("sass_unknown"):
        return (r["stack"] | r["local"]) > 0
    return (r["local"] | r["stl"] | r["ldl"]) > 0


def has_frame(r: dict) -> bool:
    """A reserved ABI stack slice with no local-memory traffic and no static LOCAL bytes."""
    return r["stack"] > 0 and not has_spill(r)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Law 4 zero-spill gate (cuobjdump resource usage + SASS STL/LDL).")
    ap.add_argument("paths", nargs="+", help=".cu.o files, binaries, or build directories to scan")
    ap.add_argument("--strict-hot", action="store_true", help="Exit 1 if any hot kernel spills")
    ap.add_argument("--strict-all", action="store_true",
                    help="Exit 1 if any kernel (including cold) spills, or reserves an unused stack frame")
    ap.add_argument("--allow-unparsed", action="store_true", help="With --strict-*, do not fail when cuobjdump cannot inspect a target")
    ap.add_argument("--include-tests", action="store_true", help="Include test_*.cu.o when scanning build directories")
    ap.add_argument("--arch", action="append", default=[], help="Filter to specific arch (e.g. sm_89); repeatable")
    ap.add_argument("--filter", default="", help="Substring filter on demangled kernel name or file")
    ap.add_argument("--all", action="store_true", help="Print all inspected kernels, not just spilling ones")
    ap.add_argument("--json", dest="json_path", default="", help="Write JSON report to path")
    ap.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump")
    ap.add_argument("--jobs", type=int, default=min(16, max(1, os.cpu_count() or 4)), help="Parallel workers")
    args = ap.parse_args(argv)

    cuobjdump, targets = find_tool("cuobjdump", args.cuobjdump), discover_targets(args.paths, args.include_tests)
    if not targets:
        print("check_spills: no CUDA objects or binaries found", file=sys.stderr)
        return 2

    base = Path(args.paths[0]).resolve() if len(args.paths) == 1 and Path(args.paths[0]).is_dir() else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        inspected = list(ex.map(lambda t: inspect_file(cuobjdump, t, base), targets))
    raw = [row for rows, _rel, _err in inspected for row in rows]
    uninspected = [(rel, err) for rows, rel, err in inspected if err]
    uninspected_files = {rel for rel, _err in uninspected}
    empty_targets = [rel for rows, rel, err in inspected if not err and not rows]

    demangled, arches_want, filt = demangle_batch([r[2] for r in raw]), set(args.arch), args.filter.lower()
    records: list[dict] = []
    for rel, arch, mangled, regs, smem, stack, local, stl, ldl in raw:
        if arches_want and arch not in arches_want:
            continue
        short = shorten_symbol(demangled.get(mangled, mangled))
        low = f"{short} {rel}".lower()
        if filt and filt not in low:
            continue
        allow = is_cold_allowlisted(low)
        records.append({
            "file": rel, "arch": arch, "mangled": mangled, "name": short,
            "regs": regs, "smem": smem, "stack": stack, "local": local, "stl": stl, "ldl": ldl,
            "hot": not allow, "allowlisted": allow, "sass_unknown": rel in uninspected_files,
        })

    records.sort(key=lambda r: (-(r["stack"] + r["local"]), -(r["stl"] + r["ldl"]), r["arch"], r["name"]))
    spilling = [r for r in records if has_spill(r)]
    hot_spills = [r for r in spilling if r["hot"]]
    frames = [r for r in records if has_frame(r)]
    arches = sorted({r["arch"] for r in records})

    # Annotate with the ptxas register budget. Only targets that actually spill pay for the extra
    # `--dump-elf` dump (`--all` pays for all of them, and an unreadable one leaves the column blank
    # instead of failing the gate).
    capped: dict[str, dict[tuple[str | None, str], tuple[int | None, int | None]]] = {}
    need = {r["file"] for r in spilling} | ({r["file"] for r in records} if args.all else set())
    if need:
        picked = [(rel, t) for rel, t in ((rel_name(t, base), t) for t in targets) if rel in need]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            picked_caps = list(ex.map(lambda item: elf_caps_of(cuobjdump, item[1]), picked))
        capped = {rel: caps for (rel, _t), caps in zip(picked, picked_caps)}
    for r in records:
        r["max_regs"], r["threads"] = lookup_caps(capped.get(r["file"], {}), r["arch"], r["mangled"])
        r["at_cap"] = r["max_regs"] is not None and at_register_ceiling(r)
    ceiling = [r for r in hot_spills if r["at_cap"]]

    print(f"## Law 4 Zero-Spill Audit (`cuobjdump`) — {len(targets)} target(s), {len(records)} kernel-arch entries ({', '.join(arches) or 'none'})\n")
    shown = records if args.all else spilling
    if shown:
        print("| Status | Arch | Kernel | File | REGS/cap | SMEM (B) | STACK (B) | LOCAL (B) | STL | LDL |")
        print("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in shown:
            if has_spill(r):
                st = "FAIL(hot)" if r["hot"] else "ALLOWLIST(cold)"
            else:
                st = "PASS(frame)" if r["stack"] else "PASS"
            cap = r["regs"] if r["max_regs"] is None else f"{r['regs']}/{r['max_regs']}"
            print(f"| {st} | `{r['arch']}` | `{r['name']}` | `{r['file']}` | {cap} | {r['smem']} | **{r['stack']}** | **{r['local']}** | **{r['stl']}** | **{r['ldl']}** |")
        print("")
    else:
        if uninspected:
            print(f"No spills in the inspected kernels, but **{len(uninspected)}** target(s) could not be fully inspected.\n")
        elif frames:
            print(f"No kernel moves a value through local memory; **{len(frames)}** reserves an unused stack frame (listed below).\n")
        else:
            print("All inspected kernels compiled with `STACK:0 LOCAL:0 0 STL/LDL`.\n")
    if frames and not args.all:
        print(f"### Reserved stack frames — `0` STL and `0` LDL, so no value was ever spilled ({len(frames)})\n")
        print("| Arch | Kernel | File | REGS | STACK (B) |")
        print("|---|---|---|---:|---:|")
        for r in frames:
            print(f"| `{r['arch']}` | `{r['name']}` | `{r['file']}` | {r['regs']} | **{r['stack']}** |")
        print("")
    if ceiling:
        print(f"### Hot spills already at their register budget — no free registers left to spill less ({len(ceiling)})\n")
        print("| Arch | Kernel | File | REGS/cap | Threads/block |")
        print("|---|---|---|---:|---:|")
        for r in ceiling:
            print(f"| `{r['arch']}` | `{r['name']}` | `{r['file']}` | {r['regs']}/{r['max_regs']} | {r['threads'] if r['threads'] is not None else '?'} |")
        print("")
    print(f"Summary: **{len(hot_spills)}** hot spill(s), **{len(spilling) - len(hot_spills)}** allowlisted cold spill(s), "
          f"**{len(frames)}** reserved stack frame(s) without local traffic, **{len(records)}** total kernel-arch entries checked.")
    if ceiling:
        print(f"**{len(ceiling)}** hot spill(s) sit on their `EIATTR_MAXREG_COUNT` budget, so only fewer live values "
              "or a wider `__launch_bounds__` (fewer blocks per SM) can clear them.")
    if uninspected:
        print(f"\n**{len(uninspected)} target(s) could not be inspected** — this gate cannot vouch for them:")
        for rel, err in uninspected:
            print(f"- `{rel}`: {err}")
    if empty_targets:
        print(f"\n{len(empty_targets)} target(s) parsed with zero kernel entries (host-only, empty, or stripped object): " + ", ".join(f"`{e}`" for e in empty_targets))

    if args.json_path:
        out_p = Path(args.json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({
            "targets": len(targets), "arches": arches, "total_entries": len(records),
            "hot_spill_count": len(hot_spills), "cold_spill_count": len(spilling) - len(hot_spills),
            "frame_count": len(frames), "register_ceiling_count": len(ceiling),
            "uninspected": [{"file": rel, "error": err} for rel, err in uninspected],
            "empty_targets": empty_targets,
            "spills": spilling, "frames": frames, "all": records if args.all else None,
        }, indent=2) + "\n", encoding="utf-8")

    strict = args.strict_all or args.strict_hot
    if uninspected and strict and not args.allow_unparsed:
        return 1
    # `--strict-all` keeps its old reach: it also rejects a frame that was reserved but never used.
    return 1 if (args.strict_all and (spilling or frames)) or (args.strict_hot and hot_spills) else 0


if __name__ == "__main__":
    sys.exit(main())
