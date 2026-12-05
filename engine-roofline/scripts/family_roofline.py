#!/usr/bin/env python3
"""Per-family time budget and % of roofline from the engine's own measurements.

Two inputs, one table:

  steps  FILE...   text files holding `strix-step-family/v1` receipt lines (the optional
                   step family timer of timer-capable builds). Other text around them is
                   ignored, so a whole log or measurement report works. Family times are
                   per round; windows are averaged weighted by their round counts.
  trace  CSV       a rocprofv3 kernel trace (`rocprofv3 --kernel-trace --output-format csv`;
                   columns Kernel_Name, Start_Timestamp, End_Timestamp in ns, optional
                   Agent_Id, Scratch_Size / Private_Segment_Size), folded into families
                   with an ordered regex map.

One input must hold one workload. A workload change can keep the window counter and the
family names, so a split cannot always be detected: pass one file per workload, mark cell
boundaries with --cell-marker, or select windows explicitly with --windows A:B.

Optional `--budget budget.json` (schema engine-family-budget/v1) turns time into % of roof:

  floor_ms  = max(bytes / bandwidth, flop / peak) + serial_ms   per family, per unit
  % roof    = floor_ms / measured_ms * 100      (undefined when measured is 0)
  budget_ms = floor_ms / 0.90                   (triage line; --budget-frac to change)
  gap_ms    = measured_ms - budget_ms           priced rows are ranked by this (signed)

Families without a budget entry are "unpriced" and listed after the priced rows; they
are not time over budget. Summed floors are aggregate work, not wall time.

Python 3.8+ standard library only. Exit code 2 on bad input or output, never a guess.
"""

import argparse
import csv
import json
import math
import re
import sys

LINE_TAG = "strix-step-family/v1"
HEADER_KEYS = {"window", "rounds", "round_ms", "device_ms", "skipped"}
REQUIRED_HEADER = ("window", "rounds", "round_ms")
INT_HEADER = {"window", "rounds", "skipped"}
SUFFIXES = ("_launches", "_stamps", "_ms")
REQUIRED_FAMILY = ("ms", "launches")
STEP_UNIT = "round"

# Nominal DRAM peaks for one board + memory configuration each (spec-sheet arithmetic, not
# measured). The same chip ships with other memory, so an architecture name alone is not a
# preset. Override with device.bw_GBps in the budget or --bw (e.g. a measured streaming rate).
BOARD_PRESETS = {
    "ryzen-ai-max-lpddr5x-8000-256bit": {
        "arch": "gfx1151", "memory": "Strix Halo (gfx1151) board, LPDDR5X-8000, 256-bit bus", "bw_GBps": 256.0,
        "note": "nominal: 8000e6 transfers/s * 32 B"},
    "rtx-pro-6000-blackwell-gddr7-512bit": {
        "arch": "sm_120", "memory": "GDDR7 28 Gbps, 512-bit bus", "bw_GBps": 1792.0,
        "note": "nominal: 28e9 bit/s * 512 bit / 8"},
}
ARCH_NAMES = {p["arch"] for p in BOARD_PRESETS.values()}

BUDGET_KEYS = {"schema", "unit", "device", "families", "scope", "note"}
DEVICE_KEYS = {"name", "memory", "bw_GBps", "peaks_TFLOPs", "note"}
FAMILY_KEYS = {"bytes", "bytes_unit", "flop", "peak", "serial_ms", "source"}
UNITS_B = {"B": 1.0, "kB": 1e3, "MB": 1e6, "GB": 1e9, "KiB": 1024.0, "MiB": 1024.0 ** 2, "GiB": 1024.0 ** 3}
IDLE_ROW = "(idle gaps)"


class InputError(Exception):
    pass


def number(value, what, positive=False):
    """A finite JSON/CLI number, >= 0 (or > 0). Booleans and strings are rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError("%s must be a number, got %r" % (what, value))
    v = float(value)
    if not math.isfinite(v) or v < 0 or (positive and v == 0):
        raise InputError("%s must be finite and %s, got %r" % (what, "> 0" if positive else ">= 0", value))
    return v


def _unique_pairs(pairs):
    out = {}
    for key, val in pairs:
        if key in out:
            raise InputError("duplicate JSON key %r" % key)
        out[key] = val
    return out


def _reject_constant(name):
    raise InputError("non-finite JSON number %s" % name)


def load_json(path, what):
    try:
        with open(path, encoding="utf-8") as fh:
            spec = json.load(fh, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except InputError as exc:
        raise InputError("%s %s: %s" % (what, path, exc))
    except ValueError as exc:  # JSONDecodeError, UnicodeDecodeError
        raise InputError("%s %s: invalid JSON: %s" % (what, path, exc))
    if not isinstance(spec, dict):
        raise InputError("%s %s: top level must be a JSON object, got %s" % (what, path, type(spec).__name__))
    return spec


def parse_range(text, flag):
    try:
        a, b = (int(x) for x in text.split(":"))
    except ValueError:
        raise InputError("%s must be START:END (integers)" % flag)
    if b <= a:
        raise InputError("%s end must be after start" % flag)
    return a, b


# ----------------------------------------------------------------------------- step-family receipts

def parse_step_line(line, where="receipt"):
    """One receipt line -> (header dict, {family: {ms, launches[, stamps]}}), None if not a receipt."""
    # Only a real receipt (tag followed by window=); prose that names the tag is skipped.
    start = line.find(LINE_TAG + " window=")
    if start < 0:
        return None

    def bad(msg):
        raise InputError("%s: %s" % (where, msg))

    header, fams = {}, {}
    for tok in line[start + len(LINE_TAG):].split():
        if "=" not in tok:
            continue
        key, _, val = tok.partition("=")
        try:
            num = float(val)
        except ValueError:
            bad("non-numeric value %r" % tok)
        if not math.isfinite(num) or num < 0:
            bad("value must be finite and >= 0: %r" % tok)
        if key in HEADER_KEYS:
            if key in header:
                bad("duplicate key %r" % key)
            if key in INT_HEADER and num != int(num):
                bad("%s must be an integer: %r" % (key, tok))
            header[key] = num
            continue
        for suf in SUFFIXES:
            if key.endswith(suf) and len(key) > len(suf):
                fam = fams.setdefault(key[: -len(suf)], {})
                if suf[1:] in fam:
                    bad("duplicate key %r" % key)
                fam[suf[1:]] = num
                break
    missing = [k for k in REQUIRED_HEADER if k not in header]
    if missing:
        bad("receipt missing header field(s) %s" % ", ".join(missing))
    if header["rounds"] <= 0:
        bad("rounds must be > 0")
    if not fams:
        bad("receipt without families")
    for name, fam in fams.items():
        miss = ["%s_%s" % (name, k) for k in REQUIRED_FAMILY if k not in fam]
        if miss:
            bad("family %s partial, missing %s" % (name, ", ".join(miss)))
    return header, fams


def read_step_windows(paths, cell_marker=None):
    windows = []
    for path in paths:
        cell = None
        with open(path, encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, 1):
                parsed = parse_step_line(line, "%s:%d" % (path, lineno))
                if parsed:
                    windows.append({"path": path, "line": lineno, "header": parsed[0], "fams": parsed[1],
                                    "cell": cell})
                elif cell_marker is not None and cell_marker.search(line):
                    cell = "%s:%d %s" % (path, lineno, line.strip()[:80])
    if not windows:
        raise InputError("no %s lines in %s" % (LINE_TAG, ", ".join(paths)))
    return windows


def split_runs(windows):
    """A new run starts at a file change, a cell marker, when the window counter is not the previous
    one + 1 (a reset is a new process; a jump is an excerpt), or when the family table changes. A
    workload change that keeps counter and family names is NOT detectable here: use --cell-marker or
    --windows, or one input per workload."""
    runs, prev = [], None
    for w in windows:
        num = w["header"]["window"]
        key = (w["path"], w["cell"], tuple(sorted(w["fams"])))
        if prev is None or key != prev[0] or num != prev[1] + 1:
            runs.append([])
        runs[-1].append(w)
        prev = (key, num)
    return runs


def describe(windows):
    first, last = windows[0], windows[-1]
    return {
        "source": "%s:%d-%d" % (first["path"], first["line"], last["line"]),
        "window_range": "%d..%d" % (first["header"]["window"], last["header"]["window"]),
        "cell": first["cell"],
    }


def select_windows(runs, run_idx=None, win_range=None, last=None, skip_first=None):
    """Pick the windows of one workload. Several runs and no explicit choice is an error."""
    if run_idx is not None and not -len(runs) <= run_idx < len(runs):
        raise InputError("--run %d out of range: %d runs (use --list-runs)" % (run_idx, len(runs)))
    if win_range is not None:
        if last is not None or skip_first is not None:
            raise InputError("--windows selects explicitly; do not combine it with --last/--skip-first")
        pool = [runs[run_idx]] if run_idx is not None else runs
        hits = [(i, [w for w in run if win_range[0] <= w["header"]["window"] <= win_range[1]])
                for i, run in enumerate(pool)]
        hits = [(i, ws) for i, ws in hits if ws]
        if not hits:
            raise InputError("--windows %d:%d matches no window" % win_range)
        if len(hits) > 1:
            raise InputError("--windows %d:%d matches windows in %d runs; add --run (see --list-runs)"
                             % (win_range + (len(hits),)))
        picked = hits[0][1]
        want = win_range[1] - win_range[0] + 1
        if len(picked) != want:
            raise InputError("--windows %d:%d: %d of %d windows present in that run"
                             % (win_range + (len(picked), want)))
        chosen = run_idx % len(runs) if run_idx is not None else runs.index(next(r for r in runs if picked[0] in r))
        return picked, chosen, "explicit --windows"
    if run_idx is None:
        if len(runs) > 1:
            raise InputError("%d runs found; choose one with --run or --windows (see --list-runs)" % len(runs))
        run_idx = 0
    last = 3 if last is None else last
    skip_first = 1 if skip_first is None else skip_first
    picked = runs[run_idx][skip_first:]
    if last:
        picked = picked[-last:]
    if not picked:
        raise InputError("no windows left after --skip-first/--last")
    return picked, run_idx % len(runs), "skip first %d, last %s" % (skip_first, last or "all")


def mean_windows(picked):
    """Per-round family time and launches, weighted by each window's round count."""
    total_rounds = sum(w["header"]["rounds"] for w in picked)
    names = []
    for w in picked:
        for name in w["fams"]:
            if name not in names:
                names.append(name)
    rows = {}
    for name in names:
        for w in picked:
            if name not in w["fams"]:
                raise InputError("%s:%d: family %s absent from this window" % (w["path"], w["line"], name))
        rows[name] = {
            "ms": sum(w["fams"][name]["ms"] * w["header"]["rounds"] for w in picked) / total_rounds,
            "launches": sum(w["fams"][name]["launches"] * w["header"]["rounds"] for w in picked) / total_rounds,
        }
    ms_values = [w["header"]["round_ms"] for w in picked]
    round_ms = sum(w["header"]["round_ms"] * w["header"]["rounds"] for w in picked) / total_rounds
    spread = (max(ms_values) - min(ms_values)) / round_ms * 100.0 if round_ms > 0 else 0.0
    meta = {
        "windows": len(picked),
        "rounds": total_rounds,
        "rounds_per_window": sorted(set(w["header"]["rounds"] for w in picked)),
        "round_ms": round_ms,
        "round_ms_equal_window_mean": sum(ms_values) / len(ms_values),
        "round_ms_spread_pct": spread,
        "skipped_stamps": sum(w["header"].get("skipped", 0.0) for w in picked),
    }
    meta.update(describe(picked))
    return rows, round_ms, meta


# ----------------------------------------------------------------------------- rocprofv3 kernel trace

def load_map(path):
    spec = load_json(path, "map")
    rules = spec.get("rules")
    if not isinstance(rules, list) or not rules:
        raise InputError("map %s needs a nonempty 'rules' list of {pattern, family}" % path)
    compiled = []
    for i, rule in enumerate(rules):
        if not isinstance(rule, dict) or not isinstance(rule.get("pattern"), str) \
                or not isinstance(rule.get("family"), str) or not rule["family"]:
            raise InputError("map %s rule %d must be {\"pattern\": str, \"family\": nonempty str}" % (path, i))
        try:
            compiled.append((re.compile(rule["pattern"]), rule["family"]))
        except re.error as exc:
            raise InputError("map %s rule %d invalid regex: %s" % (path, i, exc))
    return compiled


def read_trace(path, rules, per, top_unmatched, window=None, agent=None):
    """Fold kernels into families. Denominator: the explicit window if given (kernels crossing an edge
    are clipped, edge gaps count as idle), else the kernel envelope (first start to latest end)."""
    busy, launches, unmatched, scratch = {}, {}, {}, {}
    intervals, agents_seen = [], set()
    straddlers = 0
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise InputError("%s: empty CSV" % path)
        header = [h.strip() for h in header]
        dups = sorted({h for h in header if header.count(h) > 1})
        if dups:
            raise InputError("%s: duplicate CSV column(s) %s" % (path, ", ".join(dups)))
        need = {"Kernel_Name", "Start_Timestamp", "End_Timestamp"}
        if not need.issubset(header):
            raise InputError("%s: needs columns %s" % (path, ", ".join(sorted(need))))
        col = {h: i for i, h in enumerate(header)}
        if agent is not None and "Agent_Id" not in col:
            raise InputError("%s: --agent given but the CSV has no Agent_Id column" % path)
        scratch_cols = [c for c in ("Scratch_Size", "Private_Segment_Size") if c in col]
        for row in reader:
            if not row:
                continue
            where = "%s:%d" % (path, reader.line_num)
            if len(row) != len(header):
                raise InputError("%s: %d fields, header has %d" % (where, len(row), len(header)))
            name = row[col["Kernel_Name"]]
            if "Agent_Id" in col:
                aid = row[col["Agent_Id"]].strip()
                agents_seen.add(aid)
                if agent is not None and aid != agent:
                    continue
            try:
                t0, t1 = int(row[col["Start_Timestamp"]]), int(row[col["End_Timestamp"]])
            except ValueError:
                raise InputError("%s: bad timestamp for %s" % (where, name[:60]))
            if t1 < t0:
                raise InputError("%s: reversed interval for %s" % (where, name[:60]))
            if window:
                inside = (window[0] <= t0 < window[1]) if t0 == t1 else (t1 > window[0] and t0 < window[1])
                if not inside:
                    continue
                if t0 < window[0] or t1 > window[1]:
                    straddlers += 1
                    t0, t1 = max(t0, window[0]), min(t1, window[1])
            intervals.append((t0, t1))
            fam = None
            for rx, family in rules:
                if rx.search(name):
                    fam = family
                    break
            if fam is None:
                fam = "unclassified"
                unmatched[name] = unmatched.get(name, 0) + (t1 - t0)
            busy[fam] = busy.get(fam, 0) + (t1 - t0)
            launches[fam] = launches.get(fam, 0) + 1
            for c in scratch_cols:
                if row[col[c]].strip() not in ("", "0"):
                    scratch[name] = "%s=%s" % (c, row[col[c]].strip())
    if agent is None and len(agents_seen) > 1:
        raise InputError("%s: kernels from %d agents (%s); pick one device with --agent"
                         % (path, len(agents_seen), ", ".join(sorted(agents_seen))))
    if not intervals:
        raise InputError("%s: no kernels%s%s" % (path, " for --agent %s" % agent if agent is not None else "",
                                               " inside --window" if window else ""))
    intervals.sort()
    union, cur0, cur1 = 0, intervals[0][0], intervals[0][1]
    for t0, t1 in intervals[1:]:
        if t0 > cur1:
            union += cur1 - cur0
            cur0, cur1 = t0, t1
        else:
            cur1 = max(cur1, t1)
    union += cur1 - cur0
    first, end = intervals[0][0], max(t1 for _, t1 in intervals)
    if window:
        lo, hi, denom_kind = window[0], window[1], "explicit window"
    else:
        lo, hi, denom_kind = first, end, "kernel envelope"
    span = hi - lo
    scale = 1e-6 / per
    rows = {f: {"ms": busy[f] * scale, "launches": launches[f] / per} for f in busy}
    if span > union:
        rows[IDLE_ROW] = {"ms": (span - union) * scale, "launches": 0.0}
    meta = {
        "kernels": len(intervals),
        "denominator": denom_kind,
        "window_ns": list(window) if window else None,
        "agent": agent,
        "per": per,
        "straddlers_clipped": straddlers,
        "span_ms_per_unit": span * scale,
        "busy_union_ms_per_unit": union * scale,
        "overlap_ms_per_unit": (sum(busy.values()) - union) * scale,
        "lead_gap_ms_per_unit": (first - lo) * scale,
        "tail_gap_ms_per_unit": (hi - end) * scale,
        "top_unmatched": sorted(unmatched.items(), key=lambda kv: -kv[1])[:top_unmatched],
        "scratch_kernels": sorted(scratch.items())[:20],
    }
    return rows, span * scale, meta


# ----------------------------------------------------------------------------- budget

def load_budget(path, bw_override=None, device_override=None, frac=0.90):
    spec = load_json(path, "budget")
    if spec.get("schema") != "engine-family-budget/v1":
        raise InputError("budget %s: schema must be engine-family-budget/v1" % path)
    extra = sorted(set(spec) - BUDGET_KEYS)
    if extra:
        raise InputError("budget %s: unknown key(s) %s" % (path, ", ".join(extra)))
    unit = spec.get("unit")
    if not isinstance(unit, str) or not unit:
        raise InputError("budget %s: 'unit' is required (e.g. \"round\")" % path)
    scope = spec.get("scope") or {}
    if not isinstance(scope, dict) or set(scope) - {"per", "window_ns"}:
        raise InputError("budget %s: scope must be an object with optional per, window_ns" % path)
    if "per" in scope:
        number(scope["per"], "budget scope.per", positive=True)
    if "window_ns" in scope:
        if not isinstance(scope["window_ns"], str):
            raise InputError("budget %s: scope.window_ns must be \"START:END\"" % path)
        parse_range(scope["window_ns"], "budget scope.window_ns")
    dev = spec.get("device", {})
    if not isinstance(dev, dict):
        raise InputError("budget %s: device must be an object" % path)
    extra = sorted(set(dev) - DEVICE_KEYS)
    if extra:
        raise InputError("budget %s: unknown device key(s) %s" % (path, ", ".join(extra)))
    name = dev.get("name")
    if device_override is not None and device_override != name:
        if "bw_GBps" in dev or "peaks_TFLOPs" in dev:
            raise InputError("budget %s: device rates belong to %r; --device %r would price another board with "
                             "them. Write a budget for that board" % (path, name, device_override))
        name = device_override
    preset = BOARD_PRESETS.get(name)
    if bw_override is not None:
        bw, source = number(bw_override, "--bw", positive=True), "--bw"
    elif "bw_GBps" in dev:
        bw, source = number(dev["bw_GBps"], "device.bw_GBps", positive=True), "budget device.bw_GBps"
    elif preset:
        bw, source = preset["bw_GBps"], "preset %s (%s)" % (name, preset["note"])
    elif name in ARCH_NAMES:
        raise InputError("device %r is an architecture, not a board + memory config; use one of %s, "
                         "device.bw_GBps or --bw" % (name, sorted(BOARD_PRESETS)))
    else:
        raise InputError("no bandwidth: set device.bw_GBps, a board preset %s, or --bw" % sorted(BOARD_PRESETS))
    peaks = dev.get("peaks_TFLOPs", {})
    if not isinstance(peaks, dict):
        raise InputError("budget %s: device.peaks_TFLOPs must be an object" % path)
    peaks = {k: number(v, "peaks_TFLOPs.%s" % k, positive=True) for k, v in peaks.items()}
    fams = spec.get("families")
    if not isinstance(fams, dict) or not fams:
        raise InputError("budget %s: 'families' must be a nonempty object" % path)
    floors = {}
    for fam, item in fams.items():
        if not isinstance(item, dict):
            raise InputError("budget family %s must be an object" % fam)
        extra = sorted(set(item) - FAMILY_KEYS)
        if extra:
            raise InputError("budget family %s: unknown key(s) %s" % (fam, ", ".join(extra)))
        unit_b = item.get("bytes_unit", "B")
        if unit_b not in UNITS_B:
            raise InputError("family %s: bytes_unit %r not in %s" % (fam, unit_b, sorted(UNITS_B)))
        nbytes = number(item["bytes"], "family %s bytes" % fam) * UNITS_B[unit_b] if "bytes" in item else 0.0
        flop = number(item["flop"], "family %s flop" % fam) if "flop" in item else 0.0
        serial = number(item["serial_ms"], "family %s serial_ms" % fam) if "serial_ms" in item else 0.0
        if nbytes <= 0 and flop <= 0:
            raise InputError("family %s: needs bytes and/or flop > 0" % fam)
        t_mem = nbytes / (bw * 1e9) * 1e3
        t_cmp, peak_key = 0.0, item.get("peak")
        if flop > 0:
            if peak_key not in peaks:
                raise InputError("family %s: flop given but peak %r missing from device.peaks_TFLOPs" % (fam, peak_key))
            t_cmp = flop / (peaks[peak_key] * 1e12) * 1e3
        floor = max(t_mem, t_cmp) + serial
        floors[fam] = {
            "floor_ms": floor, "budget_ms": floor / frac,
            "bound": "memory" if t_mem >= t_cmp else "compute",
            "GB": nbytes / 1e9, "flop": flop, "peak": peak_key if flop > 0 else None,
            "peak_TFLOPs": peaks.get(peak_key) if flop > 0 else None,
            "mem_ms": t_mem, "compute_ms": t_cmp, "serial_ms": serial,
            "source": item.get("source", ""),
        }
    roof = {"board": name, "memory": dev.get("memory") or (preset or {}).get("memory"),
            "bw_GBps": bw, "rate_source": source, "budget_frac": frac, "unit": unit, "scope": scope,
            "peaks_TFLOPs": peaks}
    return floors, roof


def check_scope(cmd, roof, unit, per, window):
    """Budget and measurement must describe the same unit (and, for traces, the same count and window)."""
    if roof["unit"] != unit:
        if cmd == "steps":
            raise InputError("budget unit %r but step receipts are per %s; convert the budget to per-round "
                             "bytes/flop yourself (no implicit conversion)" % (roof["unit"], STEP_UNIT))
        raise InputError("budget unit %r does not match trace --unit %r" % (roof["unit"], unit))
    scope = roof["scope"]
    if "per" in scope and float(scope["per"]) != per:
        raise InputError("budget scope.per %g does not match --per %g" % (scope["per"], per))
    if "window_ns" in scope and parse_range(scope["window_ns"], "scope.window_ns") != window:
        raise InputError("budget scope.window_ns %s does not match --window" % scope["window_ns"])


# ----------------------------------------------------------------------------- report

def build_table(rows, total_ms, floors):
    """Returns (table, unmatched budget keys). Priced rows rank by signed gap; unpriced rows follow."""
    table = []
    for fam, r in rows.items():
        ent = {"family": fam, "ms": r["ms"], "launches": r["launches"],
               "share_pct": r["ms"] / total_ms * 100.0 if total_ms > 0 else None}
        fl = floors.get(fam) if floors else None
        if fam == IDLE_ROW:
            ent["status"] = "gap"
        elif fl is None:
            ent["status"] = "unpriced" if floors else "-"
        else:
            ent.update(floor_ms=fl["floor_ms"], budget_ms=fl["budget_ms"], bound=fl["bound"], GB=fl["GB"],
                       flop=fl["flop"], peak=fl["peak"], peak_TFLOPs=fl["peak_TFLOPs"])
            if r["ms"] > 0:
                ent.update(status="priced", roof_pct=fl["floor_ms"] / r["ms"] * 100.0,
                           gap_ms=r["ms"] - fl["budget_ms"],
                           GBps=fl["GB"] / (r["ms"] * 1e-3) if fl["GB"] > 0 else None)
            else:
                ent.update(status="zero time", roof_pct=None, gap_ms=None, GBps=None)
        table.append(ent)
    order = {"priced": 0, "zero time": 1, "unpriced": 2, "gap": 3, "-": 2}
    table.sort(key=lambda e: (order[e["status"]], -(e["gap_ms"] if e["status"] == "priced" else e["ms"])))
    unmatched = sorted(set(floors or {}) - set(rows))
    return table, unmatched


def fmt(v, spec):
    return "-" if v is None else format(v, spec)


def print_table(table, total_ms, unit, floors, unmatched, cmd, meta, out):
    has_budget = bool(floors)
    head = "| family | ms/%s | share %% | launches/%s |" % (unit, unit)
    sep = "|---|---:|---:|---:|"
    if has_budget:
        head += " status | floor ms | % roof | budget ms | gap ms | GB/s | bound |"
        sep += "---|---:|---:|---:|---:|---:|---|"
    print(head, file=out)
    print(sep, file=out)
    for e in table:
        line = "| %s | %s | %s | %s |" % (e["family"], fmt(e["ms"], ".3f"), fmt(e["share_pct"], ".1f"),
                                         fmt(e["launches"], ".1f"))
        if has_budget:
            line += " %s | %s | %s | %s | %s | %s | %s |" % (
                e["status"], fmt(e.get("floor_ms"), ".3f"), fmt(e.get("roof_pct"), ".1f"),
                fmt(e.get("budget_ms"), ".3f"), fmt(e.get("gap_ms"), "+.3f"), fmt(e.get("GBps"), ".0f"),
                e.get("bound", "-"))
        print(line, file=out)
    summed = sum(e["ms"] for e in table)
    print("\ntotal %.3f ms/%s; rows sum %.3f (%s %%)" % (total_ms, unit, summed,
          fmt(summed / total_ms * 100.0 if total_ms else None, ".1f")), file=out)
    if not has_budget:
        return
    priced = [e for e in table if "floor_ms" in e]
    floor_sum = sum(e["floor_ms"] for e in priced)
    print("summed floors of priced families: %.3f ms/%s of aggregate work (not wall time)" % (floor_sum, unit),
          file=out)
    if cmd == "trace":
        print("kernels overlap by %.3f ms/%s; per-device and overlap evidence is needed before calling any gap "
              "removable wall time" % (meta["overlap_ms_per_unit"], unit), file=out)
    unpriced = [e["family"] for e in table if e["status"] == "unpriced"]
    zero = [e["family"] for e in table if e["status"] == "zero time"]
    print("unpriced (no budget entry, not time over budget): %s" % (", ".join(unpriced) or "none"), file=out)
    if zero:
        print("budgeted families with zero measured time (ratio undefined): %s" % ", ".join(zero), file=out)
    if unmatched:
        print("budget families not measured in this input: %s" % ", ".join(unmatched), file=out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("steps", help="step family timer receipts (optional, timer-capable builds)")
    st.add_argument("files", nargs="+")
    st.add_argument("--last", type=int, help="average the last N windows of the run (0 = all; default 3)")
    st.add_argument("--skip-first", type=int, help="drop the first N windows as warm-up (default 1)")
    st.add_argument("--run", type=int, help="which run to report (required when several runs are found)")
    st.add_argument("--windows", help="A:B; use exactly the windows whose counter is in A..B (inclusive)")
    st.add_argument("--cell-marker", help="regex; a matching non-receipt line starts a new cell (run)")
    st.add_argument("--list-runs", action="store_true", help="list runs found and exit")
    tr = sub.add_parser("trace", help="rocprofv3 kernel trace CSV")
    tr.add_argument("csv")
    tr.add_argument("--map", required=True, help="JSON {rules: [{pattern, family}, ...]}, first match wins")
    tr.add_argument("--per", type=float, default=1.0, help="number of units inside the window (default 1)")
    tr.add_argument("--unit", default="unit", help="name of the unit --per counts (round, token, ...)")
    tr.add_argument("--agent", help="keep only this Agent_Id (required when the trace holds several agents)")
    tr.add_argument("--top-unmatched", type=int, default=8)
    tr.add_argument("--window", help="START_NS:END_NS; the denominator. Kernels crossing an edge are clipped")
    for p in (st, tr):
        p.add_argument("--budget", help="engine-family-budget/v1 JSON (bytes/flop per family per unit)")
        p.add_argument("--bw", type=float, help="override bandwidth in GB/s (e.g. a measured streaming rate)")
        p.add_argument("--budget-frac", type=float, default=0.90, help="budget = floor / this (default 0.90)")
        p.add_argument("--device", help="override budget board name (%s)" % ", ".join(sorted(BOARD_PRESETS)))
        p.add_argument("--json", help="also write the table and metadata as JSON here")
    args = ap.parse_args(argv)
    out = sys.stdout
    try:
        if args.cmd == "steps":
            for flag in ("last", "skip_first"):
                if getattr(args, flag) is not None and getattr(args, flag) < 0:
                    raise InputError("--%s must be >= 0" % flag.replace("_", "-"))
            try:
                marker = re.compile(args.cell_marker) if args.cell_marker else None
            except re.error as exc:
                raise InputError("--cell-marker invalid regex: %s" % exc)
            runs = split_runs(read_step_windows(args.files, marker))
            if args.list_runs:
                for i, run in enumerate(runs):
                    d = describe(run)
                    ms = [w["header"]["round_ms"] for w in run]
                    print("run %d: %s, windows %s, %d windows, round_ms %.3f..%.3f%s"
                          % (i, d["source"], d["window_range"], len(run), min(ms), max(ms),
                             ", cell " + d["cell"] if d["cell"] else ""), file=out)
                return 0
            win_range = parse_range(args.windows, "--windows") if args.windows else None
            picked, run_idx, how = select_windows(runs, args.run, win_range, args.last, args.skip_first)
            rows, total, meta = mean_windows(picked)
            meta.update(run=run_idx, runs=len(runs), selection=how, unit=STEP_UNIT)
            unit, per, window = STEP_UNIT, None, None
        else:
            if not math.isfinite(args.per) or args.per <= 0:
                raise InputError("--per must be finite and > 0")
            window = parse_range(args.window, "--window") if args.window else None
            rows, total, meta = read_trace(args.csv, load_map(args.map), args.per, args.top_unmatched, window,
                                           args.agent)
            unit, per = args.unit, args.per
            meta["unit"] = unit
        floors, roof = {}, None
        if args.budget:
            if not 0 < args.budget_frac <= 1:
                raise InputError("--budget-frac must be in (0, 1]")
            floors, roof = load_budget(args.budget, args.bw, args.device, args.budget_frac)
            check_scope(args.cmd, roof, unit, per, window)
        elif args.bw is not None or args.device is not None:
            raise InputError("--bw/--device need --budget")
        table, unmatched = build_table(rows, total, floors)
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump({"unit": unit, "total_ms": total, "meta": meta, "roof": roof, "table": table,
                           "unpriced": [e["family"] for e in table if e["status"] == "unpriced"],
                           "zero_time_budgeted": [e["family"] for e in table if e["status"] == "zero time"],
                           "budget_not_measured": unmatched}, fh, indent=1, allow_nan=False)
    except (InputError, OSError, UnicodeError, csv.Error, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    if args.cmd == "steps":
        print("run %d of %d, %s: source %s, windows %s%s" % (meta["run"], meta["runs"], meta["selection"],
              meta["source"], meta["window_range"], ", cell " + meta["cell"] if meta["cell"] else ""), file=out)
        print("%d windows, %d rounds (rounds/window %s), round %.3f ms (rounds-weighted), window spread %.1f %%, "
              "skipped stamps %d" % (meta["windows"], meta["rounds"],
                                     ",".join("%g" % r for r in meta["rounds_per_window"]), meta["round_ms"],
                                     meta["round_ms_spread_pct"], meta["skipped_stamps"]), file=out)
        if meta["runs"] == 1 and not args.windows and not args.cell_marker:
            print("note: assumes this input is one workload; a workload change that keeps the counter and family "
                  "names is invisible here (use --cell-marker or --windows)", file=out)
        if meta["round_ms_spread_pct"] > 3.0:
            print("warning: window spread > 3 %; hypotheses: a workload or cell change inside the selection, "
                  "a dependency or clock change, interference. Check a matching timeline before attributing",
                  file=out)
        if meta["skipped_stamps"]:
            print("warning: skipped stamps > 0 (stamps from another device); per-family time is partial", file=out)
    else:
        print("%d kernels%s; denominator %s %.3f, busy %.3f, overlap %.3f ms/%s (per %g); clipped straddlers %d"
              % (meta["kernels"], " on agent %s" % meta["agent"] if meta["agent"] is not None else "",
                 meta["denominator"], meta["span_ms_per_unit"], meta["busy_union_ms_per_unit"],
                 meta["overlap_ms_per_unit"], unit, per, meta["straddlers_clipped"]), file=out)
    if roof:
        print("roof: board %s, %.0f GB/s from %s, budget = floor / %.2f" % (roof["board"], roof["bw_GBps"],
              roof["rate_source"], roof["budget_frac"]), file=out)
    print("", file=out)
    print_table(table, total, unit, floors, unmatched, args.cmd, meta, out)
    if args.cmd == "trace":
        if meta["top_unmatched"]:
            print("\nunclassified kernels (largest first):", file=out)
            for name, ns in meta["top_unmatched"]:
                print("  %.3f ms/%s  %s" % (ns * 1e-6 / args.per, unit, name[:110]), file=out)
        if meta["scratch_kernels"]:
            print("\nkernels with scratch > 0 (check the ISA for spills):", file=out)
            for name, size in meta["scratch_kernels"]:
                print("  %s  %s" % (size, name[:100]), file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
