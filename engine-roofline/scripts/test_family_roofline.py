#!/usr/bin/env python3
"""Unit tests for family_roofline.py (synthetic inputs only). Run: python -m unittest test_family_roofline -v"""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import family_roofline as fr  # noqa: E402

BOARD = "ryzen-ai-max-lpddr5x-8000-256bit"
HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(HERE), "examples")


def receipt(window, round_ms, fams, rounds=16):
    parts = ["strix-step-family/v1 window=%d rounds=%d round_ms=%.3f device_ms=%.3f" % (window, rounds, round_ms, round_ms)]
    for name, ms, launches in fams:
        parts.append("%s_ms=%.3f %s_launches=%.1f %s_stamps=1.0" % (name, ms, name, launches, name))
    parts.append("skipped=0")
    return " ".join(parts)


class Tmp:
    def __init__(self):
        self.dir = tempfile.TemporaryDirectory()

    def write(self, name, text):
        path = os.path.join(self.dir.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = fr.main(argv)
    return rc, out.getvalue(), err.getvalue()


class StepsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Tmp()
        self.addCleanup(self.tmp.dir.cleanup)

    def test_parse_family_names_with_underscores(self):
        h, f = fr.parse_step_line(receipt(3, 10.0, [("moe_gate_up", 6.0, 96), ("host", 0.5, 0)]))
        self.assertEqual(h["window"], 3)
        self.assertEqual(f["moe_gate_up"]["ms"], 6.0)
        self.assertEqual(f["moe_gate_up"]["launches"], 96)
        self.assertNotIn("round", f)
        self.assertNotIn("device", f)

    def test_prose_naming_the_tag_is_ignored(self):
        self.assertIsNone(fr.parse_step_line("-- last 3 strix-step-family/v1 windows"))

    def test_runs_split_on_reset_jump_and_family_change(self):
        a = [("x", 1.0, 1)]
        b = [("y", 1.0, 1)]
        text = "\n".join([receipt(1, 1, a), receipt(2, 1, a),   # run 0
                          receipt(1, 1, a),                      # reset -> run 1
                          receipt(5, 1, a),                      # jump -> run 2
                          receipt(6, 1, b)])                     # family change -> run 3
        runs = fr.split_runs(fr.read_step_windows([self.tmp.write("r.log", text)]))
        self.assertEqual([len(r) for r in runs], [2, 1, 1, 1])

    def test_mean_and_budget(self):
        fams = [("moe_gate_up", 4.0, 96), ("attn_core", 2.0, 48), ("host", 0.0, 0)]
        text = "\n".join(receipt(w, 6.0, fams) for w in range(4))
        log = self.tmp.write("r.log", "noise\n" + text + "\ntrailer\n")
        budget = self.tmp.write("b.json", json.dumps({
            "schema": "engine-family-budget/v1", "unit": "round",
            "device": {"name": BOARD, "peaks_TFLOPs": {"bf16": 50.0}},
            "families": {"moe_gate_up": {"bytes": 512, "bytes_unit": "MB"},
                         "attn_core": {"bytes": 1, "bytes_unit": "MB", "flop": 5e10, "peak": "bf16"}}}))
        out_json = os.path.join(self.tmp.dir.name, "o.json")
        rc, out, err = run(["steps", log, "--budget", budget, "--json", out_json])
        self.assertEqual(rc, 0, err)
        data = json.loads(open(out_json, encoding='utf-8').read())
        rows = {r["family"]: r for r in data["table"]}
        # 512 MB at 256 GB/s = 2.0 ms -> 50 % of 4.0 ms
        self.assertAlmostEqual(rows["moe_gate_up"]["floor_ms"], 2.0, places=6)
        self.assertAlmostEqual(rows["moe_gate_up"]["roof_pct"], 50.0, places=6)
        self.assertEqual(rows["moe_gate_up"]["bound"], "memory")
        self.assertAlmostEqual(rows["moe_gate_up"]["gap_ms"], 4.0 - 2.0 / 0.9, places=6)
        # 5e10 FLOP at 50 TFLOP/s = 1.0 ms > 1 MB / 256 GB/s -> compute bound, 50 %
        self.assertAlmostEqual(rows["attn_core"]["floor_ms"], 1.0, places=6)
        self.assertEqual(rows["attn_core"]["bound"], "compute")
        self.assertEqual(data["meta"]["windows"], 3)  # skip-first 1, last 3
        self.assertIn("% roof", out)
        self.assertNotIn("%%", out)

    def test_bad_inputs_exit_2(self):
        log = self.tmp.write("r.log", receipt(0, 1.0, [("x", 1.0, 1)]))
        self.assertEqual(run(["steps", self.tmp.write("e.log", "nothing")])[0], 2)
        self.assertEqual(run(["steps", log, "--run", "5"])[0], 2)
        bad = self.tmp.write("b.json", json.dumps({"schema": "engine-family-budget/v1", "device": {"name": "nope"},
                                                   "families": {"x": {"bytes": 1}}}))
        self.assertEqual(run(["steps", log, "--skip-first", "0", "--budget", bad])[0], 2)
        nopeak = self.tmp.write("p.json", json.dumps({"schema": "engine-family-budget/v1", "unit": "round",
                                                      "device": {"name": BOARD},
                                                      "families": {"x": {"flop": 1e9, "peak": "fp8"}}}))
        self.assertEqual(run(["steps", log, "--skip-first", "0", "--budget", nopeak])[0], 2)


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Tmp()
        self.addCleanup(self.tmp.dir.cleanup)
        rows = ['"Kind","Kernel_Name","Start_Timestamp","End_Timestamp","Scratch_Size"',
                '"K","gate_up_kernel<1>",1000000,3000000,0',
                '"K","attn_step",3000000,4000000,0',
                '"K","mystery",5000000,5500000,256',      # 1 ms idle before it
                '"K","load_kernel",90000000,99000000,0']  # outside the window below
        self.csv = self.tmp.write("t.csv", "\n".join(rows) + "\n")
        self.map = self.tmp.write("m.json", json.dumps({"rules": [{"pattern": "gate_up", "family": "moe"},
                                                                  {"pattern": "attn", "family": "attn"}]}))

    def test_trace_window_idle_unclassified_scratch(self):
        out_json = os.path.join(self.tmp.dir.name, "o.json")
        rc, out, err = run(["trace", self.csv, "--map", self.map, "--window", "0:10000000", "--per", "2",
                            "--json", out_json])
        self.assertEqual(rc, 0, err)
        data = json.loads(open(out_json, encoding='utf-8').read())
        rows = {r["family"]: r for r in data["table"]}
        self.assertAlmostEqual(rows["moe"]["ms"], 1.0)          # 2 ms / 2 units
        # explicit window is the denominator: 10 ms - 3.5 ms busy, edge gaps included, / 2 units
        self.assertAlmostEqual(rows["(idle gaps)"]["ms"], 3.25)
        self.assertAlmostEqual(rows["unclassified"]["ms"], 0.25)
        self.assertNotIn("load_kernel", out)
        self.assertIn("Scratch_Size=256", out)

    def test_trace_errors(self):
        self.assertEqual(run(["trace", self.csv, "--map", self.map, "--window", "5:1"])[0], 2)
        self.assertEqual(run(["trace", self.csv, "--map", self.map, "--per", "0"])[0], 2)
        badmap = self.tmp.write("bad.json", json.dumps({"rules": [{"pattern": "(", "family": "x"}]}))
        self.assertEqual(run(["trace", self.csv, "--map", badmap])[0], 2)


def budget_spec(**kw):
    spec = {"schema": "engine-family-budget/v1", "unit": "round",
            "device": {"name": BOARD, "peaks_TFLOPs": {"bf16": 50.0}},
            "families": {"x": {"bytes": 256, "bytes_unit": "MB"}}}
    spec.update(kw)
    return spec


class ReviewStepsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Tmp()
        self.addCleanup(self.tmp.dir.cleanup)

    def write_budget(self, spec, name="b.json"):
        return self.tmp.write(name, json.dumps(spec) if not isinstance(spec, str) else spec)

    # finding 1: a B4 -> B5 change keeps the counter and family names
    def b4_b5_log(self, marker=False):
        lines = [receipt(w, 4.0, [("x", 4.0, 10)]) for w in range(7, 11)]
        if marker:
            lines.append("== arm B5")
        lines += [receipt(w, 9.0, [("x", 9.0, 10)]) for w in range(11, 14)]
        return self.tmp.write("ab.log", "== arm B4\n" + "\n".join(lines) + "\n")

    def test_b4_b5_transition_needs_explicit_cells(self):
        log = self.b4_b5_log()
        rc, out, _ = run(["steps", log])          # undetectable: one run; the note must say so
        self.assertEqual(rc, 0)
        self.assertIn("note: assumes this input is one workload", out)
        self.assertIn("windows 11..13", out)        # selected range is printed
        out_json = os.path.join(self.tmp.dir.name, "o.json")
        rc, out, err = run(["steps", log, "--windows", "8:10", "--json", out_json])
        self.assertEqual(rc, 0, err)
        data = json.loads(open(out_json, encoding="utf-8").read())
        self.assertAlmostEqual(data["table"][0]["ms"], 4.0)
        self.assertEqual(data["meta"]["window_range"], "8..10")
        self.assertIn("source %s:3-5" % log, out)
        self.assertEqual(run(["steps", log, "--windows", "8:10", "--last", "2"])[0], 2)
        self.assertEqual(run(["steps", log, "--windows", "5:9"])[0], 2)   # windows 5, 6 absent

    def test_b4_b5_cell_marker_splits_and_requires_choice(self):
        log = self.b4_b5_log(marker=True)
        rc, out, _ = run(["steps", log, "--cell-marker", "^== arm", "--list-runs"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.count("run "), 2)
        self.assertIn("arm B5", out)
        rc, _, err = run(["steps", log, "--cell-marker", "^== arm"])
        self.assertEqual(rc, 2)
        self.assertIn("--run", err)
        rc, out, _ = run(["steps", log, "--cell-marker", "^== arm", "--run", "0"])
        self.assertEqual(rc, 0)
        self.assertIn("| x | 4.000 |", out)

    # finding 4: partial / malformed receipts
    def test_malformed_receipts_rejected_with_line(self):
        good = receipt(1, 1.0, [("x", 1.0, 1)])
        cases = {
            "no_launches": good.replace(" x_launches=1.0", ""),
            "no_ms": good.replace(" x_ms=1.000", ""),
            "dup": good + " x_ms=2.0",
            "dup_header": good + " rounds=4",
            "no_rounds": good.replace(" rounds=16", ""),
            "frac_rounds": good.replace("rounds=16", "rounds=1.5"),
            "negative": good.replace("x_ms=1.000", "x_ms=-1"),
            "nan": good.replace("x_ms=1.000", "x_ms=nan"),
        }
        for name, line in cases.items():
            self.assertNotEqual(line, good, name)
            log = self.tmp.write(name + ".log", "header\n" + line + "\n")
            rc, _, err = run(["steps", log, "--skip-first", "0"])
            self.assertEqual(rc, 2, name)
            self.assertIn("%s:2" % log, err, name)
        h, f = fr.parse_step_line(receipt(1, 1.0, [("host", 0.5, 0)]))
        self.assertIn("host", f)
        self.assertEqual(h["device_ms"], 1.0)

    # finding 6: rounds-weighted mean
    def test_round_weighted_mean(self):
        text = "\n".join([receipt(1, 2.0, [("x", 2.0, 1)], rounds=1),
                          receipt(2, 10.0, [("x", 10.0, 1)], rounds=3)])
        out_json = os.path.join(self.tmp.dir.name, "o.json")
        rc, _, err = run(["steps", self.tmp.write("w.log", text), "--skip-first", "0", "--json", out_json])
        self.assertEqual(rc, 0, err)
        data = json.loads(open(out_json, encoding="utf-8").read())
        self.assertAlmostEqual(data["total_ms"], 8.0)
        self.assertAlmostEqual(data["table"][0]["ms"], 8.0)
        self.assertAlmostEqual(data["meta"]["round_ms_equal_window_mean"], 6.0)
        self.assertGreater(data["meta"]["round_ms_spread_pct"], 3.0)

    # finding 3: unit scope
    def test_step_budget_must_be_per_round(self):
        log = self.tmp.write("r.log", receipt(0, 1.0, [("x", 1.0, 1)]))
        rc, _, err = run(["steps", log, "--skip-first", "0", "--budget", self.write_budget(budget_spec(unit="token"))])
        self.assertEqual(rc, 2)
        self.assertIn("per-round", err)
        nounit = budget_spec()
        del nounit["unit"]
        self.assertEqual(run(["steps", log, "--skip-first", "0", "--budget", self.write_budget(nounit)])[0], 2)

    # findings 5 and 7: budget validation and board presets
    def test_budget_validation(self):
        log = self.tmp.write("r.log", receipt(0, 1.0, [("x", 1.0, 1)]))
        base = ["steps", log, "--skip-first", "0", "--budget"]
        bad = [
            "[1, 2]",
            '{"schema": "engine-family-budget/v1", "unit": "round", "unit": "token"}',
            json.dumps(budget_spec())[:-1] + ', "families": {"x": {"bytes": NaN}}}',
            json.dumps(budget_spec(families={"x": {"bytes": -5}})),
            json.dumps(budget_spec(families={"x": {"bytes": "5"}})),
            json.dumps(budget_spec(families={"x": {"bytes": 1, "byte": 2}})),
            json.dumps(budget_spec(families={})),
            json.dumps(budget_spec(families=None)),
            json.dumps(budget_spec(device={"name": BOARD, "bw_GBps": 0})),
            json.dumps(budget_spec(device={"name": "gfx1151"})),
            json.dumps(budget_spec(device={"name": BOARD, "peaks_TFLOPs": {"bf16": -1}})),
        ]
        for i, text in enumerate(bad):
            rc, _, err = run(base + [self.write_budget(text, "b%d.json" % i)])
            self.assertEqual(rc, 2, (i, text, err))
        ok = self.write_budget(budget_spec())
        self.assertEqual(run(base + [ok])[0], 0)
        self.assertEqual(run(base + [ok, "--bw", "0"])[0], 2)       # zero override is not "no override"
        self.assertEqual(run(base + [ok, "--bw", "nan"])[0], 2)
        self.assertEqual(run(base + [ok, "--budget-frac", "nan"])[0], 2)
        # the arch alias is not a board; with an explicit rate the name is just a label
        explicit = self.write_budget(budget_spec(device={"name": "gfx1151", "bw_GBps": 200.0}), "e.json")
        self.assertEqual(run(base + [explicit])[0], 0)
        # a device override must not reuse another board's rates
        self.assertEqual(run(base + [explicit, "--device", "rtx-pro-6000-blackwell-gddr7-512bit"])[0], 2)
        norates = self.write_budget(budget_spec(device={"name": BOARD}), "n.json")
        out_json = os.path.join(self.tmp.dir.name, "o.json")
        rc, out, err = run(base + [norates, "--device", "rtx-pro-6000-blackwell-gddr7-512bit", "--json", out_json])
        self.assertEqual(rc, 0, err)
        data = json.loads(open(out_json, encoding="utf-8").read())
        roof = data["roof"]
        self.assertEqual(roof["board"], "rtx-pro-6000-blackwell-gddr7-512bit")
        self.assertEqual(roof["bw_GBps"], 1792.0)
        self.assertIn("preset", roof["rate_source"])
        self.assertEqual(roof["budget_frac"], 0.9)
        self.assertAlmostEqual(data["table"][0]["GB"], 0.256)

    def test_json_output_failure_exits_2(self):
        log = self.tmp.write("r.log", receipt(0, 1.0, [("x", 1.0, 1)]))
        target = os.path.join(self.tmp.dir.name, "missing_dir", "o.json")
        self.assertEqual(run(["steps", log, "--skip-first", "0", "--json", target])[0], 2)

    # findings 8 and 9: inventory, zero time, unpriced ranking
    def test_unmatched_zero_time_and_unpriced(self):
        log = self.tmp.write("r.log", receipt(0, 10.0, [("x", 1.0, 1), ("z", 0.0, 0), ("big", 8.0, 2)]))
        spec = budget_spec(families={"x": {"bytes": 256, "bytes_unit": "MB"},
                                     "z": {"bytes": 1, "bytes_unit": "MB"},
                                     "ghost": {"bytes": 1, "bytes_unit": "MB"}})
        out_json = os.path.join(self.tmp.dir.name, "o.json")
        rc, out, err = run(["steps", log, "--skip-first", "0", "--budget", self.write_budget(spec),
                            "--json", out_json])
        self.assertEqual(rc, 0, err)
        data = json.loads(open(out_json, encoding="utf-8").read())
        rows = {r["family"]: r for r in data["table"]}
        self.assertEqual(data["budget_not_measured"], ["ghost"])
        self.assertEqual(data["zero_time_budgeted"], ["z"])
        self.assertIsNone(rows["z"]["roof_pct"])
        self.assertIsNone(rows["z"]["gap_ms"])
        self.assertAlmostEqual(rows["z"]["floor_ms"], 1e6 / 256e9 * 1e3)
        self.assertEqual(rows["big"]["status"], "unpriced")
        self.assertNotIn("gap_ms", rows["big"])
        self.assertEqual(data["table"][0]["family"], "x")   # priced first, despite big's larger time
        self.assertIn("ghost", out)
        self.assertIn("aggregate work", out)


class ReviewTraceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Tmp()
        self.addCleanup(self.tmp.dir.cleanup)
        self.map = self.tmp.write("m.json", json.dumps({"rules": [{"pattern": "k", "family": "k"}]}))

    def trace(self, rows, header='"Kernel_Name","Start_Timestamp","End_Timestamp"', name="t.csv"):
        return self.tmp.write(name, header + "\n" + "\n".join(rows) + "\n")

    def meta(self, csv_path, *extra):
        out_json = os.path.join(self.tmp.dir.name, "o.json")
        rc, out, err = run(["trace", csv_path, "--map", self.map, "--json", out_json] + list(extra))
        self.assertEqual(rc, 0, err)
        return json.loads(open(out_json, encoding="utf-8").read()), out

    # finding 2
    def test_nested_intervals_use_max_end(self):
        data, _ = self.meta(self.trace(['"k1",0,10000000', '"k2",1000000,2000000']))
        m = data["meta"]
        self.assertAlmostEqual(m["span_ms_per_unit"], 10.0)
        self.assertAlmostEqual(m["busy_union_ms_per_unit"], 10.0)
        self.assertAlmostEqual(m["overlap_ms_per_unit"], 1.0)
        self.assertEqual(m["denominator"], "kernel envelope")
        self.assertNotIn("(idle gaps)", [r["family"] for r in data["table"]])

    def test_window_edges_gaps_and_straddlers(self):
        path = self.trace(['"k1",1000000,3000000',     # straddles start (window 2..8 ms)
                           '"k2",4000000,5000000',
                           '"k3",7000000,9000000',     # straddles end
                           '"k4",9000000,9500000'])    # outside
        data, _ = self.meta(path, "--window", "2000000:8000000")
        m = data["meta"]
        self.assertEqual(m["denominator"], "explicit window")
        self.assertEqual(m["straddlers_clipped"], 2)
        self.assertAlmostEqual(m["span_ms_per_unit"], 6.0)
        self.assertAlmostEqual(m["busy_union_ms_per_unit"], 3.0)
        rows = {r["family"]: r for r in data["table"]}
        self.assertAlmostEqual(rows["k"]["ms"], 3.0)
        self.assertAlmostEqual(rows["(idle gaps)"]["ms"], 3.0)
        # edge gaps: window wider than the kernels
        data, _ = self.meta(self.trace(['"k",3000000,4000000'], name="e.csv"), "--window", "2000000:6000000")
        self.assertAlmostEqual(data["meta"]["lead_gap_ms_per_unit"], 1.0)
        self.assertAlmostEqual(data["meta"]["tail_gap_ms_per_unit"], 2.0)
        self.assertAlmostEqual({r["family"]: r for r in data["table"]}["(idle gaps)"]["ms"], 3.0)

    # finding 3
    def test_trace_unit_and_scope_must_match_budget(self):
        path = self.trace(['"k",0,1000000'])
        b = self.tmp.write("b.json", json.dumps(budget_spec(families={"k": {"bytes": 1, "bytes_unit": "MB"}},
                                                            scope={"per": 4, "window_ns": "0:2000000"})))
        base = ["trace", path, "--map", self.map, "--budget", b]
        self.assertEqual(run(base + ["--per", "4", "--window", "0:2000000"])[0], 2)          # unit "unit"
        self.assertEqual(run(base + ["--unit", "token", "--per", "4", "--window", "0:2000000"])[0], 2)
        self.assertEqual(run(base + ["--unit", "round", "--per", "2", "--window", "0:2000000"])[0], 2)
        self.assertEqual(run(base + ["--unit", "round", "--per", "4", "--window", "0:3000000"])[0], 2)
        self.assertEqual(run(base + ["--unit", "round", "--per", "4", "--window", "0:2000000"])[0], 0)

    # finding 5
    def test_trace_shape_errors(self):
        good = self.trace(['"k",0,1000000'])
        cases = [
            ("ragged", self.trace(['"k",0'], name="r.csv")),
            ("extra", self.trace(['"k",0,1,2'], name="x.csv")),
            ("dup header", self.trace(['"k",0,1,2'], header='"Kernel_Name","Start_Timestamp","End_Timestamp",'
                                                           '"Kernel_Name"', name="d.csv")),
        ]
        for name, path in cases:
            self.assertEqual(run(["trace", path, "--map", self.map])[0], 2, name)
        for text in ('[{"pattern": "k", "family": "k"}]', '{"rules": [["k", "k"]]}',
                     '{"rules": [{"pattern": "k", "family": "k"}], "rules": []}'):
            m = self.tmp.write("bad.json", text)
            self.assertEqual(run(["trace", good, "--map", m])[0], 2, text)
        self.assertEqual(run(["trace", good, "--map", self.map, "--per", "nan"])[0], 2)
        self.assertEqual(run(["trace", good, "--map", self.map, "--per", "inf"])[0], 2)

    def test_multiple_agents_need_filter(self):
        path = self.trace(['1,"k",0,1000000', '2,"k",0,3000000'],
                          header='"Agent_Id","Kernel_Name","Start_Timestamp","End_Timestamp"')
        rc, _, err = run(["trace", path, "--map", self.map])
        self.assertEqual(rc, 2)
        self.assertIn("--agent", err)
        data, out = self.meta(path, "--agent", "2")
        self.assertAlmostEqual(data["table"][0]["ms"], 3.0)
        self.assertEqual(run(["trace", path, "--map", self.map, "--agent", "9"])[0], 2)

    # finding 20: the shipped example runs CPU-only and prices every mapped hot family
    def test_shipped_example(self):
        out_json = os.path.join(self.tmp.dir.name, "o.json")
        rc, out, err = run(["trace", os.path.join(EXAMPLES, "trace-example.csv"),
                            "--map", os.path.join(EXAMPLES, "map-example.json"), "--agent", "1",
                            "--window", "1000000:3100000", "--unit", "round", "--per", "2",
                            "--budget", os.path.join(EXAMPLES, "budget-example.json"), "--json", out_json])
        self.assertEqual(rc, 0, err)
        data = json.loads(open(out_json, encoding="utf-8").read())
        rows = {r["family"]: r for r in data["table"]}
        self.assertEqual(rows["moe_gate_up"]["status"], "priced")
        self.assertAlmostEqual(rows["moe_gate_up"]["ms"], 0.3)
        self.assertLess(rows["attn_core"]["roof_pct"], 100.0)
        self.assertEqual(rows["norm"]["status"], "unpriced")
        self.assertEqual(data["budget_not_measured"], [])
        self.assertNotIn("other_device_kernel", out)


if __name__ == "__main__":
    unittest.main()
