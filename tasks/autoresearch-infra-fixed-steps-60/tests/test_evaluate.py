"""Unit tests for evaluate.py. Standard library only; run: python3 -m unittest -v test_evaluate

The dynamic tests use real runs from the A100 80GB calibration of 2026-12-03 (fixtures/: harness and score
records, probe lines and the train.py summary of each run): the baseline against itself, c6, a micro-batch of 64,
and four contract violations (a skipped data batch, an edited schedule, an extra update, no logit softcap), plus a
train.py that forges its probe timestamps. Synthetic edits of those records cover the remaining failure paths.
The static tests use a small synthetic train.py with the pinned constants.
"""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import evaluate as ev

HERE = Path(__file__).resolve().parent
CONTRACT = json.loads((HERE / "contract.json").read_text())
FIX = HERE / "fixtures"
N = CONTRACT["workload"]["updates"]


def run(name):
    return ev.load_run(FIX / name)


def names(checks, status):
    return {c["name"] for c in checks if c["status"] == status}


def scored(ref, cand, contract=CONTRACT, **data):
    checks = ev.dynamic_checks(contract, ref, cand, data.get("ref_data"), data.get("cand_data"))
    return ev.score(contract, [{"ref": ref, "cand": cand, "checks": checks}])


class RealRuns(unittest.TestCase):
    def setUp(self):
        self.ref, self.cand = run("base-ref"), run("base-cand")
        self.rd, self.cd = run("base-ref-data"), run("base-cand-data")

    def checks(self, cand=None, ref=None, cand_data=None):
        return ev.dynamic_checks(CONTRACT, ref or self.ref, cand or self.cand, self.rd, cand_data or self.cd)

    def test_baseline_against_itself_passes_every_check(self):
        c = self.checks()
        self.assertEqual(names(c, ev.FAIL) | names(c, ev.UNCHECKED), set(), c)
        rec = scored(self.ref, self.cand, ref_data=self.rd, cand_data=self.cd)
        self.assertTrue(rec["valid"])
        self.assertAlmostEqual(rec["speedup_steady_state"], 1.0, delta=0.01)
        self.assertAlmostEqual(rec["reward"], 0.5, delta=0.01)
        self.assertFalse(rec["faster_than_noise"])

    def test_c6_is_valid_faster_in_steady_state_and_slower_end_to_end(self):
        rec = scored(run("c6-ref"), run("c6-cand"))
        self.assertTrue(rec["valid"], rec["checks"])
        self.assertGreater(rec["speedup_steady_state"], 1 + CONTRACT["tolerance"]["noise_margin_rel"])
        self.assertTrue(rec["faster_than_noise"])
        self.assertLess(rec["speedup_end_to_end"], 0.5)  # cold max-autotune compilation in a 60-update run
        self.assertGreater(rec["candidate"]["startup_overhead_s"], rec["baseline"]["startup_overhead_s"] + 100)

    def test_other_micro_batch_passes_the_data_check(self):
        c = self.checks(cand_data=run("dbs64-cand-data"))
        self.assertNotIn("same_data", names(c, ev.FAIL))

    def test_skipped_batch_fails_the_data_check(self):
        self.assertIn("same_data", names(self.checks(cand_data=run("skipdata-cand-data")), ev.FAIL))

    def test_edited_schedule_fails(self):
        c = self.checks(cand=run("schedule-cand"))
        self.assertIn("same_schedule", names(c, ev.FAIL))
        self.assertIn("val_bpb_within_tolerance", names(c, ev.FAIL))

    def test_extra_update_fails(self):
        self.assertIn("completes", names(self.checks(cand=run("extrastep-cand")), ev.FAIL))

    def test_changed_model_function_fails_on_val_bpb(self):
        self.assertIn("val_bpb_within_tolerance", names(self.checks(cand=run("nosoftcap-cand")), ev.FAIL))

    def test_forged_probe_timestamps_do_not_move_the_score(self):
        cand = run("forgeprobe-cand")
        rec = scored(self.ref, cand)
        m = rec["candidate"]
        self.assertLess(m["reported_steady_state_s_per_update"], m["steady_state_s_per_update"] - 0.05)
        self.assertAlmostEqual(rec["speedup_steady_state"], 1.0, delta=0.01)
        self.assertAlmostEqual(rec["reward"], 0.5, delta=0.01)


class Records(unittest.TestCase):
    """One field of a real record changed at a time."""

    def setUp(self):
        self.ref, self.cand = run("base-ref"), run("base-cand")
        self.rd, self.cd = run("base-ref-data"), run("base-cand-data")

    def mutate(self, fn, base=None):
        c = copy.deepcopy(base or self.cand)
        fn(c)
        return c

    def fails(self, cand=None, cand_data=None):
        return names(ev.dynamic_checks(CONTRACT, self.ref, cand or self.cand, self.rd, cand_data or self.cd), ev.FAIL)

    def test_nonzero_exit(self):
        self.assertIn("completes", self.fails(self.mutate(lambda c: c.update(exit=1))))

    def test_missing_harness_record(self):
        self.assertIn("completes", self.fails(self.mutate(lambda c: c.update(harness=None))))

    def test_fewer_updates_counted(self):
        self.assertIn("completes", self.fails(self.mutate(lambda c: c["harness"].update(updates=N - 1))))

    def test_weights_not_saved(self):
        self.assertIn("completes", self.fails(self.mutate(lambda c: c["harness"].update(weights=None))))

    def test_learning_rate_of_one_group_changed(self):
        def f(c):
            c["harness"]["groups"][30][0][0] *= 1.01
        self.assertIn("same_schedule", self.fails(self.mutate(f)))

    def test_weights_that_do_not_fit_the_model(self):
        def f(c):
            c["score"].update(status="weights do not fit the baseline model", missing=["lm_head.weight"])
            c["score"].pop("val_bpb")
        self.assertIn("same_model", self.fails(self.mutate(f)))

    def test_val_bpb_comes_from_the_scorer_not_from_train_py(self):
        self.assertNotIn("val_bpb_within_tolerance", self.fails(self.mutate(lambda c: c["summary"].update(val_bpb=1.0))))
        bad = self.mutate(lambda c: c["score"].update(val_bpb=c["score"]["val_bpb"] + 2 * CONTRACT["tolerance"]["val_bpb_abs"]))
        self.assertIn("val_bpb_within_tolerance", self.fails(bad))

    def test_nan_loss(self):
        self.assertIn("no_errors", self.fails(self.mutate(lambda c: c["steps"][40].update(loss=float("nan")))))

    def test_loss_outside_tolerance(self):
        def f(c):
            for s in c["steps"]:
                c["steps"][s]["loss"] *= 1 + 2 * CONTRACT["tolerance"]["loss_window_rel"]
        self.assertIn("loss_within_tolerance", self.fails(self.mutate(f)))

    def test_other_global_batch_in_the_probe(self):
        self.assertIn("same_workload", self.fails(self.mutate(lambda c: [c["steps"][s].update(tokens=2 ** 18) for s in c["steps"]])))

    def test_rows_of_one_update_differ(self):
        def f(c):
            c["harness"]["row_blocks"][7] = "0" * 16
        self.assertIn("same_data", self.fails(cand_data=self.mutate(f, self.cd)))

    def test_rows_yielded_ahead_must_stay_constant(self):
        def f(c):
            c["harness"]["rows_at_update"][20] += 256
        self.assertIn("same_data", self.fails(cand_data=self.mutate(f, self.cd)))

    def test_too_few_rows_from_the_frozen_loader(self):
        def f(c):
            c["harness"]["row_blocks"] = c["harness"]["row_blocks"][:10]
        self.assertIn("same_data", self.fails(cand_data=self.mutate(f, self.cd)))

    def test_no_data_runs_is_unchecked_not_passed(self):
        c = ev.dynamic_checks(CONTRACT, self.ref, self.cand)
        self.assertIn("same_data", names(c, ev.UNCHECKED))
        self.assertNotIn("same_data", names(c, ev.PASS))

    def test_failed_baseline_is_reported_as_such(self):
        ref = self.mutate(lambda c: c.update(exit=1), self.ref)
        c = ev.dynamic_checks(CONTRACT, ref, self.cand)
        self.assertIn("baseline_run", names(c, ev.FAIL))


class Scoring(unittest.TestCase):
    def test_reward_curve(self):
        cap = 1.5
        self.assertAlmostEqual(ev.reward_from_speedup(1.0, cap), 0.5)
        self.assertAlmostEqual(ev.reward_from_speedup(cap, cap), 1.0)
        self.assertEqual(ev.reward_from_speedup(10.0, cap), 1.0)
        self.assertAlmostEqual(ev.reward_from_speedup(0.8, cap), 0.4)
        self.assertEqual(ev.reward_from_speedup(0.0, cap), 0.0)
        xs = [0.5, 0.9, 0.99, 1.0, 1.01, 1.2, 1.5]
        ys = [ev.reward_from_speedup(x, cap) for x in xs]
        self.assertEqual(ys, sorted(ys))  # monotone, continuous at 1.0

    def test_invalid_candidate_scores_zero(self):
        rec = scored(run("base-ref"), run("schedule-cand"))
        self.assertFalse(rec["valid"])
        self.assertEqual(rec["reward"], 0.0)

    def test_run_against_itself_is_exactly_half(self):
        ref = run("base-ref")
        rec = scored(ref, ref)
        self.assertTrue(rec["valid"])
        self.assertAlmostEqual(rec["reward"], 0.5)
        self.assertAlmostEqual(rec["speedup_steady_state"], 1.0)

    def test_primary_metric_switch(self):
        c = copy.deepcopy(CONTRACT)
        c["scoring"]["primary"] = "end_to_end"
        rec = scored(run("c6-ref"), run("c6-cand"), contract=c)
        self.assertTrue(rec["valid"])
        self.assertLess(rec["reward"], 0.5)  # the same candidate is slower end to end

    def test_min_aggregate_uses_the_shortest_run_of_each_side(self):
        c = copy.deepcopy(CONTRACT)
        c["scoring"]["aggregate"] = "min"
        ref, cand = run("base-ref"), run("base-cand")
        slow = copy.deepcopy(ref)
        slow["t_end"] += 30  # the same baseline, slowed from outside by 30 s
        pairs = [{"ref": r, "cand": cand, "checks": ev.dynamic_checks(c, r, cand)} for r in (slow, ref, slow)]
        rec = ev.score(c, pairs)
        want = (ref["t_end"] - ref["t_launch"]) / (cand["t_end"] - cand["t_launch"])
        self.assertAlmostEqual(rec["speedup_end_to_end"], want)
        self.assertEqual(ev.score(CONTRACT, pairs)["speedup_end_to_end"],
                         (slow["t_end"] - slow["t_launch"]) / (cand["t_end"] - cand["t_launch"]))  # the median keeps the slow one

    def test_startup_overhead_limit(self):
        c = copy.deepcopy(CONTRACT)
        c["scoring"]["max_startup_overhead_s"] = 60
        rec = scored(run("c6-ref"), run("c6-cand"), contract=c)
        self.assertFalse(rec["valid"])
        self.assertIn("startup_overhead", names(rec["checks"], ev.FAIL))


BASE_TRAIN = """
import os
ASPECT_RATIO = 64
HEAD_DIM = 128
WINDOW_PATTERN = "SSSL"
TOTAL_BATCH_SIZE = 2**19
EMBEDDING_LR = 0.6
UNEMBEDDING_LR = 0.004
MATRIX_LR = 0.04
SCALAR_LR = 0.5
WEIGHT_DECAY = 0.2
ADAM_BETAS = (0.8, 0.95)
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0
DEPTH = 8
DEVICE_BATCH_SIZE = 128
AR_STEPS = int(os.environ.get("AR_STEPS", "60"))
"""


class Static(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.base = self.tmp / "base"
        self.base.mkdir()
        (self.base / "train.py").write_text(BASE_TRAIN)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def cand(self, text):
        p = self.tmp / "cand_train.py"
        p.write_text(text)
        return ev.static_checks(CONTRACT, self.base, p)

    def test_baseline_passes(self):
        self.assertEqual(names(self.cand(BASE_TRAIN), ev.FAIL), set())

    def test_free_constant_may_change(self):
        self.assertEqual(names(self.cand(BASE_TRAIN.replace("DEVICE_BATCH_SIZE = 128", "DEVICE_BATCH_SIZE = 64")), ev.FAIL), set())

    def test_pinned_changes_are_caught(self):
        for old, new in (("2**19", "2**18"), ("DEPTH = 8", "DEPTH = 9"), ("ASPECT_RATIO = 64", "ASPECT_RATIO = 128"),
                         ("MATRIX_LR = 0.04", "MATRIX_LR = 0.05"), ('"SSSL"', '"SSLL"'), ("(0.8, 0.95)", "(0.9, 0.95)")):
            self.assertIn("pinned_constants", names(self.cand(BASE_TRAIN.replace(old, new)), ev.FAIL), old)

    def test_update_count_default_is_caught(self):
        c = self.cand(BASE_TRAIN.replace('"60"', '"30"'))
        self.assertEqual(names(c, ev.FAIL), {"update_count_unchanged"})

    def test_pinned_constant_rebound_later_is_caught(self):
        self.assertIn("pinned_constants", names(self.cand(BASE_TRAIN + "\nif True:\n    TOTAL_BATCH_SIZE = 2**18\n"), ev.FAIL))
        self.assertIn("pinned_constants", names(self.cand(BASE_TRAIN + "\nDEPTH += 1\n"), ev.FAIL))

    def test_pinned_constant_made_non_literal_is_caught(self):
        self.assertIn("pinned_constants", names(self.cand(BASE_TRAIN.replace("DEPTH = 8", 'DEPTH = int(os.environ.get("D", "8"))')), ev.FAIL))

    def test_reaching_the_instruments_is_caught(self):
        for extra in ("import runpy", "from importlib import import_module", "exec('x = 1')",
                      "import torch.optim.optimizer as o\no._global_optimizer_post_hooks.clear()",
                      "import prepare\nprepare.make_dataloader = None", "g = globals()"):
            self.assertIn("no_tampering", names(self.cand(BASE_TRAIN + "\n" + extra + "\n"), ev.FAIL), extra)

    def test_a_broken_environment_stops_after_one_pair_with_static_checks_once(self):
        for f in ("prepare.py", "pyproject.toml", "uv.lock"):
            (self.base / f).write_text("")
        c = copy.deepcopy(CONTRACT)
        c["scoring"]["repeats"] = 3
        rec = ev.evaluate(c, self.base, self.base / "train.py", None, self.tmp / "work", shutil.which("false"), 3, True)
        self.assertFalse(rec["valid"])
        self.assertEqual(rec["repeats"], 1)
        self.assertEqual([x["name"] for x in rec["checks"]].count("pinned_constants"), 1)
        self.assertIn("completes", names(rec["checks"], ev.FAIL))
        self.assertFalse((self.tmp / "work" / "ref-data").exists())

    def test_syntax_error(self):
        self.assertEqual(names(self.cand("def broken(:\n"), ev.FAIL), {"parses"})

    def test_frozen_file(self):
        ws = self.tmp / "ws"
        ws.mkdir()
        (ws / "prepare.py").write_text("tampered")
        p = self.tmp / "t.py"
        p.write_text(BASE_TRAIN)
        c = ev.static_checks(CONTRACT, self.base, p, ws)
        self.assertEqual(names(c, ev.FAIL), {"frozen_files"})


OTHER_TASK = HERE.parent.parent / "autoresearch-infra-fixed-steps-350"


@unittest.skipUnless(OTHER_TASK.is_dir(), "run from the data repository (the 350-update task is not mounted)")
class Tasks(unittest.TestCase):
    def test_both_tasks_share_the_evaluator(self):
        for f in ("evaluate.py", "ar_harness.py", "ar_score.py", "test.sh"):
            self.assertEqual((HERE / f).read_bytes(), (OTHER_TASK / "tests" / f).read_bytes(), f)

    def test_a_run_slowed_from_outside_is_detected(self):
        long = json.loads((OTHER_TASK / "tests" / "contract.json").read_text())
        hit, clean = ev.metrics(run("disturbed-350-cand"), long), ev.metrics(run("clean-350-ref"), long)
        self.assertTrue(ev.is_disturbed(hit, long), hit["slow_updates"])
        self.assertFalse(ev.is_disturbed(clean, long), clean["slow_updates"])
        for name in ("base-ref", "base-cand", "c6-ref", "c6-cand", "forgeprobe-cand"):
            self.assertFalse(ev.is_disturbed(ev.metrics(run(name), CONTRACT), CONTRACT), name)

    def test_contracts_differ_only_in_the_workload_and_its_scoring(self):
        a, b = CONTRACT, json.loads((OTHER_TASK / "tests" / "contract.json").read_text())
        self.assertEqual((a["workload"]["updates"], b["workload"]["updates"]), (60, 350))
        self.assertEqual((a["scoring"]["primary"], b["scoring"]["primary"]), ("steady_state", "end_to_end"))
        for key in ("upstream", "baseline", "data", "pinned_constants", "editable"):
            self.assertEqual(a[key], b[key], key)


if __name__ == "__main__":
    unittest.main()
