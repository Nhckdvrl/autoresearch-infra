"""Unit tests for evaluate.py. Standard library only; run: python3 -m unittest -v test_evaluate

The dynamic tests use the real probe logs and train.py summaries of the baseline, c4 and c6 on one A100
(PenguinHarness#1551 gist, see make_fixtures.py), then change one thing at a time to see which check
catches it. The static tests use a small synthetic train.py with the pinned constants.
"""
import copy
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import evaluate as ev

HERE = Path(__file__).resolve().parent
CONTRACT = json.loads((HERE / "contract.json").read_text())
FIX = HERE / "fixtures"


def run(name):
    return ev.load_run(FIX / name)


def names(checks, status):
    return {c["name"] for c in checks if c["status"] == status}


class Dynamic(unittest.TestCase):
    def setUp(self):
        self.ref, self.cand = run("g1-base"), run("g1-c6")
        self.rd, self.cd = run("data-base"), run("data-c6")

    def checks(self, cand=None, ref=None, data=True):
        return ev.dynamic_checks(CONTRACT, ref or self.ref, cand or self.cand,
                                 self.rd if data else None, self.cd if data else None)

    def test_real_candidate_passes_every_check(self):
        c = self.checks()
        self.assertEqual(names(c, ev.FAIL), set(), c)
        self.assertEqual(len(c), 10)

    def test_real_numbers_match_the_paired_statistics_of_1551(self):
        rec = ev.score(CONTRACT, [{"ref": self.ref, "cand": self.cand, "checks": self.checks()}])
        self.assertTrue(rec["valid"])
        # paired-stats-output.txt, group 1: c6 vs baseline mean step speed-up 1.0108
        self.assertAlmostEqual(rec["speedup_steady_state"], 1.0108, places=3)
        # steady state is faster, end to end (91.8 s vs 118.7 s) is slower: compilation is not amortised in 60 updates
        self.assertAlmostEqual(rec["speedup_end_to_end"], 91.8 / 118.7, places=3)
        self.assertLess(rec["speedup_end_to_end"], 1.0)
        self.assertTrue(rec["candidate"]["startup_overhead_s"] > rec["baseline"]["startup_overhead_s"] + 15)
        self.assertGreater(rec["reward"], 0.5)
        # the noise margin is 0.9 % (contract.json): 1.0108 clears it
        self.assertTrue(rec["faster_than_noise"])

    def mutate(self, fn):
        c = copy.deepcopy(self.cand)
        fn(c)
        return c

    def test_loss_outside_tolerance(self):
        def f(c):
            for s in range(21, 61):
                c["steps"][s]["loss"] *= 1.05
        self.assertIn("loss_within_tolerance", names(self.checks(self.mutate(f)), ev.FAIL))

    def test_changed_learning_rate(self):
        self.assertIn("same_schedule", names(self.checks(self.mutate(lambda c: c["steps"][30].update(lr=c["steps"][30]["lr"] * 1.01))), ev.FAIL))

    def test_missing_update(self):
        c = self.mutate(lambda c: c["steps"].pop(60))
        self.assertEqual(names(self.checks(c), ev.FAIL), {"completes"})

    def test_nonzero_exit(self):
        self.assertIn("completes", names(self.checks(self.mutate(lambda c: c.update(exit=1))), ev.FAIL))

    def test_other_global_batch(self):
        self.assertIn("same_workload", names(self.checks(self.mutate(lambda c: [c["steps"][s].update(tokens=2 ** 18) for s in c["steps"]])), ev.FAIL))

    def test_optimizer_step_counter(self):
        self.assertIn("optimizer_steps", names(self.checks(self.mutate(lambda c: c["steps"][10].update(optim_step=9))), ev.FAIL))

    def test_other_model(self):
        self.assertIn("same_model", names(self.checks(self.mutate(lambda c: c["model"].update(trainable_params=1))), ev.FAIL))

    def test_other_data(self):
        cd = copy.deepcopy(self.cd)
        cd["steps"][7]["data"] = "0" * 16
        c = ev.dynamic_checks(CONTRACT, self.ref, self.cand, self.rd, cd)
        self.assertEqual(names(c, ev.FAIL), {"same_data"})

    def test_data_check_skipped_is_unchecked_not_passed(self):
        self.assertEqual(names(self.checks(data=False), ev.UNCHECKED), {"same_data"})

    def test_val_bpb_outside_tolerance(self):
        self.assertIn("val_bpb_within_tolerance", names(self.checks(self.mutate(lambda c: c["summary"].update(val_bpb=c["summary"]["val_bpb"] + 0.02))), ev.FAIL))

    def test_nan_loss(self):
        self.assertIn("no_errors", names(self.checks(self.mutate(lambda c: c["steps"][40].update(loss=float("nan")))), ev.FAIL))

    def test_probe_clock_outside_process_lifetime(self):
        def f(c):
            c["t_end"] = c["steps"][59]["t"]  # the process "ended" before its last update
        self.assertIn("timing_consistent", names(self.checks(self.mutate(f)), ev.FAIL))

    def test_probe_clock_not_monotonic(self):
        def f(c):
            c["steps"][35]["t"] = c["steps"][33]["t"]
        self.assertIn("timing_consistent", names(self.checks(self.mutate(f)), ev.FAIL))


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
        ref, cand = run("g1-base"), run("g1-c6")
        cand["steps"][50]["lr"] *= 2
        rec = ev.score(CONTRACT, [{"ref": ref, "cand": cand, "checks": ev.dynamic_checks(CONTRACT, ref, cand)}])
        self.assertFalse(rec["valid"])
        self.assertEqual(rec["reward"], 0.0)

    def test_baseline_against_itself_is_half(self):
        ref = run("g1-base")
        rec = ev.score(CONTRACT, [{"ref": ref, "cand": ref, "checks": ev.dynamic_checks(CONTRACT, ref, ref)}])
        self.assertTrue(rec["valid"])
        self.assertAlmostEqual(rec["reward"], 0.5)
        self.assertAlmostEqual(rec["speedup_steady_state"], 1.0)

    def test_primary_metric_switch(self):
        c = copy.deepcopy(CONTRACT)
        c["scoring"]["primary"] = "end_to_end"
        ref, cand = run("g1-base"), run("g1-c6")
        rec = ev.score(c, [{"ref": ref, "cand": cand, "checks": ev.dynamic_checks(c, ref, cand)}])
        self.assertTrue(rec["valid"])
        self.assertLess(rec["reward"], 0.5)  # the same candidate is slower end to end

    def test_startup_overhead_limit(self):
        c = copy.deepcopy(CONTRACT)
        c["scoring"]["max_startup_overhead_s"] = 30
        ref, cand = run("g1-base"), run("g1-c6")
        rec = ev.score(c, [{"ref": ref, "cand": cand, "checks": ev.dynamic_checks(c, ref, cand)}])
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


if __name__ == "__main__":
    unittest.main()
