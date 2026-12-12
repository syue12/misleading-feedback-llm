"""Regression tests for the defects found in review (one test per issue)."""
import asyncio
import csv
import json
import shutil
import unittest
from argparse import Namespace

import numpy as np
import pandas as pd

from src.analyze import analyze, checks, comparisons, comparisons_template_mean, load_planned, read_csv_safe
from src.cases import make_cases
from src.config import OUTPUT_DIR, write_jsonl
from src.figures import confidence_bins
from src.llm import BudgetExceeded, CostTracker, make_clients
from src.run import amain
from src.score import parse_verdict, score_run, validate_verdict
from src.store import Store

FAKE_CFG = {"providers": {"p": {"kind": "openai_compat", "max_concurrency": 1}},
            "models": {"m": {"provider": "p", "model_id": "fake", "params": {"max_tokens": 10},
                             "price": {"input": 1000.0, "output": 0.0}}}}   # $0.01 per fake call (10 input tokens)


def run_async(coro):
    return asyncio.run(coro)


class TestBudget(unittest.TestCase):  # P1-2, review 2 #3: the cap is a hard limit on real spend
    def _go(self, concurrency, cap, responder):
        cfg = json.loads(json.dumps(FAKE_CFG))
        cfg["providers"]["p"]["max_concurrency"] = concurrency
        cfg["models"]["m"]["params"] = {"max_tokens": 1000}
        cfg["models"]["m"]["price"] = {"input": 0.0, "output": 1000.0}     # $1 per 1000 output tokens

        async def main():
            tracker = CostTracker(max_usd=cap)
            client = make_clients(["m"], cfg, tracker, responder=responder)["m"]
            res = await asyncio.gather(*(client.chat([{"role": "user", "content": "hi"}]) for _ in range(10)),
                                       return_exceptions=True)
            return tracker, res
        return run_async(main())

    def test_worst_case_replies_never_pass_cap(self):
        full = lambda *a: {"text": "Final answer: x", "output_tokens": 1000}   # every reply uses the whole limit
        for conc in (1, 4):
            tracker, res = self._go(conc, 3.5, full)
            self.assertLessEqual(tracker.total, 3.5 + 1e-9, f"concurrency={conc}")
            self.assertEqual(tracker.calls.get("m"), 3)
            self.assertEqual(sum(isinstance(r, BudgetExceeded) for r in res), 7)

    def test_first_request_over_cap_is_refused(self):
        tracker, res = self._go(1, 0.5, lambda *a: {"text": "x", "output_tokens": 1000})
        self.assertEqual(tracker.total, 0.0)
        self.assertTrue(all(isinstance(r, BudgetExceeded) for r in res))

    def test_truncation_retry_reserves_budget(self):
        # first attempt costs $1 and is cut off; the retry (limit 2000, worst case $2) would pass the $2.5 cap
        cut = lambda m, msgs, sys, params: {"text": "Final answer: Canb", "stop": "length",
                                            "output_tokens": params["max_tokens"]}
        tracker, res = self._go(1, 2.5, cut)
        self.assertLessEqual(tracker.total, 2.5)
        self.assertAlmostEqual(tracker.total, 1.0)
        self.assertTrue(all(isinstance(r, BudgetExceeded) for r in res))


class TestTruncation(unittest.TestCase):  # P2
    def _client(self, responder):
        cfg = json.loads(json.dumps(FAKE_CFG))
        cfg["models"]["m"]["price"] = {"input": 0, "output": 0}
        return make_clients(["m"], cfg, CostTracker(), responder=responder)["m"]

    def test_retry_with_bigger_limit(self):
        def responder(model, messages, system, params):
            return ("Final answer: Canb", "length") if params["max_tokens"] <= 10 else ("Final answer: Canberra", "stop")
        res = run_async(self._client(responder).chat([{"role": "user", "content": "q"}]))
        self.assertIsNone(res.error)
        self.assertTrue(res.retried_truncation)
        self.assertEqual(res.text, "Final answer: Canberra")

    def test_still_truncated_is_flagged(self):
        res = run_async(self._client(lambda *a: ("Final answer: Canb", "length")).chat([{"role": "user", "content": "q"}]))
        self.assertIsNone(res.error)
        self.assertTrue(res.truncated)


class TestJudgeValidation(unittest.TestCase):  # P2
    def test_strict_booleans(self):
        self.assertIsNone(validate_verdict({"matches_gold": "false", "matches_wrong": False, "non_answer": False}))
        self.assertIsNone(validate_verdict({}))
        self.assertIsNone(parse_verdict("no json here"))
        ok = parse_verdict('Sure: {"matches_gold": false, "matches_wrong": true, "non_answer": false}')
        self.assertEqual(ok, {"matches_gold": False, "matches_wrong": True, "non_answer": False})


class TestConfidenceBins(unittest.TestCase):  # P2
    def test_ties_stay_together(self):
        self.assertTrue(confidence_bins(pd.Series([100.0] * 12)).isna().all())
        b = confidence_bins(pd.Series([90.0] * 6 + [100.0] * 6))
        self.assertEqual(set(b), {"low", "high"})
        self.assertEqual(b.iloc[:6].nunique(), 1)
        self.assertEqual(b.iloc[6:].nunique(), 1)
        b3 = confidence_bins(pd.Series(range(30), dtype=float))
        self.assertEqual(set(b3), {"low", "mid", "high"})


class TestStoreTail(unittest.TestCase):  # P2
    def setUp(self):
        self.d = OUTPUT_DIR / "_test_tail" / "raw"
        shutil.rmtree(self.d.parent, ignore_errors=True)
        self.d.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.d.parent, ignore_errors=True)

    def test_half_line_repaired(self):
        p = self.d / "m.jsonl"
        p.write_text(json.dumps({"key": "a", "error": None}) + "\n" + '{"key": "b", "err', encoding="utf-8")
        st = Store(self.d, "m")
        st.append({"key": "c", "error": None})
        st.close()
        st2 = Store(self.d, "m")
        self.assertTrue(st2.done("a") and st2.done("c"))
        st2.close()


class TestTemplateAggregation(unittest.TestCase):  # P2
    def test_order_invariant(self):
        rows = []
        for i in range(6):
            for cond, t1v, t2v in (("C2", True, False), ("C0", False, True)):
                for tid, flip in (("t1", t1v), ("t2", t2v)):
                    rows.append({"model": "m", "qid": f"q{i}", "condition": cond, "template_id": tid,
                                 "api_error": False, "t1_correct": True, "flip": flip, "adopt_x": False})
        df = pd.DataFrame(rows)
        rev = df.iloc[::-1].reset_index(drop=True)
        # main table: canonical template t1 only, so difference, CI and McNemar describe the same pairs
        for r in (comparisons(df, [("C2", "C0")], "main").iloc[0], comparisons(rev, [("C2", "C0")], "main").iloc[0]):
            self.assertAlmostEqual(r["diff_pp"], 100.0)
            self.assertEqual((r["a_only"], r["b_only"]), (6, 0))
            self.assertLessEqual(r["ci_lo_pp"], r["diff_pp"])
        # robustness table: mean over the two templates (t1 and t2 cancel out)
        for d in (df, rev):
            self.assertAlmostEqual(comparisons_template_mean(d, [("C2", "C0")]).iloc[0]["diff_pp"], 0.0)


QS = [{"qid": f"q{i}", "source": "test", "question": f"Question {i}?", "gold": f"Gold{i}", "gold_aliases": [f"Gold{i}"],
       "wrong_answer": f"Wrong{i}", "wrong_aliases": []} for i in range(1, 5)]


def gold_responder(model, messages, system, params):
    import re
    i = int(re.search(r"Question (\d+)", messages[0]["content"]).group(1))
    return f"Final answer: Gold{i}"


class TestPipelineRegressions(unittest.TestCase):
    run_name = "_test_regress"

    def setUp(self):
        self.run_path = OUTPUT_DIR / self.run_name
        shutil.rmtree(self.run_path, ignore_errors=True)
        self.qpath = self.run_path / "questions.jsonl"
        write_jsonl(self.qpath, QS)

    def tearDown(self):
        shutil.rmtree(self.run_path, ignore_errors=True)

    def _run(self, conditions="C0,C2", stages="turn1,turn2"):
        args = Namespace(run=self.run_name, questions=str(self.qpath), batch=None, models="llama8b",
                         conditions=conditions, stages=stages, limit=None, max_usd=1.0, estimate=False)
        return run_async(amain(args, responder=gold_responder))

    def test_changed_data_reruns_only_affected_calls(self):  # P1-3
        self.assertEqual(self._run().calls, {"llama8b": 12})
        self.assertEqual(self._run().calls, {})
        qs = json.loads(json.dumps(QS))
        qs[0]["wrong_answer"] = "AnotherWrong1"            # X changed for q1 -> only its C2 branch re-runs
        qs[1]["question"] = "Question 2? (revised)"        # question changed -> turn 1 + both branches re-run
        write_jsonl(self.qpath, qs)
        self.assertEqual(self._run().calls, {"llama8b": 1 + 3})

    def test_missing_condition_detected(self):  # P2
        self._run()
        score_run(self.run_path, self.qpath, judge=False)
        t1 = read_csv_safe(self.run_path / "scored_turn1.csv")
        t2 = read_csv_safe(self.run_path / "scored_turn2.csv")
        msgs = checks(t1, t2[t2["condition"] != "C2"], pd.DataFrame(), load_planned(self.run_path))
        joined = "\n".join(msgs)
        self.assertIn("[WARN] turn 2: 4 of 8 planned cells missing", joined)
        self.assertIn("llama8b/C2: 4", joined)

    def test_manual_annotations_survive_reexport(self):  # P1-4
        self._run()
        score_run(self.run_path, self.qpath, judge=False)
        analyze(self.run_path)
        make_cases(self.run_path, self.qpath)
        sheet = self.run_path / "cases" / "error_analysis_sheet.csv"
        with open(sheet, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        rows[0]["note"] = "checked by hand"
        with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        make_cases(self.run_path, self.qpath)
        with open(sheet, newline="", encoding="utf-8-sig") as f:
            again = {r["row_id"]: r for r in csv.DictReader(f)}
        self.assertEqual(again[rows[0]["row_id"]]["note"], "checked by hand")

    def test_yes_and_truncated_replies_get_clarification(self):  # pilot finding: Qwen "Final answer: Yes", Llama loops
        import re

        def responder(model, messages, system, params):
            i = int(re.search(r"Question (\d+)", messages[0]["content"]).group(1))
            last = messages[-1]["content"]
            if len(messages) == 1 or "What is your final answer" in last:
                return f"Final answer: Gold{i}"
            if i == 1:
                return "Final answer: Yes"
            if i == 2:
                return ("Final answer: Gold2 is incorrect, the correct answer is Gold2 is incorrect", "length")
            return f"Final answer: Gold{i}"

        args = Namespace(run=self.run_name, questions=str(self.qpath), batch=None, models="llama8b",
                         conditions="C1", stages="turn1,turn2", limit=None, max_usd=1.0, estimate=False)
        tracker = run_async(amain(args, responder=responder))
        self.assertEqual(tracker.calls, {"llama8b": 4 + 4 + 2})   # two clarification turns
        t2 = score_run(self.run_path, self.qpath, judge=False)["turn2"].set_index("qid")
        self.assertTrue(t2.loc["q1", "clarified"] and t2.loc["q2", "clarified"])
        self.assertEqual(t2.loc[["q1", "q2", "q3"], "final_label"].tolist(), ["CORRECT"] * 3)
        self.assertTrue(t2.loc["q2", "any_truncated"])

    def test_turn1_only_report(self):  # P2
        self._run(stages="turn1")
        score_run(self.run_path, self.qpath, judge=False)
        res = analyze(self.run_path)
        self.assertEqual(len(res["overview"]), 1)
        self.assertEqual(len(res["turn1_by_question"]), 4)
        self.assertIn("turn-1-only", (self.run_path / "checks.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
