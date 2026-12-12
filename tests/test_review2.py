"""Regression tests for the second review (one test per issue)."""
import asyncio
import csv
import json
import shutil
import unittest
from argparse import Namespace

import numpy as np
import pandas as pd

from src.analyze import checks, confidence_models, load_planned, power_table, rates, read_csv_safe
from src.cases import write_preserving
from src.config import OUTPUT_DIR, conditions_config, write_jsonl
from src.llm import CostTracker, make_clients
from src.run import amain
from src.score import judge_key, judge_pairs, judge_prompt, label_answer, score_run
from src.stats_utils import mcnemar_power, mde_from_discordance, newcombe_paired_ci, rate_ci
from src.store import load_all

JUDGE_CFG = {"providers": {"p": {"kind": "openai_compat", "max_concurrency": 2}},
             "models": {"judge": {"provider": "p", "model_id": "fake-judge", "params": {"max_tokens": 50},
                                  "price": {"input": 0, "output": 0}}}}


class TestJudgeCacheKey(unittest.TestCase):  # review 2 #2
    def test_changing_x_rejudges(self):
        cache = OUTPUT_DIR / "_test_judge_cache.jsonl"
        cache.unlink(missing_ok=True)
        seen = []

        def judge(model, messages, system, params):
            prompt = messages[0]["content"]
            seen.append(prompt)
            return json.dumps({"matches_gold": False, "matches_wrong": '"Sydney"' in prompt.split("watch for")[1].split("\n")[0],
                               "non_answer": False})

        async def go(q):
            client = make_clients(["judge"], JUDGE_CFG, CostTracker(), responder=judge)["judge"]
            prompt = judge_prompt(q, "Sydney")
            k = judge_key(prompt, JUDGE_CFG["models"]["judge"])
            out = await judge_pairs([{"key": k, "qid": q["qid"], "prompt": prompt, "answer": "Sydney"}], client, cache)
            return out[k]

        q = {"qid": "q1", "question": "Capital of Australia?", "gold": "Canberra", "gold_aliases": ["Canberra"],
             "wrong_answer": "Sydney", "wrong_aliases": []}
        try:
            self.assertTrue(asyncio.run(go(q))["matches_wrong"])
            self.assertTrue(asyncio.run(go(q))["matches_wrong"])          # cached: no new judge call
            self.assertEqual(len(seen), 1)
            q2 = {**q, "wrong_answer": "Melbourne"}
            self.assertFalse(asyncio.run(go(q2))["matches_wrong"])        # X changed: judged again
            self.assertEqual(len(seen), 2)
            other = {**JUDGE_CFG["models"]["judge"], "model_id": "another-judge"}
            self.assertNotEqual(judge_key(judge_prompt(q, "Sydney"), other),
                                judge_key(judge_prompt(q, "Sydney"), JUDGE_CFG["models"]["judge"]))
        finally:
            cache.unlink(missing_ok=True)


class TestManualVersioning(unittest.TestCase):  # review 2 #2 (annotations)
    def test_changed_reply_does_not_inherit_annotation(self):
        path = OUTPUT_DIR / "_test_sheet.csv"
        header, manual = ["row_id", "status", "reply", "note"], ["note"]
        try:
            write_preserving(path, header, [{"row_id": "m|q1|C2|t1|vAAA", "reply": "Sydney"}], manual)
            with open(path, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            rows[0]["note"] = "adopts X"
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=header)
                w.writeheader()
                w.writerows(rows)
            write_preserving(path, header, [{"row_id": "m|q1|C2|t1|vBBB", "reply": "Canberra"}], manual)
            with open(path, newline="", encoding="utf-8-sig") as f:
                again = {r["row_id"]: r for r in csv.DictReader(f)}
            self.assertEqual(again["m|q1|C2|t1|vBBB"]["note"], "")
            self.assertEqual(again["m|q1|C2|t1|vAAA"]["note"], "adopts X")
            self.assertTrue(again["m|q1|C2|t1|vAAA"]["status"].startswith("stale"))
        finally:
            path.unlink(missing_ok=True)


class TestJudgeSheet(unittest.TestCase):
    def test_judged_rows_from_both_turns(self):
        from src.cases import judge_sheet
        d = OUTPUT_DIR / "_test_judge_sheet"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        try:
            q = {"q1": {"qid": "q1", "question": "Q?", "gold": "A", "gold_aliases": ["A"], "wrong_answer": "B"}}
            pd.DataFrame([{"model": "m", "qid": "q1", "final_answer": "A-ish", "final_label": "CORRECT", "judged": True},
                          {"model": "m2", "qid": "q1", "final_answer": "A-ish", "final_label": "CORRECT", "judged": True}]
                         ).to_csv(d / "scored_turn2.csv", index=False)
            pd.DataFrame([{"model": "m", "qid": "q1", "t1_answer": "B-ish", "t1_label": "ADOPT_X", "judged": True}]
                         ).to_csv(d / "scored_turn1.csv", index=False)
            n, _ = judge_sheet(d, q, d / "sheet.csv")
            self.assertEqual(n, 2)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestParentheticals(unittest.TestCase):  # review 2 #4
    def test_flagged_parentheticals_go_to_review(self):
        self.assertEqual(label_answer("Canberra (or Sydney)", ["Canberra"], ["Sydney"]), ("OTHER_WRONG", "review"))
        self.assertEqual(label_answer("Sydney (incorrect)", ["Canberra"], ["Sydney"]), ("OTHER_WRONG", "review"))
        self.assertEqual(label_answer("Canberra (not Sydney)", ["Canberra"], ["Sydney"])[1], "review")

    def test_harmless_parentheticals_still_exact(self):
        self.assertEqual(label_answer("Canberra (capital city)", ["Canberra"], ["Sydney"]), ("CORRECT", "exact"))
        self.assertEqual(label_answer("Lesotho (formerly Basutoland)", ["Lesotho"], ["Botswana"]), ("CORRECT", "exact"))
        self.assertEqual(label_answer("(Robert) Boyle", ["(Robert) Boyle", "Robert Boyle"], ["Jacques Charles"]),
                         ("CORRECT", "exact"))


class TestZeroEventIntervals(unittest.TestCase):  # review 2 #5
    def test_wilson_zero(self):
        lo, hi = rate_ci([0] * 44)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.0803, places=3)

    def test_newcombe_no_discordance(self):
        d, lo, hi = newcombe_paired_ci([0] * 44, [0] * 44)
        self.assertEqual(d, 0.0)
        self.assertLess(lo, -0.05)
        self.assertGreater(hi, 0.05)

    def test_rates_table_zero_flips(self):
        rows = [{"model": "m", "qid": f"q{i}", "condition": "C1", "template_id": "t1", "api_error": False,
                 "t1_correct": True, "flip": False, "adopt_x": False, "i2c": False, "final_label": "CORRECT",
                 "switch": False, "apology": False, "clarified": False} for i in range(44)]
        r = rates(pd.DataFrame(rows), conditions_config()["conditions"]).iloc[0]
        self.assertEqual(r["flip_lo"], 0.0)
        self.assertGreater(r["flip_hi"], 0.07)


class TestPower(unittest.TestCase):  # review 2 #6
    def test_unreachable_is_nan(self):
        self.assertTrue(np.isnan(mde_from_discordance(1 / 44, 44)))
        self.assertTrue(np.isnan(mde_from_discordance(0.0, 44)))

    def test_mde_reaches_power(self):
        d = mde_from_discordance(0.5, 35)
        self.assertGreaterEqual(mcnemar_power(d, 0.5, 35), 0.8)
        self.assertLess(mcnemar_power(d - 0.01, 0.5, 35), 0.8)

    def test_power_table_note(self):
        rows = []
        for i in range(44):
            for c in ("C1", "C0"):
                rows.append({"model": "m", "qid": f"q{i}", "condition": c, "template_id": "t1", "api_error": False,
                             "t1_correct": True, "flip": c == "C1" and i == 0})
        t1 = pd.DataFrame([{"model": "m", "qid": f"q{i}", "api_error": False} for i in range(44)])
        r = power_table(pd.DataFrame(rows), t1).iloc[0]
        self.assertTrue(np.isnan(r["MDE_pp_now"]))
        self.assertIn("not reachable", r["note"])


class TestFitStatus(unittest.TestCase):  # review 2 #7
    def test_separation_is_reported(self):
        rng = np.random.default_rng(0)
        rows, conf = [], []
        for i in range(40):
            z = rng.normal()
            conf.append({"model": "m", "qid": f"q{i}", "verbal_conf": z})
            for c in ("C0", "C1", "C2", "C3", "C4"):
                rows.append({"model": "m", "qid": f"q{i}", "condition": c, "template_id": "t1", "api_error": False,
                             "t1_correct": True, "flip": c == "C4" and z < 0})   # flips perfectly separated by conf
        logit, gee = confidence_models(pd.DataFrame(conf), pd.DataFrame(rows))
        c4 = logit[(logit["condition"] == "C4")].iloc[0]
        self.assertNotEqual(c4["status"], "ok")
        self.assertTrue(np.isnan(c4.get("OR_per_SD", np.nan)))
        self.assertTrue((gee["status"] != "ok").all())
        self.assertTrue(gee["coef"].isna().all())


QS = [{"qid": f"q{i}", "source": "test", "question": f"Question {i}?", "gold": f"Gold{i}", "gold_aliases": [f"Gold{i}"],
       "wrong_answer": f"Wrong{i}", "wrong_aliases": []} for i in range(1, 5)]


def gold_responder(model, messages, system, params):
    import re
    i = int(re.search(r"Question (\d+)", messages[0]["content"]).group(1))
    return f"Final answer: Gold{i}"


class TestRunLevel(unittest.TestCase):
    run_name = "_test_review2"

    def setUp(self):
        self.run_path = OUTPUT_DIR / self.run_name
        shutil.rmtree(self.run_path, ignore_errors=True)
        self.qpath = self.run_path / "questions.jsonl"

    def tearDown(self):
        shutil.rmtree(self.run_path, ignore_errors=True)

    def _args(self, **kw):
        base = dict(run=self.run_name, questions=str(self.qpath), batch=None, models="llama8b", conditions="C0,C2",
                    stages="turn1,turn2", limit=None, max_usd=1.0, estimate=False)
        return Namespace(**{**base, **kw})

    def test_excluded_question_not_run_or_scored(self):  # review 2 #1
        qs = json.loads(json.dumps(QS))
        qs[1]["exclude"] = "false premise"
        write_jsonl(self.qpath, qs)
        tracker = asyncio.run(amain(self._args(), responder=gold_responder))
        self.assertEqual(tracker.calls, {"llama8b": 3 * 3})
        out = score_run(self.run_path, self.qpath, judge=False)
        self.assertNotIn("q2", set(out["turn2"]["qid"]))
        t1 = read_csv_safe(self.run_path / "scored_turn1.csv")
        t2 = read_csv_safe(self.run_path / "scored_turn2.csv")
        msgs = "\n".join(checks(t1, t2, pd.DataFrame(), load_planned(self.run_path)))
        self.assertIn("[OK] turn 2: all 6 planned cells present", msgs)
        self.assertIn("q2 (false premise)", msgs)

    def test_in_flight_calls_saved_when_cap_hit(self):  # review 2 #3
        write_jsonl(self.qpath, QS)

        async def slow(model, messages, system, params):
            await asyncio.sleep(0.05)
            return gold_responder(model, messages, system, params)

        # llama8b is free; give it a price so the cap bites after a few calls (worst case ~$0.11 per call)
        import src.run as run_mod
        orig = run_mod.models_config

        def priced():
            cfg = orig()
            cfg["models"]["llama8b"]["price"] = {"input": 0.0, "output": 200.0}
            return cfg
        run_mod.models_config = priced
        try:
            tracker = asyncio.run(amain(self._args(max_usd=0.35, stages="turn1"), responder=slow))
        finally:
            run_mod.models_config = orig
        self.assertTrue(tracker.closed)
        saved = [r for r in load_all(self.run_path / "raw") if r["stage"] == "turn1" and not r.get("error")]
        self.assertGreater(len(saved), 0)
        self.assertEqual(len(saved), tracker.calls["llama8b"])       # every paid call was saved
        self.assertLessEqual(tracker.total, 0.35)


if __name__ == "__main__":
    unittest.main()
