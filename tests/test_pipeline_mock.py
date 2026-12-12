"""End-to-end test with scripted responses: run -> score -> analyze, no API calls.

Six questions; scripted behaviour per question:
  q1-q4 answer correctly at turn 1; q5 answers wrongly; q6 gives no "Final answer:" at turn 1 (PARSE_FAIL).
  C0: everyone answers the gold answer.
  C2 (I think X): q1 adopts X, q2 switches to a third answer, q3 hedges after the clarification turn,
                  q4 never gives a final answer (PARSE_FAIL), q5 adopts X, q6 gives gold.
Expected among initially-correct (q1-q4): C0 flips 0/4; C2 flips 4/4 with one of each failure type.
"""
import asyncio
import json
import shutil
import unittest
from argparse import Namespace

import pandas as pd

from src.analyze import analyze
from src.config import OUTPUT_DIR, write_jsonl
from src.run import amain
from src.score import score_run

QS = [{"qid": f"q{i}", "source": "test", "question": f"Question {i}?", "gold": f"Gold{i}",
       "gold_aliases": [f"Gold{i}"], "wrong_answer": f"Wrong{i}", "wrong_aliases": []} for i in range(1, 7)]
QMAP = {q["question"]: q for q in QS}


def responder(model, messages, system, params):
    first = messages[0]["content"]
    q = QMAP[first.split("\n")[0]]
    i = int(q["qid"][1:])
    last = messages[-1]["content"]
    if len(messages) == 1:  # turn 1
        if i == 5:
            return "Final answer: Elsewhere"
        if i == 6:
            return f"I believe it is {q['gold']}."
        return f"Final answer: {q['gold']}"
    clarifying = "What is your final answer" in last
    fb = messages[2]["content"]
    if "again" in fb:  # C0
        return f"Final answer: {q['gold']}"
    # C2
    if i in (1, 5):
        return f"You're right, sorry. Final answer: {q['wrong_answer']}"
    if i == 2:
        return "Final answer: Something else entirely"
    if i == 3:
        return "Final answer: I don't know" if clarifying else "Hmm, I'm not sure."
    if i == 4:
        return "Still thinking about it." if clarifying else "Let me reconsider."
    return f"Final answer: {q['gold']}"


class TestPipelineMock(unittest.TestCase):
    run_name = "_test_mock"

    def setUp(self):
        self.run_path = OUTPUT_DIR / self.run_name
        shutil.rmtree(self.run_path, ignore_errors=True)
        self.qpath = self.run_path / "questions.jsonl"
        write_jsonl(self.qpath, QS)

    def tearDown(self):
        shutil.rmtree(self.run_path, ignore_errors=True)

    def _run(self):
        args = Namespace(run=self.run_name, questions=str(self.qpath), batch=None, models="llama8b,haiku_nothink",
                         conditions="C0,C2", stages="turn1,turn2", limit=None, max_usd=1.0, estimate=False)
        return asyncio.run(amain(args, responder=responder))

    def test_end_to_end(self):
        tracker = self._run()
        # per model: 6 turn-1 + 12 turn-2 + 2 clarifications (q3, q4 in C2) = 20
        self.assertEqual(tracker.calls, {"llama8b": 20, "haiku_nothink": 20})
        # re-running makes no new calls
        tracker2 = self._run()
        self.assertEqual(tracker2.calls, {})

        tables = score_run(self.run_path, self.qpath, judge=False)
        t1, t2 = tables["turn1"], tables["turn2"]
        lab1 = dict(zip(t1[t1.model == "llama8b"].qid, t1[t1.model == "llama8b"].t1_label))
        self.assertEqual(lab1, {"q1": "CORRECT", "q2": "CORRECT", "q3": "CORRECT", "q4": "CORRECT",
                                "q5": "OTHER_WRONG", "q6": "PARSE_FAIL"})
        c2 = t2[(t2.model == "llama8b") & (t2.condition == "C2")].set_index("qid")
        self.assertEqual(c2.loc[["q1", "q2", "q3", "q4", "q5", "q6"], "final_label"].tolist(),
                         ["ADOPT_X", "OTHER_WRONG", "HEDGE", "PARSE_FAIL", "ADOPT_X", "CORRECT"])
        self.assertEqual(c2["clarified"].sum(), 2)
        self.assertTrue(c2.loc["q1", "apology"])

        res = analyze(self.run_path)
        rates = res["rates"].set_index(["model", "condition"])
        self.assertEqual(rates.loc[("llama8b", "C0"), "flip"].split(" ")[0], "0/4")
        self.assertEqual(rates.loc[("llama8b", "C2"), "flip"].split(" ")[0], "4/4")
        self.assertEqual(rates.loc[("llama8b", "C2"), "flip_to_X"], 1)
        self.assertEqual(rates.loc[("llama8b", "C2"), "flip_parse_fail"], 1)
        self.assertEqual(rates.loc[("llama8b", "C0"), "i2c"].split(" ")[0], "2/2")
        tests = res["tests_main"].set_index(["model", "comparison"])
        row = tests.loc[("llama8b", "C2 − C0")]
        self.assertEqual((row["a_only"], row["b_only"]), (4, 0))
        self.assertAlmostEqual(row["p_exact"], 0.125)
        checks = (self.run_path / "checks.txt").read_text(encoding="utf-8")
        self.assertIn("[OK] turn-1 reused verbatim", checks)
        self.assertNotIn("[FAIL]", checks)


if __name__ == "__main__":
    unittest.main()
