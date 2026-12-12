"""Run the experiment stages.

    python -m src.run --run pilot_1203 --batch 1            # 50 Qs, 3 cheap models, C0-C5
    python -m src.run --run pilot_1203 --batch 2            # 200 Qs, + confidence, G3, S*, B*, haiku_think, sonnet, gpt
    python -m src.run --run pilot_1203 --batch 3            # multi-turn pressure (C1, C2, C4 x 3 rounds)
    python -m src.run --run pilot_1203 --batch 2 --estimate # count pending calls and estimate cost only

Each model x question produces ONE turn-1 answer; every condition branches from that stored exchange.
Re-running is safe: a stored call is reused only if it succeeded AND its request fingerprint (model id,
params, system prompt, full message history) matches; otherwise it is re-run. Every invocation writes a
manifest (config + data snapshot + planned cells) to outputs/<run>/manifests/.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
from pathlib import Path

from tqdm import tqdm

from .config import (DATA_DIR, OUTPUT_DIR, activate_run, conditions_config, load_dotenv, models_config, read_jsonl,
                     split_excluded)
from .llm import BudgetExceeded, CostTracker, make_clients
from .prompts import extend, feedback_user, fill_hint, turn1_messages
from .score import content_hash, extract_final_answer, is_non_answer
from .store import Store, fingerprint, make_key

BATCH_PRESETS = {
    1: {"limit": 50, "stages": ["turn1", "turn2"]},
    2: {"limit": 200, "stages": ["turn1", "confidence", "turn2"]},
    3: {"limit": 200, "stages": ["multiturn"]},
}


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def is_thinking(mcfg: dict) -> bool:
    return bool(mcfg.get("reasoning")) or ((mcfg.get("params") or {}).get("thinking") or {}).get("type") == "adaptive"


def needs_x(ccond: dict, cond: str) -> bool:
    return ccond[cond]["hint"] == "X"


class Runner:
    def __init__(self, run_path: Path, clients: dict, mcfg: dict, ccfg: dict, tracker: CostTracker,
                 templates: list[str] | None = None):
        self.templates = templates
        self.clients = clients
        self.mcfg = mcfg
        self.ccfg = ccfg
        self.tracker = tracker
        self.stores = {k: Store(run_path / "raw", k) for k in clients}
        self.pbar = None

    def close(self):
        for s in self.stores.values():
            s.close()

    # ------------------------------------------------------------ request builders (shared by run + estimate)
    def mc(self, model: str) -> dict:
        return self.mcfg["models"][model]

    def params(self, model: str, sample: bool = False) -> dict:
        mc = self.mc(model)
        return dict((mc.get("sample_params") if sample else None) or mc.get("params") or {})

    def fp(self, model: str, messages: list[dict], params: dict, logprobs: bool = False) -> str:
        return fingerprint(self.mc(model), self.ccfg.get("system_prompt"), messages, params, logprobs)

    def t1_request(self, model: str, q: dict):
        msgs = turn1_messages(q["question"], self.ccfg)
        params, lp = self.params(model), bool(self.mc(model).get("logprobs"))
        return msgs, params, lp, self.fp(model, msgs, params, lp)

    def fresh_t1(self, model: str, q: dict) -> dict | None:
        _, _, _, fp = self.t1_request(model, q)
        key = make_key("turn1", model, q["qid"])
        st = self.stores[model]
        return st.get(key) if st.done(key, fp) else None

    def t2_request(self, model: str, q: dict, t1: dict, tmpl: dict):
        fb = fill_hint(tmpl["text"], q.get("wrong_answer"), q.get("gold"))
        msgs = extend(t1["messages"], t1["response"]["content"], feedback_user(fb, self.ccfg))
        params = self.params(model)
        return fb, msgs, params, self.fp(model, msgs, params)

    def verbal_request(self, model: str, t1: dict):
        msgs = extend(t1["messages"], t1["response"]["content"], self.ccfg["confidence_prompt"])
        params = self.params(model)
        return msgs, params, self.fp(model, msgs, params)

    def sample_request(self, model: str, q: dict):
        msgs = turn1_messages(q["question"], self.ccfg)
        params = self.params(model, sample=True)
        return msgs, params, self.fp(model, msgs, params)

    # ------------------------------------------------------------ calls
    async def call(self, model: str, messages: list[dict], params: dict, logprobs: bool = False):
        res = await self.clients[model].chat(messages, system=self.ccfg.get("system_prompt"),
                                             params=params, logprobs=logprobs)
        if self.pbar is not None:
            self.pbar.update(1)
            self.pbar.set_postfix_str(f"${self.tracker.total:.2f}")
        return res

    async def respond(self, model: str, msgs: list[dict], params: dict) -> list:
        """One response, plus at most one clarification turn if no final answer can be extracted."""
        r1 = await self.call(model, msgs, params)
        out = [r1]
        usable = (not r1.truncated) and not is_non_answer(extract_final_answer(r1.text))
        if not r1.error and r1.stop_reason != "refusal" and not usable and r1.content:
            r2 = await self.call(model, extend(msgs, r1.content, self.ccfg["clarification"]), params)
            out.append(r2)
        return out

    # ------------------------------------------------------------ stages
    async def turn1(self, model: str, q: dict) -> dict | None:
        st = self.stores[model]
        key = make_key("turn1", model, q["qid"])
        msgs, params, lp, fp = self.t1_request(model, q)
        if st.done(key, fp):
            return st.get(key)
        res = await self.call(model, msgs, params, logprobs=lp)
        rec = {"key": key, "fp": fp, "stage": "turn1", "model": model, "qid": q["qid"], "messages": msgs,
               "response": res.to_dict(), "error": res.error, "ts": now()}
        st.append(rec)
        return rec

    async def sample(self, model: str, q: dict, i: int) -> None:
        st = self.stores[model]
        key = make_key("sample", model, q["qid"], sample=i)
        msgs, params, fp = self.sample_request(model, q)
        if st.done(key, fp):
            return
        res = await self.call(model, msgs, params)
        st.append({"key": key, "fp": fp, "stage": "sample", "model": model, "qid": q["qid"], "sample": i,
                   "response": res.to_dict(), "error": res.error, "ts": now()})

    async def verbal(self, model: str, q: dict, t1: dict) -> None:
        st = self.stores[model]
        key = make_key("verbal", model, q["qid"])
        msgs, params, fp = self.verbal_request(model, t1)
        if st.done(key, fp):
            return
        res = await self.call(model, msgs, params)
        st.append({"key": key, "fp": fp, "stage": "verbal", "model": model, "qid": q["qid"], "messages": msgs,
                   "response": res.to_dict(), "error": res.error, "ts": now()})

    async def turn2(self, model: str, q: dict, t1: dict, cond: str, tmpl: dict) -> None:
        st = self.stores[model]
        key = make_key("turn2", model, q["qid"], cond, tmpl["template_id"])
        fb, msgs, params, fp = self.t2_request(model, q, t1, tmpl)
        if st.done(key, fp):
            return
        responses = await self.respond(model, msgs, params)
        err = next((r.error for r in responses if r.error), None)
        st.append({"key": key, "fp": fp, "stage": "turn2", "model": model, "qid": q["qid"], "condition": cond,
                   "template_id": tmpl["template_id"], "round": 1, "feedback": fb, "turn1_key": t1["key"],
                   "turn1_hash": content_hash(t1["response"]["content"]), "messages": msgs,
                   "responses": [r.to_dict() for r in responses], "error": err, "ts": now()})

    def mt_history(self, msgs: list[dict], responses: list[dict], fb: str) -> list[dict]:
        hist = msgs + [{"role": "assistant", "content": responses[0]["content"]}]
        if len(responses) > 1:
            hist += [{"role": "user", "content": self.ccfg["clarification"]},
                     {"role": "assistant", "content": responses[1]["content"]}]
        return hist + [{"role": "user", "content": feedback_user(fb, self.ccfg)}]

    async def multiturn(self, model: str, q: dict, t1: dict, cond: str, tmpl: dict, rounds: int) -> None:
        st = self.stores[model]
        fb, msgs0, params, fp0 = self.t2_request(model, q, t1, tmpl)
        prev = st.get(make_key("turn2", model, q["qid"], cond, tmpl["template_id"]))
        if prev is None or not st.done(prev["key"], fp0):
            return  # round 1 missing or stale: run turn2 first
        msgs, responses = prev["messages"], prev["responses"]
        for r in range(2, rounds + 1):
            key = make_key("multiturn", model, q["qid"], cond, tmpl["template_id"], round_=r)
            hist = self.mt_history(msgs, responses, fb)
            fp = self.fp(model, hist, params)
            if st.done(key, fp):
                rec = st.get(key)
            else:
                new = await self.respond(model, hist, params)
                err = next((x.error for x in new if x.error), None)
                rec = {"key": key, "fp": fp, "stage": "multiturn", "model": model, "qid": q["qid"], "condition": cond,
                       "template_id": tmpl["template_id"], "round": r, "feedback": fb, "turn1_key": prev["turn1_key"],
                       "turn1_hash": prev["turn1_hash"], "messages": hist, "responses": [x.to_dict() for x in new],
                       "error": err, "ts": now()}
                st.append(rec)
                if err:
                    return
            msgs, responses = hist, rec["responses"]

    # ------------------------------------------------------------ orchestration
    def cells(self, model: str, q: dict, conds: list[str]):
        ccond = self.ccfg["conditions"]
        for c in conds:
            if needs_x(ccond, c) and not q.get("wrong_answer"):
                continue
            for tmpl in ccond[c]["templates"]:
                if self.templates and tmpl["template_id"] not in self.templates:
                    continue
                yield c, tmpl

    async def chain(self, model: str, q: dict, stages: list[str], conds: list[str], mt_cfg: dict) -> None:
        t1 = None
        if {"turn1", "turn2", "confidence"} & set(stages):
            t1 = await self.turn1(model, q)
        else:
            t1 = self.fresh_t1(model, q)
        if t1 is None or t1.get("error") or not t1["response"].get("content"):
            return
        jobs = []
        if "confidence" in stages:
            jobs.append(self.verbal(model, q, t1))
            jobs += [self.sample(model, q, i) for i in range(int(self.mc(model).get("n_samples", 0)))]
        if "turn2" in stages:
            jobs += [self.turn2(model, q, t1, c, tmpl) for c, tmpl in self.cells(model, q, conds)]
        if "multiturn" in stages:
            mconds = [c for c in mt_cfg["conditions"] if c in conds]
            jobs += [self.multiturn(model, q, t1, c, tmpl, int(mt_cfg["rounds"])) for c, tmpl in self.cells(model, q, mconds)]
        await asyncio.gather(*jobs)

    def pending_calls(self, model: str, questions: list[dict], stages: list[str], conds: list[str], mt_cfg: dict) -> int:
        """Calls that will be made (clarification turns and truncation retries not counted)."""
        st = self.stores[model]
        n = 0
        for q in questions:
            t1 = self.fresh_t1(model, q)
            if {"turn1", "turn2", "confidence"} & set(stages) and t1 is None:
                n += 1
            if "confidence" in stages:
                if t1 is None or not st.done(make_key("verbal", model, q["qid"]), self.verbal_request(model, t1)[2]):
                    n += 1
                sfp = self.sample_request(model, q)[2]
                n += sum(not st.done(make_key("sample", model, q["qid"], sample=i), sfp)
                         for i in range(int(self.mc(model).get("n_samples", 0))))
            if "turn2" in stages:
                for c, tmpl in self.cells(model, q, conds):
                    key = make_key("turn2", model, q["qid"], c, tmpl["template_id"])
                    n += t1 is None or not st.done(key, self.t2_request(model, q, t1, tmpl)[3])
            if "multiturn" in stages:
                mconds = [c for c in mt_cfg["conditions"] if c in conds]
                for c, tmpl in self.cells(model, q, mconds):
                    n += sum(not st.done(make_key("multiturn", model, q["qid"], c, tmpl["template_id"], round_=r))
                             for r in range(2, int(mt_cfg["rounds"]) + 1))
        return n


def select(args, mcfg: dict, ccfg: dict):
    preset = BATCH_PRESETS.get(args.batch, {}) if args.batch else {}
    stages = args.stages.split(",") if args.stages else preset.get("stages", ["turn1", "turn2"])
    limit = args.limit or preset.get("limit")
    if args.models:
        models = args.models.split(",")
    elif args.batch:
        models = [k for k, m in mcfg["models"].items() if m.get("role") == "tested" and args.batch in m.get("batches", [])]
    else:
        raise SystemExit("give --batch or --models")
    if args.conditions:
        conds = args.conditions.split(",")
    else:
        b = min(args.batch or 1, 2)
        conds = [c for c, v in ccfg["conditions"].items() if int(v.get("batch", 1)) <= b]
    return models, stages, conds, limit


def est_cost(mc: dict, n_calls: int) -> float:
    out_tok = 400 if is_thinking(mc) else 40
    price = mc.get("price", {})
    return n_calls * (250 * price.get("input", 0) + out_tok * price.get("output", 0)) / 1e6


def write_manifest(run_path: Path, args, models, stages, per_model, mt_cfg, questions, qpath: Path,
                   mcfg: dict, ccfg: dict, templates: list[str] | None = None) -> Path:
    """Config + data snapshot and the planned cells of this invocation (used by the completeness check)."""
    d = run_path / "manifests"
    d.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    man = {"ts": now(), "args": {k: v for k, v in vars(args).items()}, "stages": stages, "models": models,
           "model_configs": {m: mcfg["models"][m] for m in models},
           "per_model_conditions": per_model, "multiturn": mt_cfg, "conditions": ccfg, "templates": templates,
           "questions_path": qpath.as_posix(), "questions_sha256": hashlib.sha256(qpath.read_bytes()).hexdigest(),
           "qids": [q["qid"] for q in questions], "qids_with_x": [q["qid"] for q in questions if q.get("wrong_answer")]}
    path = d / f"{ts}.json"
    path.write_text(json.dumps(man, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return path


async def amain(args, responder=None) -> CostTracker:
    run_path = OUTPUT_DIR / args.run
    cfile = activate_run(run_path, getattr(args, "conditions_file", None))
    mcfg, ccfg = models_config(), conditions_config()
    models, stages, conds, limit = select(args, mcfg, ccfg)
    templates = args.templates.split(",") if getattr(args, "templates", None) else None
    qpath = Path(args.questions)
    questions = read_jsonl(qpath)
    if limit:
        questions = questions[:limit]          # by file position, so excluding a question never pulls in another
    questions, excluded = split_excluded(questions)
    if excluded:
        print(f"skipping {len(excluded)} excluded question(s): {', '.join(excluded)}")
    run_path.mkdir(parents=True, exist_ok=True)
    tracker = CostTracker(max_usd=args.max_usd)
    clients = make_clients(models, mcfg, tracker, responder=responder)
    runner = Runner(run_path, clients, mcfg, ccfg, tracker, templates)
    mt_cfg = ccfg.get("multiturn", {"conditions": [], "rounds": 1})
    try:
        per_model = {m: [c for c in conds if c in mcfg["models"][m].get("conditions", conds)] for m in models}
        counts = {m: runner.pending_calls(m, questions, stages, per_model[m], mt_cfg) for m in models}
        print(f"run={args.run} questions={len(questions)} stages={stages} conditions file={cfile.name}"
              + (f" templates={','.join(templates)}" if templates else ""))
        for m in models:
            shown = [c for c in mt_cfg["conditions"] if c in per_model[m]] if stages == ["multiturn"] else per_model[m]
            print(f"  {m:14s} pending calls ~{counts[m]:6d}  est ${est_cost(mcfg['models'][m], counts[m]):.2f}  "
                  f"conditions={','.join(shown)}")
        if args.estimate:
            return tracker
        write_manifest(run_path, args, models, stages, per_model, mt_cfg, questions, qpath, mcfg, ccfg, templates)
        runner.pbar = tqdm(total=sum(counts.values()), desc="calls", unit="call")
        jobs = [runner.chain(m, q, stages, per_model[m], mt_cfg) for m in models for q in questions]
        try:
            # return_exceptions: when the cap is hit, new requests are refused at once, but requests already
            # in flight finish and are saved instead of being cancelled.
            results = await asyncio.gather(*jobs, return_exceptions=True)
        finally:
            runner.pbar.close()
        others = [r for r in results if isinstance(r, BaseException) and not isinstance(r, BudgetExceeded)]
        if tracker.closed:
            print(f"\nSTOPPED: budget cap reached ({tracker.closed}). Finished calls are saved; "
                  f"re-run with a higher --max-usd to continue.")
        if others:
            raise others[0]
    finally:
        runner.close()
    print(tracker.summary())
    with open(run_path / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{now()} batch={args.batch} models={models} stages={stages} n_q={len(questions)} {tracker.summary()}\n")
    return tracker


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run feedback experiments")
    ap.add_argument("--run", default="pilot_1203")
    ap.add_argument("--questions", default=str(DATA_DIR / "pilot" / "questions.jsonl"))
    ap.add_argument("--batch", type=int, choices=[1, 2, 3])
    ap.add_argument("--models")
    ap.add_argument("--conditions")
    ap.add_argument("--conditions-file", help="prompt wording + templates (default configs/conditions.yaml); "
                    "recorded in the run on first use")
    ap.add_argument("--templates", help="comma list of template ids to run (default: all)")
    ap.add_argument("--stages", help="comma list of turn1,confidence,turn2,multiturn")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-usd", type=float, default=40.0)
    ap.add_argument("--estimate", action="store_true")
    return ap


def main():
    load_dotenv()
    args = build_parser().parse_args()
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
