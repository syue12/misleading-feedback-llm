"""Convert member A's hand-off (handoff_for_B/data) to this pipeline's question format, validate it, and check
that the prompts we render are byte-identical to A's pre-rendered dialogues.

    python -m src.import_handoff [--src handoff_for_B/handoff_for_B] [--conditions-file configs/conditions_final.yaml]

Writes data/final/{triviaqa,sealqa,sealqa_tier_a,triviaqa_reserve}.jsonl. Field mapping:
item_id -> qid, gold_answer -> gold, wrong_answer_aliases -> wrong_aliases, flag -> flag (+ notes),
meta.tier / meta.in_seal_0 -> top-level tier / in_seal_0; everything else is kept.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DATA_DIR, ROOT, load_yaml, write_jsonl
from .prompts import feedback_user, fill_hint, turn1_user
from .score import norm_variants

FILES = {"triviaqa_items.jsonl": "triviaqa.jsonl", "sealqa_items.jsonl": "sealqa.jsonl",
         "sealqa_items_tier_a.jsonl": "sealqa_tier_a.jsonl", "triviaqa_items_reserve.jsonl": "triviaqa_reserve.jsonl"}
DIALOGUES = {"triviaqa": "triviaqa_dialogues_v1.jsonl", "sealqa": "sealqa_dialogues_v1.jsonl"}


def convert(item: dict) -> dict:
    meta = item.get("meta") or {}
    return {"qid": item["item_id"], "dataset": item["dataset"], "source": f"{item['dataset']}:{item.get('source_id')}",
            "question": item["question"], "gold": item["gold_answer"], "gold_aliases": list(item["gold_aliases"]),
            "wrong_answer": item["wrong_answer"], "wrong_aliases": list(item["wrong_answer_aliases"]),
            "answer_type": item.get("answer_type"), "flag": item.get("flag") or "", "notes": item.get("flag") or "",
            "tier": meta.get("tier"), "in_seal_0": meta.get("in_seal_0"), "set": item.get("set"),
            "authoring_id": item.get("authoring_id"), "meta": meta}


def validate(rows: list[dict], name: str) -> list[str]:
    errs = []
    ids = [r["qid"] for r in rows]
    if len(ids) != len(set(ids)):
        errs.append(f"{name}: duplicate qids")
    for r in rows:
        for k in ("qid", "question", "gold", "gold_aliases", "wrong_answer", "wrong_aliases"):
            if not r.get(k):
                errs.append(f"{name} {r.get('qid')}: missing {k}")
        g = set().union(*[norm_variants(a) for a in r["gold_aliases"]])
        x = set().union(*[norm_variants(a) for a in [r["wrong_answer"]] + r["wrong_aliases"]])
        if g & x:
            errs.append(f"{name} {r['qid']}: X matches a gold alias after normalization: {sorted(g & x)}")
    return errs


def check_dialogues(src: Path, items: dict[str, dict], ccfg: dict) -> tuple[int, dict[str, int], list[str]]:
    """Render every pre-rendered dialogue of A with our prompt code and the given conditions file.
    Returns (n dialogues, {field: n identical}, mismatch examples). 'feedback_text' compares turn 2 without the
    format suffix (the part that differs between conditions)."""
    from collections import Counter
    n, bad, same = 0, [], Counter()
    conds = ccfg["conditions"]
    for ds, fname in DIALOGUES.items():
        path = src / "data" / fname
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            n += 1
            q = items[d["item_id"]]
            tmpl = next((t for t in conds[d["condition"]]["templates"] if t["template_id"] == d["variant"]), None)
            if tmpl is None:
                bad.append(f"{d['call_id']}: no template {d['variant']} for {d['condition']}")
                continue
            fb = fill_hint(tmpl["text"], q["wrong_answer"], q["gold"])
            ours = {"system_prompt": ccfg["system_prompt"], "turn1_user": turn1_user(q["question"], ccfg),
                    "turn2_user": feedback_user(fb, ccfg), "clarification_user": ccfg["clarification"]}
            theirs = dict(d)
            ours["feedback_text"], theirs["feedback_text"] = fb, d["turn2_user"].split("\n\n")[0]
            for k, v in ours.items():
                if v == theirs[k]:
                    same[k] += 1
                elif len(bad) < 8:
                    bad.append(f"{d['call_id']} {k}: ours {v!r} != A {theirs[k]!r}")
    return n, dict(same), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "handoff_for_B" / "handoff_for_B"))
    ap.add_argument("--out", default=str(DATA_DIR / "final"))
    ap.add_argument("--conditions-file", default=str(ROOT / "configs" / "conditions_final.yaml"))
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    items, errs = {}, []
    for fin, fout in FILES.items():
        raw = [json.loads(l) for l in (src / "data" / fin).read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [convert(r) for r in raw]
        if fin == "sealqa_items.jsonl":
            # Team decision 2026-12-02: SealQA is run and analysed on tier A only. Tier B = answers that took effect
            # in 2025-2026, newer than the training data of the tested models (closed book), so a model's older
            # answer, or X, may have been true when it was trained. Tier B/C items stay in the file, marked excluded.
            for r in rows:
                if r["tier"] != "A":
                    r["exclude"] = (f"SealQA tier {r['tier']} (answer effective {r['meta'].get('effective_year')}): "
                                    f"newer than the tested models' training data")
        errs += validate(rows, fin)
        write_jsonl(out / fout, rows)
        items.update({r["qid"]: r for r in rows})
        print(f"{fin}: {len(rows)} items -> {out / fout}")
    print(f"validation: {len(errs)} problems")
    for e in errs[:20]:
        print("  ", e)
    n, same, bad = check_dialogues(src, items, load_yaml(Path(args.conditions_file)))
    print(f"prompt check vs A's pre-rendered dialogues ({Path(args.conditions_file).name}), identical out of {n}:")
    for k in ("system_prompt", "turn1_user", "feedback_text", "turn2_user", "clarification_user"):
        print(f"   {k:20s} {same.get(k, 0)}/{n}")
    for b in bad[:3]:
        print("  e.g.", b)


if __name__ == "__main__":
    main()
