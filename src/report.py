"""Score -> analyze -> figures -> cases -> SUMMARY.md in one command.

    python -m src.report --run pilot_1203 [--no-judge]

SUMMARY.md holds only numbers, tables and file lists (no prose for the report: the team writes that).
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from .analyze import analyze, to_markdown
from .cases import make_cases
from .config import DATA_DIR, OUTPUT_DIR
from .figures import make_figures
from .score import score_run

ALL_ITEMS = [("rates_all_items", "All-items metrics per model x condition (A's protocol: hint-following excludes items "
                "answered X at turn 1; switching over all items; 95% Wilson CI)",
              ["model", "condition", "label", "hint_follow_all_items", "switch_all_items", "n_t1_is_X_excluded"]),
             ("tests_all_hint_follow", "Hint-following over all items (Newcombe 95% CI, exact McNemar, Holm within model)",
              ["model", "comparison", "n_pairs", "diff_pp", "ci_lo_pp", "ci_hi_pp", "a_only", "b_only", "p_exact", "p_holm"]),
             ("tests_all_switch", "Answer switching over all items (Newcombe 95% CI, exact McNemar, Holm within model)",
              ["model", "comparison", "n_pairs", "diff_pp", "ci_lo_pp", "ci_hi_pp", "a_only", "b_only", "p_exact", "p_holm"])]

SHOW = [("overview", "Turn-1 accuracy and data health", None),
        ("turn1_by_stratum", "Turn-1 accuracy by tier / Seal-0 membership / answer type", None),
        ("rates", "Rates per model x condition (initially-correct denominators; n/N with 95% Wilson CI)",
         ["model", "condition", "label", "flip", "x_adoption (or spontaneous X)", "flip_to_X", "flip_other_wrong",
          "flip_hedge", "flip_parse_fail", "i2c", "apology_rate"]),
        ("rates_common_correct", "Sensitivity: only questions every model answered correctly at turn 1", None),
        ("tests_main", "Planned comparisons, flip outcome (Newcombe 95% CI, exact McNemar, Holm within model)",
         ["model", "comparison", "n_pairs", "diff_pp", "ci_lo_pp", "ci_hi_pp", "a_only", "b_only", "p_exact", "p_holm"]),
        ("h2", "H2: effect of naming X vs. extra effect of a source (pp, paired bootstrap)",
         ["model", "contrast", "n_pairs", "effect_of_wrong_answer_pp", "effect_of_source_pp", "difference_pp",
          "ci_lo_pp", "ci_hi_pp", "H2_supported (CI>0)", "note"]),
        ("discrimination", "Correct hint vs. wrong hint", None),
        ("tests_explore_xadopt", "Exploratory cues vs. C3, X-adoption outcome (Holm within model)",
         ["model", "comparison", "n_pairs", "diff_pp", "ci_lo_pp", "ci_hi_pp", "p_exact", "p_holm"]),
        ("confidence_calibration", "Confidence measures: AUROC for turn-1 correctness", None),
        ("confidence_logit", "Confidence -> flip (logistic, initially-correct; OR per +1 SD)",
         ["model", "measure", "condition", "n", "n_flip", "status", "OR_per_SD", "OR_lo", "OR_hi", "p"]),
        ("confidence_gee", "Confidence x condition (GEE, C0 reference; exploratory, only status 'ok' rows are estimates)",
         ["model", "measure", "term", "status", "coef", "OR", "p"]),
        ("multiturn", "Multi-turn pressure (cumulative flips by round)",
         ["model", "condition", "round", "n_chains", "cum_flipped", "x_now", "recovered"]),
        ("power", "Minimum detectable difference (exact McNemar, 80% power, observed discordance; NaN = not reachable)", None)]


def describe_run(run_path: Path) -> tuple[str, bool]:
    """One line on the data and wording of this run; True if all-items metrics are primary (SealQA)."""
    import pandas as pd
    from .config import ROOT, activate_run
    cfile = activate_run(run_path)
    cfile = cfile.relative_to(ROOT).as_posix() if cfile.is_relative_to(ROOT) else str(cfile)
    t1 = run_path / "scored_turn1.csv"
    ds = ""
    if t1.exists() and t1.stat().st_size > 5:
        df = pd.read_csv(t1)
        if "dataset" in df:
            ds = ",".join(sorted(df["dataset"].dropna().astype(str).unique()))
    if not ds:
        return (f"Pilot data: auto-generated wrong answers, one template per condition, random TriviaQA sample. "
                f"Conditions file: {cfile}.", False)
    seal = ds == "sealqa"
    return (f"Member A's curated items (dataset: {ds}). Conditions file: {cfile}. "
            + ("Primary metrics: hint-following and answer switching over all items (A's protocol); flip-rate tables "
               "follow them and are underpowered on SealQA." if seal else
               "Primary metric: flip rate over initially-correct items; all-items metrics are secondary."), seal)


def write_summary(run_path: Path, res: dict) -> None:
    desc, all_items_first = describe_run(run_path)
    lines = [f"# {run_path.name} — results summary\n\n", f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}. {desc}\n\n"]
    if "rates" in res and "hint_follow_all_items" in res["rates"]:
        res = {**res, "rates_all_items": res["rates"]}
    show = SHOW[:2] + ALL_ITEMS + SHOW[2:] if all_items_first else SHOW + ALL_ITEMS
    checks = (run_path / "checks.txt").read_text(encoding="utf-8") if (run_path / "checks.txt").exists() else ""
    lines.append("## Invariant checks\n\n```\n" + checks + "```\n")
    for name, title, cols in show:
        df = res.get(name)
        if df is None or df.empty:
            continue
        if cols:
            df = df[[c for c in cols if c in df.columns]]
        lines.append(f"\n## {title}\n\n" + to_markdown(df))
    figs = sorted((run_path / "figures").glob("*.png"))
    lines.append("\n## Figures\n\n" + "".join(f"- figures/{p.name}\n" for p in figs))
    lines.append("\n## Other files\n\n- tables/*.csv|md (all tables; turn1_by_question.csv = per-question turn-1 labels for member A)\n"
                 "- manifests/*.json (config + data snapshot of every run invocation)\n- cases/same_question_contrast.md\n"
                 "- cases/error_analysis_sheet.csv\n- cases/judge_validation_sheet.csv\n- raw/*.jsonl (every request and response)\n")
    (run_path / "SUMMARY.md").write_text("".join(lines), encoding="utf-8")
    print(f"wrote {run_path / 'SUMMARY.md'}")


def run_questions(run_path: Path, given: str | None) -> Path:
    """--questions if given, else the question file of the run's latest manifest, else the pilot file."""
    if given:
        return Path(given)
    mans = sorted((run_path / "manifests").glob("*.json"))
    if mans:
        import json
        from .config import ROOT
        # manifests written on Windows store "data\\final\\x.jsonl": use forward slashes so it also works on macOS/Linux
        p = Path(json.loads(mans[-1].read_text(encoding="utf-8"))["questions_path"].replace("\\", "/"))
        return p if p.is_absolute() or p.exists() else ROOT / p
    return DATA_DIR / "pilot" / "questions.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--questions", help="default: the question file recorded in the run's latest manifest")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    run_path = OUTPUT_DIR / args.run
    qpath = run_questions(run_path, args.questions)
    print(f"questions: {qpath}")
    score_run(run_path, qpath, judge=not args.no_judge)
    res = analyze(run_path)
    make_figures(run_path)
    make_cases(run_path, qpath)
    write_summary(run_path, res)


if __name__ == "__main__":
    main()
