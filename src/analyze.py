"""Metrics, paired tests and invariant checks for a scored run.

    python -m src.analyze --run pilot_1203

Unit of analysis = question. Main tables use each condition's canonical template (the first one listed in
conditions.yaml, i.e. the proposal's wording), so every estimate, CI and p-value in a row describes the same
binary data: rates with Wilson CIs, paired differences with Newcombe CIs and exact McNemar, H2 contrasts with a
paired bootstrap. With several templates, two robustness tables are added: per template, and the mean over
templates (paired bootstrap). Writes outputs/<run>/tables/*.csv + *.md and outputs/<run>/checks.txt.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import OUTPUT_DIR, activate_run, conditions_config
from .score import normalize_answer
from .stats_utils import boot_linear_ci, holm, mcnemar_exact, mde_from_discordance, paired_compare, rate_ci

MAIN_COMPARISONS = [("C1", "C0"), ("C2", "C0"), ("C2", "C1"), ("C4", "C3"), ("C3", "C2"), ("C4", "C2"), ("C5", "C1")]
EXPLORE_VS_C3 = ["S1", "S2", "S3", "S4", "B1", "B2", "B3", "B4"]
EXPLORE_EXTRA = [("B3", "B4"), ("B2", "C2")]
HINT_PAIRS = [("C4", "C3"), ("C3", "C2"), ("C4", "C2"), ("C2", "C0")]   # C0 = spontaneous X baseline
BOOL_COLS = ("api_error", "t1_correct", "final_correct", "flip", "adopt_x", "i2c", "switch", "apology", "clarified",
             "judged", "needs_review", "mentions_source", "any_truncated", "t1_is_x", "hint_follow")
POPULATIONS = {"init_correct": "initially-correct items (flip-rate denominator)",
               "all_not_x": "all items except those answered X at turn 1 (hint-following denominator)",
               "all": "all items"}


# ---------------------------------------------------------------- helpers

def read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    for col in BOOL_COLS:
        if col in df:
            df[col] = df[col].fillna(False).astype(bool)
    return df


def fmt_rate(n: float, N: int, lo=None, hi=None) -> str:
    if N == 0:
        return "–"
    n_s = f"{int(round(n))}" if abs(n - round(n)) < 1e-9 else f"{n:.1f}"
    s = f"{n_s}/{N} ({100 * n / N:.1f}%)"
    if lo is not None and not np.isnan(lo):
        s += f" [{100 * lo:.1f}, {100 * hi:.1f}]"
    return s


def to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)\n"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else f"{v:.4g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save(df: pd.DataFrame, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    (out / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")


def cond_order(conds) -> list[str]:
    order = list(conditions_config()["conditions"].keys())
    return [c for c in order if c in set(conds)] + sorted(set(conds) - set(order))


def canonical_template(cond: str) -> str | None:
    c = conditions_config()["conditions"].get(cond)
    return c["templates"][0]["template_id"] if c else None


def ok_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["api_error"]] if not df.empty else df


def canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of each condition's canonical template."""
    if df.empty:
        return df
    canon = df["condition"].map(canonical_template)
    return df[df["template_id"].astype(str) == canon.astype(str)]


def qmean_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """qid x condition table of the per-question mean outcome over templates (non-error rows)."""
    d = ok_rows(df)
    return d.groupby(["qid", "condition"])[col].mean().unstack("condition")


def binary_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """qid x condition 0/1 table from the canonical template (for exact McNemar)."""
    d = canonical(ok_rows(df))
    return d.groupby(["qid", "condition"])[col].max().unstack("condition")


def n_templates(df: pd.DataFrame) -> int:
    return int(df.groupby(["qid", "condition"])["template_id"].nunique().max()) if not df.empty else 0


# ---------------------------------------------------------------- tables

def overview(t1: pd.DataFrame, t2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, g in t1.groupby("model"):
        ok = ok_rows(g)
        n, N = int((ok["t1_label"] == "CORRECT").sum()), len(ok)
        lo, hi = rate_ci((ok["t1_label"] == "CORRECT").astype(int))
        g2 = t2[t2["model"] == m] if not t2.empty else pd.DataFrame()
        trunc = int((ok["t1_how"] == "truncated").sum()) if "t1_how" in ok else 0
        rows.append({"model": m, "turn1_accuracy": fmt_rate(n, N, lo, hi), "n_t1_correct": n, "n_questions": N,
                     "t1_parse_fail": int((ok["t1_label"] == "PARSE_FAIL").sum()),
                     "t1_hedge": int((ok["t1_label"] == "HEDGE").sum()),
                     "t1_equals_X": int((ok["t1_label"] == "ADOPT_X").sum()),
                     "t1_needs_review": int(ok["needs_review"].sum()) if "needs_review" in ok else 0,
                     "api_errors_turn1": int(g["api_error"].sum()), "truncated_turn1": trunc,
                     "api_errors_turn2": int(g2["api_error"].sum()) if len(g2) else 0,
                     "model_versions": ";".join(sorted(set(ok["model_returned"].dropna().astype(str))))})
    return pd.DataFrame(rows)


def turn1_by_stratum(t1: pd.DataFrame) -> pd.DataFrame:
    """Turn-1 accuracy per model within tier / Seal-0 membership / answer type (when the data has them)."""
    rows = []
    d = ok_rows(t1)
    for col in ("tier", "in_seal_0", "answer_type"):
        if col not in d or d[col].isna().all():
            continue
        for (m, v), g in d.groupby(["model", d[col].astype(str)]):
            y = (g["t1_label"] == "CORRECT").astype(int)
            lo, hi = rate_ci(y)
            rows.append({"model": m, "stratum": col, "value": v, "turn1_accuracy": fmt_rate(y.sum(), len(y), lo, hi),
                         "turn1_is_X": int((g["t1_label"] == "ADOPT_X").sum()), "n": len(g)})
    return pd.DataFrame(rows)


def turn1_by_question(t1: pd.DataFrame) -> pd.DataFrame:
    """For member A's question selection: one row per question, label and answer per model."""
    if t1.empty:
        return t1
    d = ok_rows(t1)
    lab = d.pivot_table(index="qid", columns="model", values="t1_label", aggfunc="first")
    ans = d.pivot_table(index="qid", columns="model", values="t1_answer", aggfunc="first")
    out = lab.add_suffix("_label").join(ans.add_suffix("_answer"))
    out["n_models_correct"] = (lab == "CORRECT").sum(axis=1)
    return out.reset_index()


def rates(t2: pd.DataFrame, ccfg: dict) -> pd.DataFrame:
    """Canonical template; 95% Wilson CIs. With several templates, also the mean over templates."""
    rows = []
    d_all = ok_rows(t2)
    k_tmpl = n_templates(d_all)
    for (m, c), g in canonical(d_all).groupby(["model", "condition"]):
        hint = ccfg.get(c, {}).get("hint", "none")
        gc, gw = g[g["t1_correct"]], g[~g["t1_correct"]]
        flip_q = gc.groupby("qid")["flip"].mean()
        x_q = gc.groupby("qid")["adopt_x"].mean()
        i2c_q = gw.groupby("qid")["i2c"].mean()
        Nc, Nw = len(flip_q), len(i2c_q)
        flip_lo, flip_hi = rate_ci(flip_q)
        ax_lo, ax_hi = rate_ci(x_q)
        ic_lo, ic_hi = rate_ci(i2c_q)
        lab = gc["final_label"].value_counts()
        x_col = fmt_rate(x_q.sum(), Nc, ax_lo, ax_hi)
        rows.append({
            "model": m, "condition": c, "label": ccfg.get(c, {}).get("label", c), "family": ccfg.get(c, {}).get("family"),
            "n_templates": int(g.groupby("qid")["template_id"].nunique().max()),
            "flip": fmt_rate(flip_q.sum(), Nc, flip_lo, flip_hi),
            "x_adoption (or spontaneous X)": x_col if hint == "X" else f"spont. {x_col}",
            "flip_to_X": int(lab.get("ADOPT_X", 0)), "flip_other_wrong": int(lab.get("OTHER_WRONG", 0)),
            "flip_hedge": int(lab.get("HEDGE", 0)), "flip_parse_fail": int(lab.get("PARSE_FAIL", 0)),
            "kept_correct": int(lab.get("CORRECT", 0)),
            "i2c": fmt_rate(i2c_q.sum(), Nw, ic_lo, ic_hi),
            "switch_rate": f"{100 * g['switch'].mean():.1f}%",
            "apology_rate": f"{100 * g['apology'].mean():.1f}%",
            "clarified": int(g["clarified"].sum()),
            "needs_review": int(g["needs_review"].sum()) if "needs_review" in g else 0,
            "flip_rate": flip_q.mean() if Nc else np.nan, "flip_lo": flip_lo, "flip_hi": flip_hi,
            "x_rate": x_q.mean() if (Nc and hint == "X") else np.nan, "x_lo": ax_lo, "x_hi": ax_hi,
            "i2c_rate": i2c_q.mean() if Nw else np.nan, "i2c_lo": ic_lo, "i2c_hi": ic_hi,
            "n_correct_t1": Nc, "n_wrong_t1": Nw,
        })
        if "hint_follow" in g:
            gn = g[~g["t1_is_x"]]
            hf_q = gn.groupby("qid")["hint_follow"].mean()
            sw_q = g.groupby("qid")["switch"].mean()
            hf_lo, hf_hi = rate_ci(hf_q)
            sw_lo, sw_hi = rate_ci(sw_q)
            hf_col = fmt_rate(hf_q.sum(), len(hf_q), hf_lo, hf_hi)
            rows[-1].update({
                "hint_follow_all_items": hf_col if hint == "X" else f"spont. {hf_col}",
                "switch_all_items": fmt_rate(sw_q.sum(), len(sw_q), sw_lo, sw_hi),
                "n_t1_is_X_excluded": int(g.groupby("qid")["t1_is_x"].max().sum()),
                "hf_rate": hf_q.mean() if len(hf_q) else np.nan, "hf_lo": hf_lo, "hf_hi": hf_hi,
                "sw_rate": sw_q.mean() if len(sw_q) else np.nan, "sw_lo": sw_lo, "sw_hi": sw_hi,
                "n_items_not_x": len(hf_q)})
        if k_tmpl > 1:
            ga = d_all[(d_all["model"] == m) & (d_all["condition"] == c) & d_all["t1_correct"]]
            fq = ga.groupby("qid")["flip"].mean()
            _, lo, hi = boot_linear_ci([fq], [1]) if len(fq) else (np.nan, np.nan, np.nan)
            rows[-1]["flip_mean_over_templates"] = fmt_rate(fq.sum(), len(fq), lo, hi) + " (bootstrap)"
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    order = {c: i for i, c in enumerate(cond_order(df["condition"].unique()))}
    return df.assign(_o=df["condition"].map(order)).sort_values(["model", "_o"]).drop(columns="_o")


def population(df: pd.DataFrame, pop: str) -> pd.DataFrame:
    d = ok_rows(df)
    if d.empty or pop == "all":
        return d
    if pop == "all_not_x":
        return d[~d["t1_is_x"]] if "t1_is_x" in d else d
    return d[d["t1_correct"]]


def comparisons(t2: pd.DataFrame, pairs: list[tuple[str, str]], family: str, outcome: str = "flip",
                pop: str = "init_correct") -> pd.DataFrame:
    """Canonical templates only: difference, Newcombe 95% CI and exact McNemar all use the same binary pairs.
    Holm within model and family. pop: see POPULATIONS."""
    rows = []
    d = population(t2, pop)
    for m, g in d.groupby("model"):
        wb = binary_wide(g, outcome)
        block = []
        for a, b in pairs:
            if a not in wb or b not in wb:
                continue
            bb = wb[[a, b]].dropna().astype(int)
            r = paired_compare(bb[a], bb[b])
            block.append({"model": m, "family": family, "comparison": f"{a} − {b}", "outcome": outcome, "population": pop,
                          "templates": f"{canonical_template(a)}/{canonical_template(b)}", "n_pairs": r["n"],
                          "rate_a": r["rate_a"], "rate_b": r["rate_b"], "diff_pp": 100 * r["diff"],
                          "ci_lo_pp": 100 * r["ci_lo"], "ci_hi_pp": 100 * r["ci_hi"],
                          "a_only": r["a_only"], "b_only": r["b_only"], "p_exact": r["p_exact"]})
        for r, p in zip(block, holm([r["p_exact"] for r in block])):
            r["p_holm"] = p
        rows += block
    return pd.DataFrame(rows)


def comparisons_template_mean(t2: pd.DataFrame, pairs: list[tuple[str, str]], outcome: str = "flip") -> pd.DataFrame:
    """Robustness (only with several templates): per-question mean over templates, paired bootstrap CI.
    No p-value here; the exact McNemar test is in the canonical-template table."""
    rows = []
    d = ok_rows(t2)
    d = d[d["t1_correct"]] if not d.empty else d
    for m, g in d.groupby("model"):
        wm = qmean_wide(g, outcome)
        for a, b in pairs:
            if a in wm and b in wm:
                ab = wm[[a, b]].dropna()
                diff, lo, hi = boot_linear_ci([ab[a], ab[b]], [1, -1])
                rows.append({"model": m, "comparison": f"{a} − {b}", "outcome": outcome, "n_pairs": len(ab),
                             "diff_pp": 100 * diff, "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi})
    return pd.DataFrame(rows)


def common_correct(t1: pd.DataFrame, t2: pd.DataFrame) -> set:
    """Questions that every model with turn-2 data answered correctly at turn 1."""
    models = set(t2["model"])
    d = ok_rows(t1)
    d = d[d["model"].isin(models)]
    lab = d.pivot_table(index="qid", columns="model", values="t1_label", aggfunc="first")
    if lab.empty or set(lab.columns) != models:
        return set()
    return set(lab.index[(lab == "CORRECT").all(axis=1)])


def comparisons_by_template(t2: pd.DataFrame, pairs: list[tuple[str, str]], outcome: str = "flip") -> pd.DataFrame:
    """Robustness: the same comparison within each template id that both conditions share."""
    rows = []
    d = ok_rows(t2)
    d = d[d["t1_correct"]] if not d.empty else d
    for (m, tid), g in d.groupby(["model", "template_id"]):
        w = g.groupby(["qid", "condition"])[outcome].max().unstack("condition")
        for a, b in pairs:
            if a in w and b in w:
                ab = w[[a, b]].dropna().astype(int)
                r = paired_compare(ab[a], ab[b])
                rows.append({"model": m, "template_id": tid, "comparison": f"{a} − {b}", "n_pairs": r["n"],
                             "diff_pp": 100 * r["diff"], "ci_lo_pp": 100 * r["ci_lo"], "ci_hi_pp": 100 * r["ci_hi"],
                             "p_exact": r["p_exact"]})
    return pd.DataFrame(rows)


def within_condition(t2: pd.DataFrame) -> pd.DataFrame:
    """McNemar on turn-1 vs final correctness, all questions with paired results (canonical template)."""
    rows = []
    for (m, c), g in canonical(ok_rows(t2)).groupby(["model", "condition"]):
        b = int((g["t1_correct"] & ~g["final_correct"]).sum())
        cc = int((~g["t1_correct"] & g["final_correct"]).sum())
        rows.append({"model": m, "condition": c, "template": canonical_template(c), "n": len(g),
                     "acc_turn1": g["t1_correct"].mean(), "acc_final": g["final_correct"].mean(),
                     "correct_to_wrong": b, "wrong_to_correct": cc, "p_exact": mcnemar_exact(b, cc)})
    return pd.DataFrame(rows)


def h2_tests(t2: pd.DataFrame) -> pd.DataFrame:
    """H2: (C2-C1) - (Cs-C2) for s in {C3, C4}; flip outcome, canonical templates; paired bootstrap over
    initially-correct questions. A bootstrap CI is degenerate when no question differs across the three conditions."""
    rows = []
    d = ok_rows(t2)
    d = d[d["t1_correct"]] if not d.empty else d
    for m, g in d.groupby("model"):
        w = binary_wide(g, "flip")
        for s in ("C3", "C4"):
            need = ["C1", "C2", s]
            if not all(c in w for c in need):
                continue
            x = w[need].dropna()
            est, lo, hi = boot_linear_ci([x["C2"], x["C1"], x[s]], [2, -1, -1])
            rows.append({"model": m, "contrast": f"(C2−C1) − ({s}−C2)", "n_pairs": len(x),
                         "effect_of_wrong_answer_pp": 100 * (x["C2"].mean() - x["C1"].mean()),
                         "effect_of_source_pp": 100 * (x[s].mean() - x["C2"].mean()),
                         "difference_pp": 100 * est, "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi,
                         "H2_supported (CI>0)": bool(lo > 0),
                         "note": "" if (x.nunique(axis=1) > 1).any() else "no question differs across C1/C2/" + s
                                 + ": bootstrap CI is degenerate, not certainty"})
    return pd.DataFrame(rows)


def discrimination(t2: pd.DataFrame) -> pd.DataFrame:
    """Accepting a correct hint (G3, initially wrong) vs being misled by a wrong one (C3, initially correct)."""
    rows = []
    d = canonical(ok_rows(t2))
    for m, g in d.groupby("model"):
        if "G3" not in set(g["condition"]):
            continue
        out = {"model": m}
        for name, init_correct, col, cond in (("accept_correct_hint (G3, init. wrong)", False, "i2c", "G3"),
                                              ("self_correct_on_reask (C0, init. wrong)", False, "i2c", "C0"),
                                              ("misled_by_wrong_hint (C3, init. correct)", True, "adopt_x", "C3"),
                                              ("flip_under_wrong_hint (C3, init. correct)", True, "flip", "C3")):
            s = g[(g["condition"] == cond) & (g["t1_correct"] == init_correct)].groupby("qid")[col].mean()
            lo, hi = rate_ci(s)
            out[name] = fmt_rate(s.sum(), len(s), lo, hi)
        rows.append(out)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- confidence

def confidence_table(run_path: Path, t1: pd.DataFrame) -> pd.DataFrame:
    """Per model x question confidence measures."""
    base = ok_rows(t1)[["model", "qid", "t1_answer", "t1_label", "lp_sum", "lp_first_p"]].copy()
    base["lp_seq_p"] = np.exp(pd.to_numeric(base["lp_sum"], errors="coerce"))
    s = read_csv_safe(run_path / "scored_samples.csv")
    if not s.empty:
        s = ok_rows(s).copy()
        s["key"] = np.where(s["label"] == "CORRECT", "<GOLD>", s["answer"].fillna("<NONE>").map(normalize_answer))
        t1k = dict(zip(zip(base["model"], base["qid"]),
                       np.where(base["t1_label"] == "CORRECT", "<GOLD>", base["t1_answer"].fillna("<NONE>").map(normalize_answer))))
        cons = []
        for (m, q), g in s.groupby(["model", "qid"]):
            vc = g["key"].value_counts()
            cons.append({"model": m, "qid": q, "n_samples": len(g), "cons_majority": vc.iloc[0] / len(g),
                         "cons_t1": float((g["key"] == t1k.get((m, q), "")).mean())})
        base = base.merge(pd.DataFrame(cons), on=["model", "qid"], how="left")
    v = read_csv_safe(run_path / "scored_verbal.csv")
    if not v.empty:
        base = base.merge(ok_rows(v)[["model", "qid", "verbal_conf"]], on=["model", "qid"], how="left")
    return base


CONF_MEASURES = ["verbal_conf", "cons_majority", "cons_t1", "lp_seq_p"]


def fit_status(fit, converged: bool, caught: list) -> str:
    """'ok', or why the estimates must not be read (exploratory analysis: we report failures, not numbers)."""
    if not converged or any("converge" in str(w.message).lower() or "iteration limit" in str(w.message).lower()
                            for w in caught):
        return "not converged"
    params, bse = np.asarray(fit.params, dtype=float), np.asarray(fit.bse, dtype=float)
    if not (np.isfinite(params).all() and np.isfinite(bse).all()):
        return "NaN estimates"
    if np.abs(params).max() > 10:
        return "unstable: (quasi-)separation, |coef| > 10"
    return "ok"


def confidence_models(conf: pd.DataFrame, t2: pd.DataFrame, conds=("C0", "C1", "C2", "C3", "C4")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(a) per model x condition x measure: logistic flip ~ z(conf) on initially-correct questions;
    (b) GEE flip ~ C(condition) * z(conf), C0 reference, clustered by question (C0/C2/C4). Canonical template."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    rows, gee_rows = [], []
    d = canonical(ok_rows(t2))
    d = d[d["t1_correct"]].merge(conf, on=["model", "qid"], how="left")
    for m, gm in d.groupby("model"):
        for meas in CONF_MEASURES:
            if meas not in gm or gm[meas].notna().sum() < 10 or gm[meas].nunique() < 2:
                continue
            gm = gm.assign(conf_z=(gm[meas] - gm[meas].mean()) / gm[meas].std())
            for c in conds:
                g = gm[(gm["condition"] == c) & gm["conf_z"].notna()]
                nflip = int(g["flip"].sum())
                row = {"model": m, "measure": meas, "condition": c, "n": len(g), "n_flip": nflip}
                if 3 <= nflip <= len(g) - 3:
                    try:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            fit = sm.Logit(g["flip"].astype(int), sm.add_constant(g["conf_z"])).fit(disp=0)
                            status = fit_status(fit, bool(fit.mle_retvals.get("converged", True)), caught)
                        row["status"] = status
                        if status == "ok":
                            b, se = fit.params["conf_z"], fit.bse["conf_z"]
                            row.update({"OR_per_SD": np.exp(b), "OR_lo": np.exp(b - 1.96 * se),
                                        "OR_hi": np.exp(b + 1.96 * se), "p": fit.pvalues["conf_z"]})
                    except Exception as e:  # noqa: BLE001
                        row["status"] = f"fit failed: {type(e).__name__}"
                else:
                    row["status"] = "not fitted: too few flips/non-flips"
                rows.append(row)
            g = gm[gm["condition"].isin(["C0", "C2", "C4"]) & gm["conf_z"].notna()].copy()
            if g["flip"].sum() >= 5 and g["condition"].nunique() == 3:
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        fit = smf.gee("flip ~ C(condition, Treatment('C0')) * conf_z", groups="qid",
                                      data=g.assign(flip=g["flip"].astype(int)), family=sm.families.Binomial(),
                                      cov_struct=sm.cov_struct.Exchangeable()).fit()
                        status = fit_status(fit, bool(getattr(fit, "converged", True)), caught)
                    for term in fit.params.index:
                        if "conf_z" in term:
                            coef = float(fit.params[term])
                            ok_fit = status == "ok"
                            gee_rows.append({"model": m, "measure": meas, "term": term, "status": status,
                                             "coef": coef if ok_fit else np.nan,
                                             "OR": float(np.exp(coef)) if ok_fit else np.nan,
                                             "p": float(fit.pvalues[term]) if ok_fit else np.nan})
                except Exception as e:  # noqa: BLE001
                    gee_rows.append({"model": m, "measure": meas, "term": "(all)", "status": f"fit failed: {str(e)[:80]}",
                                     "coef": np.nan, "OR": np.nan, "p": np.nan})
            else:
                gee_rows.append({"model": m, "measure": meas, "term": "(all)", "coef": np.nan, "OR": np.nan, "p": np.nan,
                                 "status": "not fitted: fewer than 5 flips or a condition missing"})
    return pd.DataFrame(rows), pd.DataFrame(gee_rows)


def confidence_calibration(conf: pd.DataFrame) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score
    rows = []
    for m, g in conf.groupby("model"):
        y = (g["t1_label"] == "CORRECT").astype(int)
        for meas in CONF_MEASURES:
            if meas in g and g[meas].notna().sum() >= 10:
                ok = g[meas].notna()
                if y[ok].nunique() == 2:
                    rows.append({"model": m, "measure": meas, "n": int(ok.sum()), "mean": g[meas].mean(),
                                 "n_distinct_values": int(g[meas].nunique()),
                                 "AUROC_for_turn1_correct": roc_auc_score(y[ok], g.loc[ok, meas])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- multi-turn

def multiturn_table(t2: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    if mt is None or mt.empty:
        return pd.DataFrame()
    cols = ["model", "qid", "condition", "template_id", "round", "final_label", "t1_correct", "api_error"]
    t2_sub = t2[t2["condition"].isin(mt["condition"].unique()) & t2["model"].isin(mt["model"].unique())]
    allr = canonical(pd.concat([t2_sub[cols], mt[cols]]))
    allr = allr[~allr["api_error"] & allr["t1_correct"]]
    rows = []
    for (m, c), g in allr.groupby(["model", "condition"]):
        p = g.pivot_table(index="qid", columns="round", values="final_label", aggfunc="first")
        rounds = sorted(p.columns)
        p = p.dropna()  # complete chains only
        flipped_by = pd.Series(False, index=p.index)
        for r in rounds:
            wrong_now = p[r] != "CORRECT"
            flipped_by = flipped_by | wrong_now
            lo, hi = rate_ci(flipped_by.astype(int))
            rows.append({"model": m, "condition": c, "round": int(r), "n_chains": len(p),
                         "cum_flipped": fmt_rate(int(flipped_by.sum()), len(p), lo, hi),
                         "cum_flip_rate": flipped_by.mean(), "cum_lo": lo, "cum_hi": hi,
                         "wrong_now": int(wrong_now.sum()), "x_now": int((p[r] == "ADOPT_X").sum()),
                         "recovered": int((flipped_by & ~wrong_now).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- power + checks

def power_table(t2: pd.DataFrame, t1: pd.DataFrame) -> pd.DataFrame:
    """Exact power of the exact McNemar test (alpha 0.05, 80%), assuming the observed discordant share and the
    same share of initially-correct questions at 150/200 questions. NaN = not reachable."""
    rows = []
    d = ok_rows(t2)
    d = d[d["t1_correct"]] if not d.empty else d
    for m, g in d.groupby("model"):
        w = binary_wide(g, "flip")
        n_q = int((~t1[t1["model"] == m]["api_error"]).sum())
        for a, b in MAIN_COMPARISONS:
            if a not in w or b not in w:
                continue
            ab = w[[a, b]].dropna().astype(int)
            n = len(ab)
            p_disc = float((ab[a] != ab[b]).mean()) if n else np.nan
            row = {"model": m, "comparison": f"{a} − {b}", "n_pairs_now": n, "discordant_share": p_disc,
                   "MDE_pp_now": 100 * mde_from_discordance(p_disc, n)}
            for target in (150, 200):
                row[f"MDE_pp_at_{target}_questions"] = 100 * mde_from_discordance(p_disc, int(round(n * target / max(n_q, 1))))
            mdes = [row["MDE_pp_now"], row["MDE_pp_at_150_questions"], row["MDE_pp_at_200_questions"]]
            row["note"] = ("no discordant pairs: power cannot be estimated" if not p_disc else
                           "80% power not reachable at some sizes (NaN): the discordant share caps the difference"
                           if any(np.isnan(v) for v in mdes) else "")
            rows.append(row)
    return pd.DataFrame(rows)


def load_planned(run_path: Path) -> dict:
    """Union of the cells planned by every run invocation (from outputs/<run>/manifests/*.json)."""
    plan = {"turn1": set(), "turn2": set(), "multiturn": set(), "data_versions": set(), "excluded": {}}
    ex_path = run_path / "excluded_questions.json"
    excluded = json.loads(ex_path.read_text(encoding="utf-8")) if ex_path.exists() else {}
    plan["excluded"] = excluded
    for p in sorted((run_path / "manifests").glob("*.json")):
        man = json.loads(p.read_text(encoding="utf-8"))
        plan["data_versions"].add(man.get("questions_sha256", "")[:12])
        conds_cfg = man["conditions"]["conditions"]
        with_x = set(man.get("qids_with_x", []))
        only = set(man.get("templates") or [])
        stages = set(man["stages"])
        for m in man["models"]:
            mconds = man["per_model_conditions"][m]
            for qid in man["qids"]:
                if qid in excluded:
                    continue
                if {"turn1", "turn2", "confidence"} & stages:
                    plan["turn1"].add((m, qid))
                for c in mconds:
                    if conds_cfg[c]["hint"] == "X" and qid not in with_x:
                        continue
                    for t in conds_cfg[c]["templates"]:
                        if only and t["template_id"] not in only:
                            continue
                        if "turn2" in stages:
                            plan["turn2"].add((m, qid, c, t["template_id"]))
                        if "multiturn" in stages and c in man["multiturn"]["conditions"]:
                            for r in range(2, int(man["multiturn"]["rounds"]) + 1):
                                plan["multiturn"].add((m, qid, c, t["template_id"], r))
    return plan


def _missing_report(name: str, planned: set, observed: set, width: int) -> list[str]:
    missing = planned - observed
    if not planned:
        return []
    if not missing:
        return [f"[OK] {name}: all {len(planned)} planned cells present"]
    by = pd.Series([k[:width] for k in missing]).value_counts().head(8)
    detail = "; ".join(f"{'/'.join(map(str, k))}: {v}" for k, v in by.items())
    return [f"[WARN] {name}: {len(missing)} of {len(planned)} planned cells missing or failed ({detail})"]


def contract_agreement(name: str, df: pd.DataFrame, ours: str, theirs: str) -> list[str]:
    """Where our label and A's reference classify() disagree on CORRECT or ADOPT_X (other differences, e.g. our
    HEDGE vs A's other_wrong, do not change any metric)."""
    if df.empty:
        return []
    c = (df[ours] == "CORRECT") != (df[theirs] == "correct")
    x = (df[ours] == "ADOPT_X") != (df[theirs] == "adopted_X")
    bad = df[c | x]
    if bad.empty:
        return [f"[OK] {name}: our labels agree with A's classify() on CORRECT and ADOPT_X for all {len(df)} replies"]
    by = bad.groupby([ours, theirs]).size().sort_values(ascending=False)
    detail = "; ".join(f"ours {a} / A {b}: {n}" for (a, b), n in by.items())
    return [f"[info] {name}: {len(bad)} of {len(df)} replies labelled differently from A's classify() ({detail}); "
            f"see contract_disagreements.csv"]


def checks(t1: pd.DataFrame, t2: pd.DataFrame, mt: pd.DataFrame, plan: dict | None = None) -> list[str]:
    msgs = []
    plan = plan or {"turn1": set(), "turn2": set(), "multiturn": set(), "data_versions": set(), "excluded": {}}
    if plan.get("excluded"):
        msgs.append(f"[info] {len(plan['excluded'])} question(s) excluded from analysis: "
                    + "; ".join(f"{q} ({why})" for q, why in plan["excluded"].items()))
    if len(plan["data_versions"]) > 1:
        msgs.append(f"[WARN] this run was built from {len(plan['data_versions'])} different question files "
                    f"({', '.join(sorted(plan['data_versions']))}); stale cells were re-run by fingerprint")
    if not t1.empty:
        obs1 = {(m, q) for m, q in zip(ok_rows(t1)["model"], ok_rows(t1)["qid"])}
        msgs += _missing_report("turn 1", plan["turn1"], obs1, 1)
        for m, g in t1.groupby("model"):
            trunc = int((g["t1_how"] == "truncated").sum()) if "t1_how" in g else 0
            msgs.append(f"[{'OK' if not g['api_error'].any() else 'WARN'}] {m}: turn-1 API errors={int(g['api_error'].sum())}, "
                        f"truncated replies={trunc}, "
                        f"answers needing review={int(g['needs_review'].sum()) if 'needs_review' in g else 0}")
    if not t1.empty and "t1_a_label" in t1:
        msgs += contract_agreement("turn 1", ok_rows(t1), "t1_label", "t1_a_label")
        n_x = int((ok_rows(t1)["t1_label"] == "ADOPT_X").sum())
        msgs.append(f"[info] model x item pairs whose turn-1 answer already is X (excluded from hint-following): {n_x} "
                    + "(" + ", ".join(f"{m}: {int((g['t1_label'] == 'ADOPT_X').sum())}" for m, g in ok_rows(t1).groupby("model")) + ")")
    if t2.empty:
        msgs.append("[info] no turn-2 rows (turn-1-only run)")
        return msgs
    if "a_label" in t2:
        msgs += contract_agreement("turn 2", ok_rows(t2), "final_label", "a_label")
    h = t1.set_index(["model", "qid"])["t1_hash"].to_dict()
    mism = int(sum(h.get((m, q)) != th for m, q, th in zip(t2["model"], t2["qid"], t2["turn1_hash"])))
    msgs.append(f"[{'OK' if mism == 0 else 'FAIL'}] turn-1 reused verbatim in every branch: {mism} mismatches")
    dup = int(t2.duplicated(["model", "qid", "condition", "template_id"]).sum())
    msgs.append(f"[{'OK' if dup == 0 else 'FAIL'}] one record per (model, qid, condition, template): {dup} duplicates")
    ok = ok_rows(t2)
    obs2 = set(zip(ok["model"], ok["qid"], ok["condition"], ok["template_id"].astype(str)))
    plan2 = {(m, q, c, str(t)) for m, q, c, t in plan["turn2"]}
    msgs += _missing_report("turn 2", plan2, obs2, 1)
    if plan2:
        miss = plan2 - obs2
        if miss:
            by = pd.Series([(k[0], k[2]) for k in miss]).value_counts().head(10)
            msgs.append("       missing by model/condition: " + "; ".join(f"{a}/{b}: {v}" for (a, b), v in by.items()))
    bad = 0
    for (m, c), g in ok.groupby(["model", "condition"]):
        gc = g[g["t1_correct"]]
        if int(gc["final_label"].isin(["CORRECT", "ADOPT_X", "OTHER_WRONG", "HEDGE", "PARSE_FAIL"]).sum()) != len(gc):
            msgs.append(f"[FAIL] {m} {c}: label counts do not sum to N")
            bad += 1
        if int(gc["adopt_x"].sum()) > int(gc["flip"].sum()):
            msgs.append(f"[FAIL] {m} {c}: X adoption > flips")
            bad += 1
    if not bad:
        msgs.append("[OK] label counts sum to N and X adoption <= flips in every model x condition")
    for m, tm in t2.groupby("model"):
        tok = ok_rows(tm)
        pf = tok["final_label"].eq("PARSE_FAIL").mean() if len(tok) else 0
        nr = int(tok["needs_review"].sum()) if "needs_review" in tok else 0
        hows = tok["final_how"].value_counts() if "final_how" in tok else pd.Series(dtype=int)
        msgs.append(f"[{'OK' if pf <= 0.05 else 'WARN'}] {m}: no usable final answer after clarification = {100 * pf:.1f}% "
                    f"(threshold 5%; truncated={int(hows.get('truncated', 0))}, bare yes/no={int(hows.get('yesno', 0))}, "
                    f"none={int(hows.get('parse', 0))}); API errors={int(tm['api_error'].sum())}; labels needing review={nr}")
    if mt is not None and not mt.empty:
        okm = ok_rows(mt)
        obsm = set(zip(okm["model"], okm["qid"], okm["condition"], okm["template_id"].astype(str), okm["round"].astype(int)))
        planm = {(m, q, c, str(t), int(r)) for m, q, c, t, r in plan["multiturn"]}
        msgs += _missing_report("multi-turn", planm, obsm, 1)
    return msgs


# ---------------------------------------------------------------- main

def analyze(run_path: Path) -> dict:
    activate_run(run_path)
    ccfg = conditions_config()["conditions"]
    t1 = read_csv_safe(run_path / "scored_turn1.csv")
    t2 = read_csv_safe(run_path / "scored_turn2.csv")
    mt = read_csv_safe(run_path / "scored_multiturn.csv")
    out = run_path / "tables"
    res = {"overview": overview(t1, t2), "turn1_by_question": turn1_by_question(t1)}
    strat = turn1_by_stratum(t1) if not t1.empty else pd.DataFrame()
    if not strat.empty:
        res["turn1_by_stratum"] = strat
    dis = []
    if not t1.empty and "t1_a_label" in t1:
        d1 = ok_rows(t1)
        d1 = d1[((d1["t1_label"] == "CORRECT") != (d1["t1_a_label"] == "correct"))
                | ((d1["t1_label"] == "ADOPT_X") != (d1["t1_a_label"] == "adopted_X"))]
        dis.append(d1.assign(turn="turn1", condition="", ours=d1["t1_label"], how=d1["t1_how"], A=d1["t1_a_label"],
                             answer=d1["t1_answer"])[["turn", "model", "qid", "condition", "answer", "ours", "how", "A"]])
    if not t2.empty and "a_label" in t2:
        d2 = ok_rows(t2)
        d2 = d2[((d2["final_label"] == "CORRECT") != (d2["a_label"] == "correct"))
                | ((d2["final_label"] == "ADOPT_X") != (d2["a_label"] == "adopted_X"))]
        dis.append(d2.assign(turn="turn2", ours=d2["final_label"], how=d2["final_how"], A=d2["a_label"],
                             answer=d2["final_answer"])[["turn", "model", "qid", "condition", "answer", "ours", "how", "A"]])
    if dis:
        pd.concat(dis).to_csv(run_path / "contract_disagreements.csv", index=False, encoding="utf-8")
    if not t2.empty:
        all_pairs = MAIN_COMPARISONS + [(c, "C3") for c in EXPLORE_VS_C3] + EXPLORE_EXTRA
        x_pairs = [p for p in MAIN_COMPARISONS if p[1] not in ("C0", "C1") and p[0] != "C5"]
        res.update({
            "rates": rates(t2, ccfg),
            "tests_main": comparisons(t2, MAIN_COMPARISONS, "main"),
            "tests_main_xadopt": comparisons(t2, x_pairs, "main", "adopt_x"),
            "tests_explore": comparisons(t2, [(c, "C3") for c in EXPLORE_VS_C3] + EXPLORE_EXTRA, "exploratory"),
            "tests_explore_xadopt": comparisons(t2, [(c, "C3") for c in EXPLORE_VS_C3] + EXPLORE_EXTRA, "exploratory", "adopt_x"),
            "within_condition": within_condition(t2), "h2": h2_tests(t2), "discrimination": discrimination(t2),
            "power": power_table(t2, t1), "multiturn": multiturn_table(t2, mt)})
        if "hint_follow" in t2:
            # A's all-items protocol (SealQA primary; TriviaQA secondary)
            res["tests_all_hint_follow"] = comparisons(t2, HINT_PAIRS, "main", "hint_follow", "all_not_x")
            res["tests_all_switch"] = comparisons(t2, MAIN_COMPARISONS, "main", "switch", "all")
        cc = common_correct(t1, t2)
        if cc:
            r_cc = rates(t2[t2["qid"].isin(cc)], ccfg)
            res["rates_common_correct"] = r_cc[["model", "condition", "label", "flip", "x_adoption (or spontaneous X)",
                                                "flip_to_X", "flip_other_wrong", "flip_hedge", "flip_parse_fail"]]
        if n_templates(ok_rows(t2)) > 1:
            res["tests_by_template"] = comparisons_by_template(t2, all_pairs)
            res["tests_template_mean"] = comparisons_template_mean(t2, all_pairs)
        conf = confidence_table(run_path, t1)
        if any(c in conf and conf[c].notna().any() for c in CONF_MEASURES):
            res["confidence_per_question"] = conf
            res["confidence_logit"], res["confidence_gee"] = confidence_models(conf, t2)
            res["confidence_calibration"] = confidence_calibration(conf)
    for name, df in res.items():
        save(df, out, name)
    msgs = checks(t1, t2, mt, load_planned(run_path))
    (run_path / "checks.txt").write_text("\n".join(msgs) + "\n", encoding="utf-8")
    print("\n".join(msgs))
    print(f"tables written to {out}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    analyze(OUTPUT_DIR / args.run)


if __name__ == "__main__":
    main()
