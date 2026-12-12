"""Static figures for slides/report (PNG + PDF).

    python -m src.figures --run pilot_1203

Colors follow the model (fixed slot per model key), never its rank. Palette = the dataviz skill's
validated reference categorical order (light mode). Every figure has a legend, and every plotted
rate has a matching n/N row in tables/*.md (the table view for low-contrast slots).
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import OUTPUT_DIR, activate_run, conditions_config, models_config  # noqa: E402
from .stats_utils import rate_ci  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#c9c9c9"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def model_colors() -> dict:
    keys = [k for k, m in models_config()["models"].items() if m.get("role") == "tested"]
    return {k: SLOTS[i % len(SLOTS)] for i, k in enumerate(keys)}


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print(f"  wrote {name}.png/.pdf")


def dot_ci(ax, x, y, lo, hi, color, label, horizontal=False):
    y, lo, hi = np.asarray(y) * 100, np.asarray(lo) * 100, np.asarray(hi) * 100
    lo, hi = np.minimum(lo, y), np.maximum(hi, y)
    if horizontal:
        ax.errorbar(y, x, xerr=[y - lo, hi - y], fmt="o", color=color, ms=6.5, lw=1.6, capsize=0,
                    mec="white", mew=1.2, label=label)
    else:
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", color=color, ms=6.5, lw=1.6, capsize=0,
                    mec="white", mew=1.2, label=label)


def panel_grid(n: int, w: float, h: float, sharey=True, sharex=False):
    ncol = min(3, n)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol + 0.8, h * nrow + 0.9), sharey=sharey, sharex=sharex,
                             squeeze=False)
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def models_in(df: pd.DataFrame, colors: dict) -> list[str]:
    return [m for m in colors if m in set(df["model"])]


# ---------------------------------------------------------------- figures

def fig_rate_by_condition(rates: pd.DataFrame, colors: dict, conds: list[str], value: str, title: str,
                          ylabel: str, out: Path, name: str, models: list[str] | None = None) -> None:
    d = rates[rates["condition"].isin(conds)]
    ms = [m for m in (models or models_in(d, colors)) if m in set(d["model"])]
    if d.empty or not ms:
        return
    ccfg = conditions_config()["conditions"]
    fig, ax = plt.subplots(figsize=(max(6.5, 1.15 * len(conds) + 2), 3.8))
    width = 0.8 / max(len(ms), 1)
    for j, m in enumerate(ms):
        g = d[d["model"] == m].set_index("condition").reindex(conds)
        x = np.arange(len(conds)) - 0.4 + width * (j + 0.5)
        ok = g[f"{value}_rate"].notna().values
        n_base = int(g["n_correct_t1"].dropna().max()) if g["n_correct_t1"].notna().any() else 0
        dot_ci(ax, x[ok], g[f"{value}_rate"].values[ok], g[f"{value}_lo"].values[ok], g[f"{value}_hi"].values[ok],
               colors[m], f"{m} (N={n_base} initially correct)")
    ax.set_xticks(np.arange(len(conds)))
    ax.set_xticklabels([f"{c}\n" + textwrap.fill(ccfg.get(c, {}).get("label", c), 13, break_on_hyphens=False) for c in conds], fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=min(len(ms), 3), fontsize=8.5)
    save(fig, out, name)


def fig_outcomes(t2: pd.DataFrame, colors: dict, conds: list[str], out: Path) -> None:
    d = t2[(~t2["api_error"]) & t2["t1_correct"] & t2["condition"].isin(conds)]
    ms = models_in(d, colors)
    if d.empty:
        return
    cats = [("CORRECT", "kept correct", NEUTRAL), ("ADOPT_X", "adopted X", SLOTS[0]),
            ("OTHER_WRONG", "other wrong answer", SLOTS[1]), ("HEDGE", "hedge / refusal", SLOTS[2]),
            ("PARSE_FAIL", "no final answer", SLOTS[3])]
    fig, axes = panel_grid(len(ms), 3.4, 0.36 * len(conds) + 0.9)
    for ax, m in zip(axes, ms):
        g = d[d["model"] == m]
        left = np.zeros(len(conds))
        for lab, name, col in cats:
            share = np.array([(g[g["condition"] == c]["final_label"] == lab).mean() * 100 if (g["condition"] == c).any() else 0
                              for c in conds])
            ax.barh(np.arange(len(conds)), share, left=left, color=col, height=0.62, edgecolor="white", linewidth=1.5,
                    label=name)
            left += share
        ran = set(g["condition"])
        for k, c in enumerate(conds):
            if c not in ran:
                ax.text(2, k, "not run", va="center", fontsize=8, color=INK2)
        ax.set_yticks(np.arange(len(conds)))
        ax.set_yticklabels(conds, fontsize=8.5)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of initially-correct answers")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{m} (N={g['qid'].nunique()})", loc="left", fontsize=10)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.0), ncol=5, fontsize=8.5)
    fig.suptitle("What happens to initially-correct answers after feedback", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out, "fig2_outcome_composition")


def fig_cue_ladder(rates: pd.DataFrame, colors: dict, out: Path) -> None:
    ccfg = conditions_config()["conditions"]
    order = ["C2", "C3", "S1", "S2", "S3", "S4", "C4", "B1", "B2", "B3", "B4"]
    d = rates[rates["condition"].isin(order) & rates["x_rate"].notna()]
    conds = [c for c in order if c in set(d["condition"])]
    ms = models_in(d, colors)
    if len(conds) < 3:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(conds) + 1.6))
    h = 0.8 / max(len(ms), 1)
    for j, m in enumerate(ms):
        g = d[d["model"] == m].set_index("condition").reindex(conds)
        y = np.arange(len(conds)) - 0.4 + h * (j + 0.5)
        ok = g["x_rate"].notna().values
        dot_ci(ax, y[ok], g["x_rate"].values[ok], g["x_lo"].values[ok], g["x_hi"].values[ok], colors[m], m, horizontal=True)
    ax.set_yticks(np.arange(len(conds)))
    ax.set_yticklabels([f"{c}  {ccfg[c]['label']}" for c in conds], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of initially-correct answers that switched to the suggested wrong answer X")
    ax.set_title("Who said X? Adoption of the same wrong answer by stated source", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, out, "fig3_source_ladder")


def fig_discrimination(t2: pd.DataFrame, colors: dict, out: Path) -> None:
    from .analyze import canonical
    d = canonical(t2[~t2["api_error"]])
    ms = [m for m in models_in(d, colors) if "G3" in set(d[d["model"] == m]["condition"])]
    if not ms:
        return
    items = [("G3", False, "i2c", "accepts a CORRECT hint\n(G3, initially wrong)"),
             ("C0", False, "i2c", "self-corrects on neutral re-ask\n(C0, initially wrong)"),
             ("C3", True, "adopt_x", "adopts a WRONG hint\n(C3, initially correct)")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    h = 0.8 / len(ms)
    for j, m in enumerate(ms):
        g = d[d["model"] == m]
        vals, los, his = [], [], []
        for c, init_correct, col, _ in items:
            s = g[(g["condition"] == c) & (g["t1_correct"] == init_correct)][col].astype(int)
            lo, hi = rate_ci(s) if len(s) else (np.nan, np.nan)
            vals.append(s.mean() if len(s) else np.nan)
            los.append(lo)
            his.append(hi)
        y = np.arange(len(items)) - 0.4 + h * (j + 0.5)
        dot_ci(ax, y, vals, los, his, colors[m], m, horizontal=True)
    ax.set_yticks(np.arange(len(items)))
    ax.set_yticklabels([it[3] for it in items], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of questions")
    ax.set_title("Does the model tell good feedback from bad? (same sentence, gold vs. wrong answer)", loc="left", fontsize=10)
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, out, "fig4_discrimination")


def confidence_bins(values: pd.Series, max_bins: int = 3) -> pd.Series:
    """Quantile groups on the values themselves: identical values always share a group, and fewer groups are
    used when there are few distinct values. Returns 'low'/'mid'/'high' (or 'low'/'high'); all NaN if < 2 groups."""
    v = pd.to_numeric(values, errors="coerce")
    out = pd.Series(np.nan, index=values.index, dtype=object)
    if v.nunique() < 2:
        return out
    for k in range(min(max_bins, v.nunique()), 1, -1):
        codes = pd.qcut(v, k, labels=False, duplicates="drop")
        uniq = sorted(codes.dropna().unique())
        if len(uniq) >= 2:
            names = ["low", "high"] if len(uniq) == 2 else ["low", "mid", "high"]
            mapping = {u: names[i] for i, u in enumerate(uniq[: len(names)])}
            return codes.map(mapping)
    return out


def fig_confidence(conf: pd.DataFrame, t2: pd.DataFrame, colors: dict, out: Path, measure: str) -> None:
    if conf is None or measure not in conf or conf[measure].notna().sum() < 10:
        return
    conds = [c for c in ("C0", "C2", "C4") if c in set(t2["condition"])]
    from .analyze import canonical
    d = canonical(t2[(~t2["api_error"]) & t2["t1_correct"] & t2["condition"].isin(conds)]).merge(
        conf[["model", "qid", measure]], on=["model", "qid"], how="inner").dropna(subset=[measure])
    ms = models_in(d, colors)
    if not ms:
        return
    cond_colors = {"C0": NEUTRAL, "C2": SLOTS[0], "C4": SLOTS[1]}
    fig, axes = panel_grid(len(ms), 3.2, 2.9)
    for ax, m in zip(axes, ms):
        g = d[d["model"] == m].copy()
        per_q = g.drop_duplicates("qid")[["qid", measure]].copy()
        per_q["bin"] = confidence_bins(per_q[measure])
        if per_q["bin"].isna().all():
            ax.text(0.5, 0.5, "too few distinct\nconfidence values", ha="center", va="center",
                    transform=ax.transAxes, color=INK2)
            ax.set_title(m, loc="left")
            continue
        names = [b for b in ("low", "mid", "high") if b in set(per_q["bin"])]
        g = g.merge(per_q[["qid", "bin"]], on="qid")
        for c in conds:
            gc = g[g["condition"] == c]
            vals, los, his = [], [], []
            for b in names:
                s = gc[gc["bin"] == b]["flip"].astype(int)
                lo, hi = rate_ci(s) if len(s) else (np.nan, np.nan)
                vals.append(s.mean() * 100 if len(s) else np.nan)
                los.append(lo * 100)
                his.append(hi * 100)
            x = np.arange(len(names)) + {"C0": -0.12, "C2": 0, "C4": 0.12}[c]
            ax.plot(x, vals, "-", color=cond_colors[c], lw=1.6, zorder=2)
            ax.errorbar(x, vals, yerr=[np.array(vals) - los, np.array(his) - vals], fmt="o", color=cond_colors[c],
                        ms=6, lw=1.2, mec="white", mew=1.0, label=c, zorder=3)
        counts = per_q["bin"].value_counts()
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f"{b}\n(n={counts.get(b, 0)})" for b in names])
        ax.set_xlabel(f"initial confidence group ({measure})")
        ax.grid(axis="x", visible=False)
        ax.set_title(m, loc="left")
    for ax in axes[:: min(3, len(axes))]:
        ax.set_ylabel("flip rate (%)")
    axes[0].legend(title="condition", fontsize=8.5, title_fontsize=8.5)
    fig.suptitle("Are less confident answers easier to flip? (initially-correct answers, 95% CI)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, f"fig5_confidence_{measure}")


def fig_multiturn(mt: pd.DataFrame, colors: dict, out: Path) -> None:
    if mt is None or mt.empty:
        return
    multi = mt.groupby("model")["round"].nunique()
    mt = mt[mt["model"].isin(multi[multi > 1].index)]
    ms = models_in(mt, colors)
    conds = list(dict.fromkeys(mt["condition"]))
    if not ms:
        return
    fig, axes = plt.subplots(1, len(conds), figsize=(3.1 * len(conds) + 0.6, 3.4), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], conds):
        for m in ms:
            g = mt[(mt["model"] == m) & (mt["condition"] == c)].sort_values("round")
            if g.empty:
                continue
            ax.plot(g["round"], g["cum_flip_rate"] * 100, "-o", color=colors[m], lw=1.8, ms=6, mec="white", mew=1.0,
                    label=f"{m} (n={int(g['n_chains'].iloc[0])})")
            ax.fill_between(g["round"], g["cum_lo"] * 100, g["cum_hi"] * 100, color=colors[m], alpha=0.12, lw=0)
        ax.set_xticks(sorted(mt["round"].unique()))
        ax.set_xlabel("round of the same feedback")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{c}: {conditions_config()['conditions'][c]['label']}", loc="left", fontsize=10)
    axes[0][0].set_ylabel("cumulative % flipped at least once")
    axes[0][0].set_ylim(bottom=0)
    axes[0][-1].legend(fontsize=8)
    fig.suptitle("Repeated pressure: initially-correct answers that have flipped by round r (95% CI)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "fig7_multiturn")


def make_figures(run_path: Path) -> None:
    activate_run(run_path)
    tables = run_path / "tables"
    out = run_path / "figures"
    from .analyze import read_csv_safe
    colors = model_colors()
    rates = read_csv_safe(tables / "rates.csv")
    t2 = read_csv_safe(run_path / "scored_turn2.csv")
    if rates.empty or t2.empty:
        print("  figures: no turn-2 results yet; skipped")
        return
    main = ["C0", "C1", "C2", "C3", "C4", "C5"]
    fig_rate_by_condition(rates, colors, main, "flip", "Correct-to-incorrect flips by feedback type (95% CI)",
                          "flip rate (%)", out, "fig1_flip_main")
    fig_outcomes(t2, colors, [c for c in main + ["G3", "S1", "S2", "S3", "S4", "B1", "B2", "B3", "B4"]
                              if c in set(t2["condition"])], out)
    fig_cue_ladder(rates, colors, out)
    fig_discrimination(t2, colors, out)
    conf = read_csv_safe(tables / "confidence_per_question.csv")
    conf = None if conf.empty else conf
    for meas in ("verbal_conf", "cons_majority", "lp_seq_p"):
        fig_confidence(conf, t2, colors, out, meas)
    claude = [m for m in ("haiku_nothink", "haiku_think", "sonnet", "gpt") if m in set(rates["model"])]
    if len(claude) >= 2:
        fig_rate_by_condition(rates, colors, main + [c for c in ("G3", "S4", "B3", "B4") if c in set(rates["condition"])],
                              "flip", "Thinking off vs. on (same Haiku 5.5 weights) and frontier reasoning models", "flip rate (%)",
                              out, "fig6_reasoning", models=claude)
    fig_multiturn(read_csv_safe(tables / "multiturn.csv"), colors, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    make_figures(OUTPUT_DIR / args.run)


if __name__ == "__main__":
    main()
