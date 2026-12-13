from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from routeguard import evaluate_cascade, fit_threshold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILD, RESULTS = ROOT / "build", ROOT / "results"
LLM_COST_USD = 0.2273
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"


def load():
    labels = json.loads((BUILD / "clinc_labels.json").read_text())
    d = np.load(BUILD / "clinc_small.npz")
    llm = np.zeros(len(d["y_test"]), int)
    for line in (BUILD / "clinc_llm_nova_lite.jsonl").read_text().splitlines():
        r = json.loads(line)
        llm[r["i"]] = labels.index(r["label"])
    return labels, d, llm


def main() -> None:
    labels, d, llm = load()
    conf, small, y = d["conf_test"], d["pred_test"], d["y_test"]
    per_query = LLM_COST_USD / len(y)
    oos = labels.index("oos")
    out = {
        "llm_only_accuracy": float(np.mean(llm == y)),
        "small_only_accuracy": float(np.mean(small == y)),
        "llm_cost_per_1k_queries_usd": per_query * 1000,
        "oos_recall": {"llm": float(np.mean(llm[y == oos] == oos)), "small": float(np.mean(small[y == oos] == oos))},
        "official_split": [],
        "recalibrated": [],
    }
    for a in (0.01, 0.02, 0.03, 0.05):
        t = fit_threshold(d["conf_cal"], d["pred_cal"] == d["y_cal"], alpha=a, delta=0.1)
        out["official_split"].append({"alpha": a, **evaluate_cascade(conf, small, llm, y, t, 0.0, per_query)})
        rng, res = np.random.default_rng(0), []
        for _ in range(200):
            idx = rng.permutation(len(y))
            c, e = idx[: len(y) // 2], idx[len(y) // 2:]
            t = fit_threshold(conf[c], small[c] == y[c], alpha=a, delta=0.1)
            res.append(evaluate_cascade(conf[e], small[e], llm[e], y[e], t, 0.0, per_query))
        summary = {k: float(np.mean([r[k] for r in res])) for k in ("deferral_rate", "accuracy", "small_error_on_accepted")}
        summary["exceed_rate"] = float(np.mean([r["small_error_on_accepted"] > a for r in res]))
        out["recalibrated"].append({"alpha": a, **summary})
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "cascade.json").write_text(json.dumps(out, indent=2))

    sweep = np.quantile(conf, np.linspace(0, 1, 101))
    curve = [evaluate_cascade(conf, small, llm, y, t, 0.0, 1.0) for t in sweep]
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    ax.plot([c["deferral_rate"] * 100 for c in curve], [c["accuracy"] * 100 for c in curve], color=BLUE, linewidth=2, label="Cascade (any threshold)")
    for r in out["recalibrated"]:
        x, yv = r["deferral_rate"] * 100, r["accuracy"] * 100
        ax.plot([x], [yv], marker="o", markersize=7, color=BLUE, markeredgecolor="white", markeredgewidth=2, zorder=3)
        offset = {0.05: (-58, -16), 0.03: (-10, 10), 0.02: (8, -2), 0.01: (8, -4)}[r["alpha"]]
        ax.annotate(f"α = {r['alpha']}", (x, yv), xytext=offset, textcoords="offset points", fontsize=9, color=INK)
    ax.plot([0], [out["small_only_accuracy"] * 100], marker="s", markersize=8, color=INK)
    ax.annotate("Small model only", (0, out["small_only_accuracy"] * 100), xytext=(8, -4), textcoords="offset points", fontsize=9, color=INK)
    ax.plot([100], [out["llm_only_accuracy"] * 100], marker="s", markersize=8, color=ORANGE)
    ax.annotate("LLM only (Nova Lite)", (100, out["llm_only_accuracy"] * 100), xytext=(-118, 8), textcoords="offset points", fontsize=9, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel("Share of queries sent to the LLM (%)", color=MUTED)
    ax.set_ylabel("Accuracy (%)", color=MUTED)
    ax.set_title("CLINC150 intents: a guaranteed cascade beats both models alone\nDots: thresholds calibrated on recent traffic for each target error α (mean of 200 splits)", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "cascade_accuracy_vs_llm_share.png", facecolor="white")
    print(json.dumps({k: v for k, v in out.items() if k != "official_split"}, indent=1))


if __name__ == "__main__":
    main()
