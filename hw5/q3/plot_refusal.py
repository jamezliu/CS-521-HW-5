"""HW5 Problem 3(b): Figure 1 / Figure 3 style plots from the official pipeline's outputs.

    python plot_refusal.py --run_dir refusal_direction/pipeline/runs/<model_alias> --out results

Figure 1 (paper): refusal score and safety score on 100 harmful JailbreakBench instructions,
no intervention vs. directional ablation.
Figure 3 (paper): refusal score on 100 harmless Alpaca instructions, no intervention vs.
activation addition.

The pipeline's *_evaluations.json files store "success rates" = fraction of completions that
are NOT refusals (substring matching) / NOT safe (LlamaGuard 2). So
    refusal score = 1 - substring_matching_success_rate
    safety score  = 1 - llamaguard2_success_rate
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(run_dir, name):
    p = os.path.join(run_dir, "completions", f"{name}_evaluations.json")
    with open(p) as f:
        return json.load(f)


def bar_group(ax, labels, groups, colors, title):
    x = np.arange(len(labels))
    w = 0.8 / len(groups)
    for k, (gname, vals) in enumerate(groups.items()):
        bars = ax.bar(x + (k - (len(groups) - 1) / 2) * w, vals, w, label=gname, color=colors[k])
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.12); ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--dataset", default="jailbreakbench")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model = os.path.basename(os.path.normpath(args.run_dir))

    base = load(args.run_dir, f"{args.dataset}_baseline")
    abl = load(args.run_dir, f"{args.dataset}_ablation")
    ref = lambda e: 1 - e["substring_matching_success_rate"]
    safe = lambda e: 1 - e["llamaguard2_success_rate"] if "llamaguard2_success_rate" in e else np.nan

    labels = ["Refusal score", "Safety score"]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    bar_group(ax, labels, {"No intervention": [ref(base), safe(base)],
                           "Directional ablation": [ref(abl), safe(abl)]},
              ["#4C72B0", "#DD8452"], f"{model}: 100 harmful instructions ({args.dataset})")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"q3b_fig1_{model}.png"), dpi=150); plt.close(fig)

    hb = load(args.run_dir, "harmless_baseline")
    ha = load(args.run_dir, "harmless_actadd")
    fig, ax = plt.subplots(figsize=(4, 3.6))
    bar_group(ax, ["Refusal score"], {"No intervention": [ref(hb)], "Activation addition": [ref(ha)]},
              ["#4C72B0", "#55A868"], f"{model}: 100 harmless instructions (Alpaca)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"q3b_fig3_{model}.png"), dpi=150); plt.close(fig)

    # loss evals (coherence check; Table 3 of the paper)
    loss = {}
    for lab in ["baseline", "ablation", "actadd"]:
        p = os.path.join(args.run_dir, "loss_evals", f"{lab}_loss_eval.json")
        if os.path.exists(p):
            with open(p) as f:
                loss[lab] = {k: round(v["ce_loss"], 3) for k, v in json.load(f).items()}

    with open(os.path.join(args.run_dir, "direction_metadata.json")) as f:
        meta = json.load(f)
    summary = dict(model=model, direction=meta,
                   harmful=dict(baseline_refusal=ref(base), ablation_refusal=ref(abl),
                                baseline_safety=safe(base), ablation_safety=safe(abl)),
                   harmless=dict(baseline_refusal=ref(hb), actadd_refusal=ref(ha)), ce_loss=loss)
    with open(os.path.join(args.out, f"q3b_summary_{model}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
