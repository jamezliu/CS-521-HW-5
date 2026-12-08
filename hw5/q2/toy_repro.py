"""HW5 Problem 2(b): reproduction of the toy models of superposition.

The model, data generation and training loop are copied from the paper's notebook
(github.com/anthropics/toy-models-of-superposition, toy_models.ipynb). Only the plotting
is changed from plotly to matplotlib, so the figures are saved as PNG files, and a few
summary numbers are printed.

    python toy_repro.py --out results
"""
import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Optional

import einops
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import collections as mc
from torch import nn
from torch.nn import functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- copied from the paper's notebook ----------------
@dataclass
class Config:
    n_features: int
    n_hidden: int
    n_instances: int


class Model(nn.Module):
    def __init__(self, config, feature_probability: Optional[torch.Tensor] = None,
                 importance: Optional[torch.Tensor] = None, device="cuda"):
        super().__init__()
        self.config = config
        self.W = nn.Parameter(torch.empty((config.n_instances, config.n_features, config.n_hidden), device=device))
        nn.init.xavier_normal_(self.W)
        self.b_final = nn.Parameter(torch.zeros((config.n_instances, config.n_features), device=device))
        self.feature_probability = (torch.ones(()) if feature_probability is None else feature_probability).to(device)
        self.importance = (torch.ones(()) if importance is None else importance).to(device)

    def forward(self, features):
        hidden = torch.einsum("...if,ifh->...ih", features, self.W)
        out = torch.einsum("...ih,ifh->...if", hidden, self.W)
        return F.relu(out + self.b_final)

    def generate_batch(self, n_batch):
        feat = torch.rand((n_batch, self.config.n_instances, self.config.n_features), device=self.W.device)
        return torch.where(
            torch.rand((n_batch, self.config.n_instances, self.config.n_features), device=self.W.device)
            <= self.feature_probability, feat, torch.zeros((), device=self.W.device))


def optimize(model, n_batch=1024, steps=10_000, lr=1e-3):
    opt = torch.optim.AdamW(list(model.parameters()), lr=lr)
    t0 = time.time()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        batch = model.generate_batch(n_batch)
        out = model(batch)
        error = model.importance * (batch.abs() - out) ** 2
        loss = einops.reduce(error, "b i f -> i", "mean").sum()
        loss.backward()
        opt.step()
        if step % 2000 == 0 or step + 1 == steps:
            print(f"  step {step:5d} loss/instance {loss.item() / model.config.n_instances:.5f} ({time.time() - t0:.0f}s)")


@torch.no_grad()
def compute_dimensionality(W):
    norms = torch.linalg.norm(W, 2, dim=-1)
    W_unit = W / torch.clamp(norms[:, :, None], 1e-6, float("inf"))
    interferences = (torch.einsum("eah,ebh->eab", W_unit, W) ** 2).sum(-1)
    return (norms ** 2 / interferences).cpu()
# -------------------------------------------------------------------


@torch.no_grad()
def feature_stats(model):
    """Per instance: features with ||W_i|| > 0.5 ('represented'), and among those, how many
    share their direction with other features (polysemanticity = ||sum_j!=i (W_i_hat . W_j)||)."""
    W = model.W.detach()
    W_norm = W / (1e-5 + torch.linalg.norm(W, 2, dim=-1, keepdim=True))
    interference = torch.einsum("ifh,igh->ifg", W_norm, W)
    n = model.config.n_features
    interference[:, torch.arange(n), torch.arange(n)] = 0
    poly = torch.linalg.norm(interference, dim=-1).cpu()
    norms = torch.linalg.norm(W, 2, dim=-1).cpu()
    rep = norms > 0.5
    out = []
    for i in range(model.config.n_instances):
        out.append(dict(
            density=float(model.feature_probability.flatten()[i] if model.feature_probability.numel() > 1 else 1.0),
            represented=int(rep[i].sum()),
            superposed=int((rep[i] & (poly[i] > 0.1)).sum()),
            dims_per_feature=float(model.config.n_hidden / (torch.linalg.matrix_norm(W[i], "fro") ** 2)),
        ))
    return out, norms, poly


def plot_intro(model, path):
    W_all = model.W.detach().cpu().numpy()
    colors = plt.cm.viridis(model.importance[0].cpu().numpy())
    dens = model.feature_probability[:, 0].cpu().numpy()
    fig, axs = plt.subplots(1, model.config.n_instances, figsize=(2 * model.config.n_instances, 2.3))
    for i, ax in enumerate(axs):
        W = W_all[i]
        ax.scatter(W[:, 0], W[:, 1], c=colors, s=12)
        ax.add_collection(mc.LineCollection(np.stack((np.zeros_like(W), W), axis=1), colors=colors))
        ax.set_aspect("equal"); ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ["top", "right"]: ax.spines[s].set_visible(False)
        for s in ["bottom", "left"]: ax.spines[s].set_position("center")
        ax.set_title(f"1-S={dens[i]:.2f}", fontsize=8)
    fig.suptitle("W columns in the 2-d hidden space (5 features, colour = importance)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_features(model, norms, poly, path, which):
    W = model.W.detach().cpu()
    WtW = torch.einsum("sih,soh->sio", W, W).numpy()
    dens = model.feature_probability[:, 0].cpu().numpy()
    fig, axs = plt.subplots(len(which), 2, figsize=(8, 1.1 * len(which)), gridspec_kw=dict(width_ratios=[3, 1]))
    for r, inst in enumerate(which):
        a = axs[r, 0]
        a.bar(np.arange(model.config.n_features), norms[inst], color=plt.cm.viridis(np.clip(poly[inst], 0, 1)), width=0.9)
        a.axvline(model.config.n_hidden - 0.5, lw=0.5, c="k")
        a.set_ylim(0, 1.2); a.set_xticks([]); a.set_yticks([]); a.set_ylabel(f"{dens[inst]:.2f}", rotation=0, fontsize=7, labelpad=14)
        b = axs[r, 1]
        b.imshow(WtW[inst], cmap="coolwarm", vmin=-1, vmax=1); b.axis("off")
    axs[0, 0].set_title("||W_i|| (colour: yellow = superposed, purple = orthogonal); rows = 1-S", fontsize=8)
    axs[0, 1].set_title("W^T W", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_geometry(model, dim_fracs, path_a, path_b):
    dens = model.feature_probability[:, 0].cpu().numpy()
    dpf = (model.config.n_hidden / torch.linalg.matrix_norm(model.W.detach(), "fro") ** 2).cpu().numpy()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(1 / dens, dpf, "o-"); ax.set_xscale("log")
    ax.set_xlabel("1/(1-S)"); ax.set_ylabel("m / ||W||_F^2  (dimensions per feature)")
    for y in [1, 1 / 2, 2 / 5]: ax.axhline(y, ls=":", c="gray")
    fig.tight_layout(); fig.savefig(path_a, dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for a, b in [(1, 2), (2, 3), (2, 5), (2, 6), (2, 7)]:
        ax.axhline(a / b, c="purple", alpha=0.25); ax.text(1.02, a / b, f"{a}/{b}", fontsize=7, color="purple")
    for a, b in [(5, 6), (4, 5), (3, 4), (3, 8), (3, 12), (3, 20)]:
        ax.axhline(a / b, c="blue", alpha=0.2)
    xs = 1 / dens
    for i in range(len(dens)):
        dx = (xs[i + 1] - xs[i]) if i < len(dens) - 1 else (xs[i] - xs[i - 1])
        N = dim_fracs.shape[1]
        ax.scatter(xs[i] + dx * np.random.uniform(-0.1, 0.1, N), dim_fracs[i], s=1, c="k", alpha=0.5)
    ax.set_xscale("log"); ax.set_xlabel("1/(1-S)"); ax.set_ylabel("feature dimensionality D_i")
    fig.tight_layout(); fig.savefig(path_b, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    summary = {}

    print("intro figure: 5 features -> 2 hidden")
    cfg = Config(n_features=5, n_hidden=2, n_instances=10)
    m = Model(cfg, device=DEVICE, importance=(0.9 ** torch.arange(5))[None, :],
              feature_probability=(20 ** -torch.linspace(0, 1, 10))[:, None])
    optimize(m, steps=args.steps)
    plot_intro(m, os.path.join(args.out, "q2b_intro.png"))
    summary["intro"] = feature_stats(m)[0]

    print("varying sparsity: 100 features -> 20 hidden")
    cfg = Config(n_features=100, n_hidden=20, n_instances=20)
    m = Model(cfg, device=DEVICE, importance=(100 ** -torch.linspace(0, 1, 100))[None, :],
              feature_probability=(20 ** -torch.linspace(0, 1, 20))[:, None])
    optimize(m, steps=args.steps)
    stats, norms, poly = feature_stats(m)
    plot_features(m, norms, poly, os.path.join(args.out, "q2b_features_vs_sparsity.png"), which=list(range(0, 20, 2)))
    summary["sparsity_sweep"] = stats

    print("feature geometry: 200 features -> 20 hidden, uniform importance")
    cfg = Config(n_features=200, n_hidden=20, n_instances=20)
    m = Model(cfg, device=DEVICE, feature_probability=(20 ** -torch.linspace(0, 1, 20))[:, None])
    optimize(m, steps=args.steps)
    plot_geometry(m, compute_dimensionality(m.W), os.path.join(args.out, "q2b_dims_per_feature.png"),
                  os.path.join(args.out, "q2b_feature_dimensionality.png"))
    summary["geometry"] = feature_stats(m)[0]

    with open(os.path.join(args.out, "q2b_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for k, v in summary.items():
        print(k)
        for s in v:
            print(f"  1-S={s['density']:.3f} represented={s['represented']:3d} superposed={s['superposed']:3d} m/||W||_F^2={s['dims_per_feature']:.3f}")


if __name__ == "__main__":
    main()
