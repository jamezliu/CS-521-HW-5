"""HW5 Problem 2(c): looking for superposition in MNIST classifiers.

Experiment A (bottleneck sweep). MLP 784-512-256-h-10 with a *linear* bottleneck of h units
(like the linear hidden layer h = Wx of the toy model). The 10 classes are the known
features. If the network keeps high accuracy with h < 10, it stores 10 class directions in
fewer than 10 dimensions. We measure the geometry of the readout vectors w_c (rows of the
last layer) with the same feature-dimensionality formula as the paper:
    D_c = ||w_c||^2 / sum_j (w_c_hat . w_j)^2

Experiment B (wide ReLU layer). MLP 784-512-256-64-10 with ReLU everywhere. Features are
unknown here, so we (1) measure how many classes each of the 64 neurons responds to
(polysemanticity) and (2) train a sparse autoencoder (SAE) with 8x more latents than
neurons on the 64-d activations. Many live, class-selective SAE latents with low
reconstruction error and preserved accuracy would mean the layer holds more features than
neurons, i.e. superposition.

    python mnist_superposition.py --data_dir <dir with MNIST idx .gz files, or empty to download>
"""
import argparse
import gzip
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data
def load_mnist(data_dir):
    def idx(path, offset):
        with gzip.open(path, "rb") as f:
            return np.frombuffer(f.read(), np.uint8, offset=offset)
    p = lambda n: os.path.join(data_dir, n)
    if data_dir and os.path.exists(p("train-images-idx3-ubyte.gz")):
        Xtr = idx(p("train-images-idx3-ubyte.gz"), 16).reshape(-1, 784)
        ytr = idx(p("train-labels-idx1-ubyte.gz"), 8)
        Xte = idx(p("t10k-images-idx3-ubyte.gz"), 16).reshape(-1, 784)
        yte = idx(p("t10k-labels-idx1-ubyte.gz"), 8)
    else:
        from torchvision.datasets import MNIST
        tr = MNIST(data_dir or "./data", train=True, download=True)
        te = MNIST(data_dir or "./data", train=False, download=True)
        Xtr, ytr = tr.data.reshape(-1, 784).numpy(), tr.targets.numpy()
        Xte, yte = te.data.reshape(-1, 784).numpy(), te.targets.numpy()
    f = lambda X: (torch.tensor(X, dtype=torch.float32) / 255.0 - 0.1307) / 0.3081
    return f(Xtr), torch.tensor(ytr).long(), f(Xte), torch.tensor(yte).long()


# ----------------------------------------------------------------------------- model
class MLP(nn.Module):
    def __init__(self, h, relu_bottleneck):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, h))
        self.relu_bottleneck = relu_bottleneck
        self.readout = nn.Linear(h, 10)

    def hidden(self, x):
        z = self.enc(x)
        return F.relu(z) if self.relu_bottleneck else z

    def forward(self, x):
        return self.readout(self.hidden(x))


def train(model, Xtr, ytr, epochs, lr=1e-3, bs=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(model(Xtr[b].to(DEVICE)), ytr[b].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


@torch.no_grad()
def accuracy(model, X, y, hidden_fn=None):
    out = []
    for i in range(0, len(X), 2000):
        x = X[i:i + 2000].to(DEVICE)
        logits = model.readout(hidden_fn(model.hidden(x))) if hidden_fn else model(x)
        out.append(logits.argmax(1).cpu())
    return (torch.cat(out) == y).float().mean().item()


@torch.no_grad()
def hidden_acts(model, X):
    return torch.cat([model.hidden(X[i:i + 2000].to(DEVICE)).cpu() for i in range(0, len(X), 2000)])


def feature_dimensionality(W):
    """W: n_features x d (one row per feature). Same formula as the paper's notebook."""
    norms = W.norm(dim=1)
    Wu = W / norms.clamp_min(1e-6)[:, None]
    interf = ((Wu @ W.T) ** 2).sum(1)
    return (norms ** 2 / interf)


# ----------------------------------------------------------------------------- experiment A
def experiment_a(Xtr, ytr, Xte, yte, widths, epochs, out):
    rows, models = [], {}
    for h in widths:
        torch.manual_seed(h)
        m = train(MLP(h, relu_bottleneck=False).to(DEVICE), Xtr, ytr, epochs)
        W = m.readout.weight.detach().cpu()                       # 10 x h
        D = feature_dimensionality(W)
        Wu = W / W.norm(dim=1, keepdim=True)
        cos = Wu @ Wu.T
        off = cos[~torch.eye(10, dtype=bool)]
        H = hidden_acts(m, Xte)
        ev = torch.linalg.eigvalsh(torch.cov(H.T)) if h > 1 else torch.tensor([H.var()])
        pr = (ev.sum() ** 2 / (ev ** 2).sum()).item()             # participation ratio (effective dims used)
        r = dict(h=h, test_acc=accuracy(m, Xte, yte), features_per_dim=10 / h, sum_D=D.sum().item(),
                 mean_D=D.mean().item(), min_D=D.min().item(), mean_abs_cos=off.abs().mean().item(),
                 max_cos=off.max().item(), participation_ratio=pr)
        rows.append(r); models[h] = m
        print(f"[A] h={h:3d} acc={r['test_acc']:.4f} sum D_c={r['sum_D']:.2f} mean|cos|={r['mean_abs_cos']:.3f} PR={pr:.2f}")

    hs = [r["h"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(hs, [r["test_acc"] for r in rows], "o-"); ax[0].set_xscale("log", base=2)
    ax[0].axvline(10, ls=":", c="gray"); ax[0].set_xlabel("bottleneck width h"); ax[0].set_ylabel("test accuracy")
    ax[1].plot(hs, [r["sum_D"] for r in rows], "o-", label="sum of class dimensionalities  Σ D_c")
    ax[1].plot(hs, [min(h, 10) for h in hs], "k:", label="min(h, 10)")
    ax[1].plot(hs, [r["participation_ratio"] for r in rows], "s--", label="participation ratio of h")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("bottleneck width h"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "q2c_bottleneck_sweep.png"), dpi=150); plt.close(fig)

    # geometry plots for the smallest widths
    for h in [w for w in widths if w in (2, 3)]:
        m = models[h]
        H = hidden_acts(m, Xte[:3000]); y = yte[:3000]
        W = m.readout.weight.detach().cpu()
        fig = plt.figure(figsize=(5.5, 5))
        if h == 2:
            ax = fig.add_subplot(111)
            ax.scatter(H[:, 0], H[:, 1], c=y, cmap="tab10", s=2, alpha=0.4)
            s = H.abs().max().item() / W.norm(dim=1).max().item()
            for c in range(10):
                ax.arrow(0, 0, s * W[c, 0], s * W[c, 1], color=plt.cm.tab10(c), width=0.02 * s, length_includes_head=True)
                ax.text(s * W[c, 0] * 1.08, s * W[c, 1] * 1.08, str(c), fontsize=11, weight="bold", color=plt.cm.tab10(c))
            ax.set_aspect("equal")
        else:
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(H[:, 0], H[:, 1], H[:, 2], c=y, cmap="tab10", s=2, alpha=0.4)
        ax.set_title(f"h={h}: test points (colour = class) and readout vectors w_c")
        fig.tight_layout(); fig.savefig(os.path.join(out, f"q2c_geometry_h{h}.png"), dpi=150); plt.close(fig)
    return rows


# ----------------------------------------------------------------------------- experiment B
class SAE(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.enc = nn.Linear(d, n)
        self.dec = nn.Linear(n, d, bias=False)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(torch.randn(d, n), dim=0))
            self.enc.weight.copy_(self.dec.weight.T)
            self.enc.bias.zero_()

    def encode(self, x):
        return F.relu(self.enc(x - self.b_pre))

    def forward(self, x):
        f = self.encode(x)
        return self.dec(f) + self.b_pre, f


def train_sae(A, n_latents, l1, epochs=30, bs=256, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    scale = A.norm(dim=1).mean()                                   # normalize activations to mean norm 1
    sae = SAE(A.shape[1], n_latents).to(DEVICE)
    with torch.no_grad():
        sae.b_pre.copy_((A / scale).median(0).values.to(DEVICE))
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(A), bs):
            x = (A[perm[i:i + bs]] / scale).to(DEVICE)
            xh, f = sae(x)
            loss = ((xh - x) ** 2).sum(1).mean() + l1 * f.abs().sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():                                  # unit-norm decoder columns
                sae.dec.weight.data = F.normalize(sae.dec.weight.data, dim=0)
    return sae, scale


def class_selectivity(acts, y):
    """acts: N x k (non-negative). For each unit: mean activation per class (10 x k),
    purity = share of the activation mass on its top class, and #classes with mean > 0.5*max."""
    M = torch.stack([acts[y == c].mean(0) for c in range(10)])    # 10 x k
    tot = M.sum(0).clamp_min(1e-9)
    purity = M.max(0).values / tot
    n_classes = (M > 0.5 * M.max(0).values).sum(0)
    return M, purity, n_classes


def experiment_b(Xtr, ytr, Xte, yte, h, epochs, n_latents, l1, out):
    torch.manual_seed(1)
    m = train(MLP(h, relu_bottleneck=True).to(DEVICE), Xtr, ytr, epochs)
    acc = accuracy(m, Xte, yte)
    Atr, Ate = hidden_acts(m, Xtr), hidden_acts(m, Xte)

    alive_neurons = (Ate > 0).float().mean(0) > 0.001
    _, n_pur, n_ncls = class_selectivity(Ate[:, alive_neurons], yte)

    sae, scale = train_sae(Atr, n_latents, l1)
    with torch.no_grad():
        xh, f = sae((Ate / scale).to(DEVICE)); xh, f = xh.cpu() * scale, f.cpu()
    fve = 1 - ((xh - Ate) ** 2).sum() / ((Ate - Ate.mean(0)) ** 2).sum()
    l0 = (f > 0).float().sum(1).mean().item()
    live = (f > 0).float().mean(0) > 0.001
    acc_sae = accuracy(m, Xte, yte, hidden_fn=lambda H: sae(H / scale)[0] * scale)
    _, f_pur, f_ncls = class_selectivity(f[:, live], yte)

    Wd = sae.dec.weight.detach().cpu()[:, live]                   # h x n_live, unit columns
    G = Wd.T @ Wd
    G.fill_diagonal_(0)
    max_cos = G.abs().max(1).values
    # how many neurons each latent's decoder direction spreads over (participation ratio of w^2)
    w2 = Wd ** 2
    neurons_per_latent = (w2.sum(0) ** 2 / (w2 ** 2).sum(0))

    r = dict(h=h, test_acc=acc, alive_neurons=int(alive_neurons.sum()),
             neuron_mean_purity=n_pur.mean().item(), neuron_mean_classes=n_ncls.float().mean().item(),
             sae_latents=n_latents, l1=l1, sae_live=int(live.sum()), sae_L0=l0, sae_fve=fve.item(),
             test_acc_with_sae=acc_sae, latent_mean_purity=f_pur.mean().item(),
             latent_mean_classes=f_ncls.float().mean().item(),
             latents_purity_gt_0_8=int((f_pur > 0.8).sum()), neurons_purity_gt_0_8=int((n_pur > 0.8).sum()),
             decoder_mean_max_cos=max_cos.mean().item(), neurons_per_latent_median=neurons_per_latent.median().item())
    print("[B]", json.dumps(r, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    bins = np.linspace(0.1, 1, 19)
    ax[0].hist(n_pur.numpy(), bins=bins, alpha=0.6, density=True, label=f"{int(alive_neurons.sum())} neurons")
    ax[0].hist(f_pur.numpy(), bins=bins, alpha=0.6, density=True, label=f"{int(live.sum())} live SAE latents")
    ax[0].set_xlabel("class purity (share of activation on top class)"); ax[0].legend()
    ax[1].hist(n_ncls.numpy(), bins=np.arange(0.5, 11), alpha=0.6, density=True, label="neurons")
    ax[1].hist(f_ncls.numpy(), bins=np.arange(0.5, 11), alpha=0.6, density=True, label="SAE latents")
    ax[1].set_xlabel("# classes with mean act > 0.5 max"); ax[1].legend()
    ax[2].hist(max_cos.numpy(), bins=30); ax[2].set_xlabel("max |cos| of a latent's decoder dir. to any other")
    fig.suptitle(f"{h}-neuron ReLU layer: neurons vs. SAE latents (FVE={fve:.3f}, L0={l0:.1f}, acc {acc:.4f} -> {acc_sae:.4f} with SAE)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "q2c_sae_vs_neurons.png"), dpi=150); plt.close(fig)

    # images: what the most class-pure latents and a few neurons respond to (top-activating digits)
    def top_grid(acts, units, title, path, k=8):
        fig, axs = plt.subplots(len(units), k, figsize=(k * 0.9, len(units) * 0.95))
        for r_, u in enumerate(units):
            idx = acts[:, u].argsort(descending=True)[:k]
            for c_ in range(k):
                axs[r_, c_].imshow(Xte[idx[c_]].view(28, 28), cmap="gray"); axs[r_, c_].axis("off")
        fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    fl = f[:, live]
    top_grid(fl, f_pur.argsort(descending=True)[:4].tolist() + torch.randperm(fl.shape[1])[:4].tolist(),
             "top-activating test digits: 4 purest SAE latents, then 4 random live latents", os.path.join(out, "q2c_sae_latents.png"))
    An = Ate[:, alive_neurons]
    top_grid(An, torch.randperm(An.shape[1])[:8].tolist(), "top-activating test digits: 8 random neurons",
             os.path.join(out, "q2c_neurons.png"))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--widths", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8, 10, 16, 32])
    ap.add_argument("--wide", type=int, default=64)
    ap.add_argument("--sae_latents", type=int, default=512)
    ap.add_argument("--l1", type=float, default=0.1)
    ap.add_argument("--skip_a", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    Xtr, ytr, Xte, yte = load_mnist(args.data_dir)
    res = {}
    if not args.skip_a:
        res["A"] = experiment_a(Xtr, ytr, Xte, yte, args.widths, args.epochs, args.out)
    res["B"] = experiment_b(Xtr, ytr, Xte, yte, args.wide, args.epochs, args.sae_latents, args.l1, args.out)
    with open(os.path.join(args.out, "q2c_results.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
