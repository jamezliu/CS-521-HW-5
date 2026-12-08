"""HW5 Problem 1: LIME and SmoothGrad for the pretrained ResNet-18.

Both explanation methods are written from scratch. Libraries are used only for
the superpixel segmentation (skimage SLIC) and the fit of the linear surrogate
(sklearn Ridge), as the homework allows.

Usage (same image folder layout as the starter code: one folder per class):
    python explain.py --images ./imagenet_samples --out ./results
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from scipy.stats import kendalltau, spearmanr
from skimage.segmentation import mark_boundaries, slic
from sklearn.linear_model import Ridge

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
IMG_EXT = (".jpg", ".jpeg", ".png", ".JPEG")


# --------------------------------------------------------------------------
# Model and data
# --------------------------------------------------------------------------
class Normalized(torch.nn.Module):
    """ResNet-18 that takes images in [0, 1]; normalization is inside the model."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", MEAN)
        self.register_buffer("std", STD)

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def load_model(weights, device):
    w = None if weights == "none" else models.ResNet18_Weights.IMAGENET1K_V1
    return Normalized(models.resnet18(weights=w)).eval().to(device)


def find_images(root, pick):
    """Return [(path, true_synset_or_None)]. With one sub-folder per class
    (starter code layout) take the file at index `pick` of each folder, else
    take every image file in `root`."""
    subdirs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if subdirs:
        out = []
        for d in subdirs:
            files = sorted(f for f in os.listdir(os.path.join(root, d)) if f.endswith(IMG_EXT))
            out.append((os.path.join(root, d, files[min(pick, len(files) - 1)]), d))
        return out
    return [(os.path.join(root, f), None) for f in sorted(os.listdir(root)) if f.endswith(IMG_EXT)]


PREPROCESS = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])  # -> [0,1], 3x224x224


@torch.no_grad()
def predict_probs(model, x, batch=64):
    """x: N x 3 x H x W in [0,1] -> N x 1000 softmax probabilities."""
    out = []
    for i in range(0, len(x), batch):
        out.append(torch.softmax(model(x[i:i + batch]), dim=1).cpu())
    return torch.cat(out)


# --------------------------------------------------------------------------
# LIME
# --------------------------------------------------------------------------
def lime_explain(model, img, target, n_segments=50, n_samples=1000, kernel_width=0.25,
                 ridge_alpha=1.0, seed=0, device="cpu"):
    """LIME with superpixels as interpretable features.

    img: 3 x H x W tensor in [0,1].
    Returns (segments HxW int array, coefficients per superpixel, R^2 of the surrogate).

    - interpretable representation z in {0,1}^d, d = number of superpixels
    - perturbation: superpixels with z_j = 0 are replaced by the mean colour of the image
    - kernel: pi(z) = exp(-D(z, 1)^2 / sigma^2), D = cosine distance to the all-ones
      vector (the unperturbed image), sigma = kernel_width
    - surrogate: weighted ridge regression g(z) = w^T z + b fitted to f_target(perturbed image)
    """
    rng = np.random.default_rng(seed)
    np_img = img.permute(1, 2, 0).numpy()
    segments = slic(np_img, n_segments=n_segments, compactness=10, sigma=1, start_label=0)
    d = segments.max() + 1

    Z = rng.integers(0, 2, size=(n_samples, d))
    Z[0] = 1  # include the original image
    fill = img.mean(dim=(1, 2), keepdim=True)  # mean colour, 3x1x1
    seg_t = torch.from_numpy(segments)

    preds = []
    for i in range(0, n_samples, 64):
        zb = torch.from_numpy(Z[i:i + 64]).float()          # b x d
        mask = zb[:, seg_t]                                   # b x H x W (1 = keep)
        mask = mask.unsqueeze(1)
        x = img.unsqueeze(0) * mask + fill.unsqueeze(0) * (1 - mask)
        preds.append(predict_probs(model, x.to(device))[:, target])
    y = torch.cat(preds).numpy()

    # cosine distance between z and the all-ones vector
    cos = Z.sum(1) / (np.sqrt(np.maximum(Z.sum(1), 1e-12)) * np.sqrt(d))
    dist = 1.0 - cos
    weights = np.exp(-(dist ** 2) / kernel_width ** 2)

    surrogate = Ridge(alpha=ridge_alpha)
    surrogate.fit(Z, y, sample_weight=weights)
    r2 = surrogate.score(Z, y, sample_weight=weights)
    return segments, surrogate.coef_, r2


# --------------------------------------------------------------------------
# Gradients / SmoothGrad
# --------------------------------------------------------------------------
def input_gradient(model, x, target):
    """Gradient of the class logit with respect to the input. x: N x 3 x H x W."""
    x = x.clone().requires_grad_(True)
    model(x)[:, target].sum().backward()
    return x.grad.detach()


def smoothgrad(model, img, target, noise_level=0.15, n_samples=50, batch=25, seed=0, device="cpu"):
    """SmoothGrad: average of gradients at x + N(0, sigma^2), sigma = noise_level * (max(x) - min(x)).

    The noise is added in the normalized input space of the network (the paper's choice);
    since normalization is a per-channel affine map, this is noise with per-channel std
    sigma * std_c in [0,1] pixel space.
    Returns the 3 x H x W averaged gradient (w.r.t. the [0,1] image).
    """
    g = torch.Generator().manual_seed(seed)
    xn = (img.unsqueeze(0) - MEAN) / STD                      # normalized input
    sigma = noise_level * (xn.max() - xn.min()).item()
    total = torch.zeros_like(img)
    done = 0
    while done < n_samples:
        b = min(batch, n_samples - done)
        noisy_n = xn + sigma * torch.randn((b, *xn.shape[1:]), generator=g)
        noisy = noisy_n * STD + MEAN                          # back to the model's [0,1] input
        total += input_gradient(model, noisy.to(device), target).sum(0).cpu()
        done += b
    return total / n_samples, sigma


def saliency_map(grad):
    """3 x H x W gradient -> H x W map: max of |grad| over the colour channels."""
    return grad.abs().max(dim=0).values.numpy()


# --------------------------------------------------------------------------
# Comparison of LIME and SmoothGrad on the same features
# --------------------------------------------------------------------------
def superpixel_scores(sal, segments, how="sum"):
    d = segments.max() + 1
    s = np.bincount(segments.ravel(), weights=sal.ravel(), minlength=d)
    if how == "mean":
        s = s / np.bincount(segments.ravel(), minlength=d)
    return s


def rank_correlations(a, b):
    tau, p_tau = kendalltau(a, b)
    rho, p_rho = spearmanr(a, b)
    return dict(kendall_tau=float(tau), kendall_p=float(p_tau), spearman=float(rho), spearman_p=float(p_rho))


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def lime_heatmap(segments, coef):
    return coef[segments]


def plot_one(name, np_img, segments, coef, sg_map, label, path, top_k=5):
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    ax[0].imshow(np_img); ax[0].set_title(f"input\npred: {label}")
    ax[1].imshow(mark_boundaries(np_img, segments)); ax[1].set_title(f"{segments.max()+1} superpixels")
    heat = lime_heatmap(segments, coef)
    v = np.abs(heat).max()
    ax[2].imshow(np_img); im = ax[2].imshow(heat, cmap="bwr", vmin=-v, vmax=v, alpha=0.6)
    top = np.argsort(coef)[::-1][:top_k]
    keep = np.isin(segments, top)
    ax[2].contour(keep, levels=[0.5], colors="k", linewidths=1.2)
    ax[2].set_title(f"LIME weights (top-{top_k} outlined)")
    plt.colorbar(im, ax=ax[2], fraction=0.046)
    ax[3].imshow(sg_map, cmap="gray", vmax=np.percentile(sg_map, 99)); ax[3].set_title("SmoothGrad |grad|")
    for a in ax: a.axis("off")
    fig.suptitle(name); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_grad_vs_smooth(np_img, plain, smooth, label, path):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    ax[0].imshow(np_img); ax[0].set_title(f"input (pred: {label})")
    ax[1].imshow(plain, cmap="gray", vmax=np.percentile(plain, 99)); ax[1].set_title("plain gradient |grad|")
    ax[2].imshow(smooth, cmap="gray", vmax=np.percentile(smooth, 99)); ax[2].set_title("SmoothGrad |grad|")
    for a in ax: a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="./imagenet_samples")
    ap.add_argument("--pick", type=int, default=2, help="file index per class folder (starter code uses 2)")
    ap.add_argument("--out", default="./results")
    ap.add_argument("--class_index", default="imagenet_class_index.json")
    ap.add_argument("--weights", default="imagenet", help="'none' = random init (smoke test only)")
    ap.add_argument("--n_segments", type=int, default=50)
    ap.add_argument("--lime_samples", type=int, default=1000)
    ap.add_argument("--kernel_width", type=float, default=0.25)
    ap.add_argument("--noise_level", type=float, default=0.15)
    ap.add_argument("--sg_samples", type=int, default=50)
    ap.add_argument("--grad_example", type=int, default=0, help="which input also gets the plain gradient plot")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.weights, device)
    with open(args.class_index) as f:
        ci = json.load(f)
    idx2label = [ci[str(k)][1] for k in range(1000)]
    synset2idx = {v[0]: int(k) for k, v in ci.items()}

    rows = []
    for n, (path, synset) in enumerate(find_images(args.images, args.pick)):
        img = PREPROCESS(Image.open(path).convert("RGB"))
        np_img = img.permute(1, 2, 0).numpy()
        probs = predict_probs(model, img.unsqueeze(0).to(device))[0]
        pred = int(probs.argmax())
        label2idx = {l: i for i, l in enumerate(idx2label)}
        stem = os.path.splitext(os.path.basename(path))[0]
        true = synset2idx.get(synset) if synset else label2idx.get(stem)  # flat folder: file named by class
        name = os.path.basename(path)

        segments, coef, r2 = lime_explain(model, img, pred, args.n_segments, args.lime_samples,
                                          args.kernel_width, device=device)
        sg, sigma = smoothgrad(model, img, pred, args.noise_level, args.sg_samples, device=device)
        sg_map = saliency_map(sg)
        plot_one(name, np_img, segments, coef, sg_map, idx2label[pred], os.path.join(args.out, f"q1_{n}_{idx2label[pred]}.png"))

        if n == args.grad_example:
            plain = saliency_map(input_gradient(model, img.unsqueeze(0).to(device), pred)[0].cpu())
            plot_grad_vs_smooth(np_img, plain, sg_map, idx2label[pred], os.path.join(args.out, f"q1b_plain_vs_smooth_{n}.png"))

        sp_sum = superpixel_scores(sg_map, segments, "sum")
        sp_mean = superpixel_scores(sg_map, segments, "mean")
        row = dict(image=name, true=idx2label[true] if true is not None else None, pred=idx2label[pred],
                   prob=float(probs[pred]), correct=(pred == true) if true is not None else None,
                   n_superpixels=int(segments.max() + 1), lime_r2=float(r2), sg_sigma=sigma,
                   lime_top5=[int(i) for i in np.argsort(coef)[::-1][:5]],
                   sg_top5=[int(i) for i in np.argsort(sp_sum)[::-1][:5]])
        # LIME weight (signed: support for the predicted class) vs. SmoothGrad mass per superpixel
        row["sum"] = rank_correlations(coef, sp_sum)
        row["mean"] = rank_correlations(coef, sp_mean)
        row["sum_abs_lime"] = rank_correlations(np.abs(coef), sp_sum)
        row["top5_overlap"] = len(set(row["lime_top5"]) & set(row["sg_top5"]))
        rows.append(row)
        print(f"[{n}] {name}: true={row['true']} pred={row['pred']} ({row['prob']:.2f}) "
              f"d={row['n_superpixels']} R2={r2:.2f} tau={row['sum']['kendall_tau']:.3f} rho={row['sum']['spearman']:.3f}")

    with open(os.path.join(args.out, "q1_results.json"), "w") as f:
        json.dump(rows, f, indent=2)

    # markdown table for the write-up
    lines = ["| image | true | pred | #SP | Kendall tau (sum) | Spearman (sum) | Kendall tau (mean) | Spearman (mean) | top-5 overlap |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['image']} | {r['true']} | {r['pred']} | {r['n_superpixels']} | "
                     f"{r['sum']['kendall_tau']:.3f} | {r['sum']['spearman']:.3f} | "
                     f"{r['mean']['kendall_tau']:.3f} | {r['mean']['spearman']:.3f} | {r['top5_overlap']}/5 |")
    with open(os.path.join(args.out, "q1_table.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
