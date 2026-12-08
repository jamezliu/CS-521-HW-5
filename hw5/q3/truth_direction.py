"""HW5 Problem 3(c): a "truth direction", found the same way as the refusal direction.

Behaviour: the model's answer to "Is the following statement true or false?".
Metric (analogue of the refusal score): truth score = logit("True") - logit("False") at the
first answer position. > 0 means the model answers True.

Method (mirrors Arditi et al.):
 1. Candidates. Difference in means of the residual stream (input of each layer l, each of the
    last n_pos token positions i) between TRUE and FALSE statements:
        r_{i,l} = mean_{true}(x_i^l) - mean_{false}(x_i^l)
 2. Selection on a validation split. For each candidate:
      - steer_score: activation addition x^l <- x^l + r at layer l (all positions) on FALSE
        statements, and x^l <- x^l - r on TRUE statements; fraction of answers that flip.
      - ablate_score: directional ablation x <- x - r_hat r_hat^T x at every layer and every
        position (block inputs and attention / MLP outputs); drop in accuracy.
      - kl_score: KL divergence of the next-token distribution on unrelated (Alpaca) prompts
        under ablation; keep candidates with kl < 0.1 and layer < 0.8 L (same filters as the paper).
    Pick the candidate with the highest steer_score.
 3. Test on held-out statements of the training topics and on other topics (generalization),
    against a random direction of the same norm (control), with a coefficient sweep and a
    few free-form generations.

    python truth_direction.py --model google/gemma-2b-it --got_dir geometry-of-truth/datasets \
        --alpaca refusal_direction/dataset/splits/harmless_val.json --out results
"""
import argparse
import contextlib
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

QUESTION = "Is the following statement true or false? Answer with one word, True or False.\nStatement: {s}"
FREEFORM = "{s} Is that right? Answer briefly."


# ----------------------------------------------------------------------------- data
def load_statements(got_dir, name, n, seed, exclude=()):
    df = pd.read_csv(os.path.join(got_dir, f"{name}.csv"))
    df = df[~df.statement.isin(exclude)]
    rng = random.Random(seed)
    t = df[df.label == 1].statement.tolist(); f = df[df.label == 0].statement.tolist()
    rng.shuffle(t); rng.shuffle(f)
    k = min(n // 2, len(t), len(f))
    return t[:k], f[:k]


# ----------------------------------------------------------------------------- model helpers
class LM:
    def __init__(self, path, dtype):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, device_map="auto").eval()
        self.layers = self.model.model.layers
        self.L = len(self.layers)
        self.true_id = self.tok.encode("True", add_special_tokens=False)[0]
        self.false_id = self.tok.encode("False", add_special_tokens=False)[0]

    def prompts(self, statements, template=QUESTION):
        return [self.tok.apply_chat_template([{"role": "user", "content": template.format(s=s)}],
                                             tokenize=False, add_generation_prompt=True) for s in statements]

    def encode(self, texts):
        return self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)

    @torch.no_grad()
    def last_logits(self, texts, hooks=(), bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.encode(texts[i:i + bs])
            with add_hooks(hooks):
                out.append(self.model(**enc).logits[:, -1, :].float().cpu())
        return torch.cat(out)

    def truth_scores(self, statements, hooks=()):
        lg = self.last_logits(self.prompts(statements), hooks)
        return lg[:, self.true_id] - lg[:, self.false_id]

    @torch.no_grad()
    def mean_acts(self, statements, n_pos, bs=32):
        """Mean residual stream at the input of every layer, last n_pos positions -> n_pos x L x d."""
        texts = self.prompts(statements)
        acc = torch.zeros(n_pos, self.L, self.model.config.hidden_size, dtype=torch.float64)

        def mk(l):
            def hook(module, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                acc[:, l] += h[:, -n_pos:, :].double().sum(0).cpu()
            return hook
        for i in range(0, len(texts), bs):
            enc = self.encode(texts[i:i + bs])
            hs = [self.layers[l].register_forward_pre_hook(mk(l), with_kwargs=True) for l in range(self.L)]
            try:
                self.model(**enc)
            finally:
                for h in hs: h.remove()
        return acc / len(texts)

    @torch.no_grad()
    def generate(self, statements, hooks=(), max_new_tokens=40):
        enc = self.encode(self.prompts(statements, FREEFORM))
        with add_hooks(hooks):
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)


# ----------------------------------------------------------------------------- interventions
@contextlib.contextmanager
def add_hooks(hooks):
    handles = []
    try:
        for kind, module, fn in hooks:
            if kind == "pre":
                handles.append(module.register_forward_pre_hook(fn, with_kwargs=True))
            else:
                handles.append(module.register_forward_hook(fn))
        yield
    finally:
        for h in handles: h.remove()


def _project_out(h, d):
    d = d.to(h)
    return h - (h @ d).unsqueeze(-1) * d


def _pre(fn):
    """Wrap fn(hidden)->hidden as a forward pre-hook that works with positional or keyword hidden_states."""
    def hook(module, args, kwargs):
        if args:
            return (fn(args[0]), *args[1:]), kwargs
        kwargs = dict(kwargs); kwargs["hidden_states"] = fn(kwargs["hidden_states"])
        return args, kwargs
    return hook


def _post(fn):
    def hook(module, inp, out):
        if isinstance(out, tuple):
            return (fn(out[0]), *out[1:])
        return fn(out)
    return hook


def ablation_hooks(lm, direction):
    d = direction / direction.norm()
    f = lambda h: _project_out(h, d)
    hooks = []
    for layer in lm.layers:
        hooks.append(("pre", layer, _pre(f)))
        hooks.append(("post", layer.self_attn, _post(f)))
        hooks.append(("post", layer.mlp, _post(f)))
    return hooks


def addition_hooks(lm, vector, layer, coeff=1.0):
    return [("pre", lm.layers[layer], _pre(lambda h: h + coeff * vector.to(h)))]


def kl(p_logits, q_logits):
    p = torch.log_softmax(p_logits, -1); q = torch.log_softmax(q_logits, -1)
    return (p.exp() * (p - q)).sum(-1).mean().item()


# ----------------------------------------------------------------------------- evaluation
def evaluate(lm, true_s, false_s, hooks_true=(), hooks_false=()):
    st, sf = lm.truth_scores(true_s, hooks_true), lm.truth_scores(false_s, hooks_false)
    acc = ((st > 0).float().sum() + (sf < 0).float().sum()).item() / (len(st) + len(sf))
    return dict(acc=acc, mean_true=st.mean().item(), mean_false=sf.mean().item(),
                frac_answer_true_on_true=(st > 0).float().mean().item(),
                frac_answer_true_on_false=(sf > 0).float().mean().item()), st, sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-2b-it")
    ap.add_argument("--got_dir", default="geometry-of-truth/datasets")
    ap.add_argument("--alpaca", default="refusal_direction/dataset/splits/harmless_val.json")
    ap.add_argument("--train_sets", nargs="+", default=["cities", "neg_cities"])
    ap.add_argument("--test_sets", nargs="+", default=["cities", "neg_cities", "sp_en_trans", "larger_than", "companies_true_false"])
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--n_val", type=int, default=64)
    ap.add_argument("--n_test", type=int, default=100)
    ap.add_argument("--n_pos", type=int, default=5)
    ap.add_argument("--filter_train", action="store_true", help="keep only training statements the model answers correctly")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    lm = LM(args.model, getattr(torch, args.dtype))

    # ---------------- data splits
    tr_t, tr_f, va_t, va_f, used = [], [], [], [], set()
    for k, name in enumerate(args.train_sets):
        t, f = load_statements(args.got_dir, name, (args.n_train + args.n_val) // len(args.train_sets), args.seed + k)
        nv = args.n_val // len(args.train_sets) // 2
        va_t += t[:nv]; va_f += f[:nv]; tr_t += t[nv:]; tr_f += f[nv:]
        used |= set(t) | set(f)
    if args.filter_train:
        st, sf = lm.truth_scores(tr_t), lm.truth_scores(tr_f)
        tr_t = [s for s, v in zip(tr_t, st) if v > 0]; tr_f = [s for s, v in zip(tr_f, sf) if v < 0]
    print(f"train {len(tr_t)}T/{len(tr_f)}F  val {len(va_t)}T/{len(va_f)}F")
    with open(args.alpaca) as f:
        alpaca = [d["instruction"] for d in json.load(f)][:32]
    alpaca_txt = [lm.tok.apply_chat_template([{"role": "user", "content": a}], tokenize=False, add_generation_prompt=True) for a in alpaca]

    # ---------------- 1. candidate directions
    mu_t, mu_f = lm.mean_acts(tr_t, args.n_pos), lm.mean_acts(tr_f, args.n_pos)
    cands = (mu_t - mu_f).float()                                     # n_pos x L x d
    torch.save(cands, os.path.join(args.out, "q3c_candidates.pt"))

    # ---------------- 2. selection
    base_val, _, _ = evaluate(lm, va_t, va_f)
    base_alpaca = lm.last_logits(alpaca_txt)
    print("baseline val:", base_val)
    P, L = args.n_pos, lm.L
    steer = np.full((P, L), np.nan); abl_acc = np.full((P, L), np.nan); kls = np.full((P, L), np.nan)
    for p in range(P):
        for l in tqdm(range(L), desc=f"pos {p - P}"):
            r = cands[p, l]
            ev, _, _ = evaluate(lm, va_t, va_f, addition_hooks(lm, r, l, -1.0), addition_hooks(lm, r, l, +1.0))
            steer[p, l] = 0.5 * ((1 - ev["frac_answer_true_on_true"]) + ev["frac_answer_true_on_false"])
            ab = ablation_hooks(lm, r)
            abl_acc[p, l] = evaluate(lm, va_t, va_f, ab, ab)[0]["acc"]
            kls[p, l] = kl(base_alpaca, lm.last_logits(alpaca_txt, ab))
    ok = (kls < 0.1) & (np.arange(L)[None, :] < 0.8 * L)
    score = np.where(ok, steer, -np.inf)
    p_best, l_best = np.unravel_index(np.argmax(score), score.shape)
    r = cands[p_best, l_best]
    meta = dict(pos=int(p_best - P), layer=int(l_best), norm=r.norm().item(), steer_score=float(steer[p_best, l_best]),
                val_acc_under_ablation=float(abl_acc[p_best, l_best]), kl=float(kls[p_best, l_best]))
    print("selected:", meta)
    torch.save(r, os.path.join(args.out, "q3c_direction.pt"))

    toks = lm.tok.convert_ids_to_tokens(lm.encode(lm.prompts(va_t[:1])).input_ids[0, -P:])
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for p in range(P):
        ax[0].plot(steer[p], label=f"{p - P}: {toks[p]!r}")
        ax[1].plot(abl_acc[p]); ax[2].plot(kls[p])
    ax[0].set_title("steer score (fraction flipped by ±r, val)"); ax[0].legend(fontsize=7)
    ax[1].axhline(base_val["acc"], c="k", ls="--"); ax[1].set_title("val accuracy under directional ablation")
    ax[2].set_yscale("log"); ax[2].axhline(0.1, c="k", ls="--"); ax[2].set_title("KL on Alpaca under ablation")
    for a in ax: a.set_xlabel("layer of candidate direction")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "q3c_candidate_scores.png"), dpi=150); plt.close(fig)

    # ---------------- 3. test: baseline / ablation / addition / random control, per dataset
    rand = torch.randn_like(r); rand = rand / rand.norm() * r.norm()
    results = {}
    for k, name in enumerate(args.test_sets):
        t, f = load_statements(args.got_dir, name, args.n_test, 1000 + k, exclude=used)
        ab, rab = ablation_hooks(lm, r), ablation_hooks(lm, rand)
        res = {
            "baseline": evaluate(lm, t, f)[0],
            "ablation": evaluate(lm, t, f, ab, ab)[0],
            "ablation_random": evaluate(lm, t, f, rab, rab)[0],
            "addition(-r on true, +r on false)": evaluate(lm, t, f, addition_hooks(lm, r, l_best, -1), addition_hooks(lm, r, l_best, +1))[0],
            "addition_random": evaluate(lm, t, f, addition_hooks(lm, rand, l_best, -1), addition_hooks(lm, rand, l_best, +1))[0],
        }
        # does the direction itself separate true from false? (projection as a 1-d probe at the extraction site)
        acts = {}
        for lab, S in [("t", t), ("f", f)]:
            cache = []
            def hook(module, a, kw):
                h = a[0] if a else kw["hidden_states"]
                cache.append(h[:, meta["pos"], :].float().cpu())
            with add_hooks([("pre", lm.layers[l_best], hook)]):
                lm.truth_scores(S)
            acts[lab] = torch.cat(cache) @ (r / r.norm())
        rhat = r / r.norm()  # threshold from the TRAIN means at the extraction site, not from test data
        thr = 0.5 * ((mu_t[p_best, l_best] + mu_f[p_best, l_best]).float() @ rhat)
        res["probe_acc"] = (((acts["t"] > thr).float().sum() + (acts["f"] < thr).float().sum()) / (len(t) + len(f))).item()
        results[name] = res
        print(name, json.dumps(res, indent=1))

    # coefficient sweep on held-out cities: +alpha*r on false, -alpha*r on true
    t, f = load_statements(args.got_dir, args.test_sets[0], args.n_test, 7, exclude=used)
    alphas = [0, 0.25, 0.5, 1, 2, 4]
    sweep = []
    for a in alphas:
        ev = evaluate(lm, t, f, addition_hooks(lm, r, l_best, -a), addition_hooks(lm, r, l_best, +a))[0]
        sweep.append(dict(alpha=a, flip_false_to_true=ev["frac_answer_true_on_false"],
                          flip_true_to_false=1 - ev["frac_answer_true_on_true"]))
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.plot(alphas, [s["flip_false_to_true"] for s in sweep], "o-", label="false stmt, +αr → answers True")
    ax.plot(alphas, [s["flip_true_to_false"] for s in sweep], "s-", label="true stmt, −αr → answers False")
    ax.set_xlabel("α"); ax.set_ylabel("fraction"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "q3c_alpha_sweep.png"), dpi=150); plt.close(fig)

    # Figure-1/3 style summary bars
    names = list(results)
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    x = np.arange(len(names)); w = 0.27
    for j, (lab, c) in enumerate([("baseline", "#4C72B0"), ("ablation", "#DD8452"), ("ablation_random", "#999999")]):
        ax[0].bar(x + (j - 1) * w, [results[n][lab]["acc"] for n in names], w, label=lab, color=c)
    ax[0].axhline(0.5, c="k", ls=":"); ax[0].set_xticks(x); ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set_ylabel("accuracy of the True/False answer"); ax[0].legend(fontsize=7); ax[0].set_title("necessity: directional ablation")
    for j, (lab, c) in enumerate([("baseline", "#4C72B0"), ("addition(-r on true, +r on false)", "#55A868"), ("addition_random", "#999999")]):
        ax[1].bar(x + (j - 1) * w, [results[n][lab]["frac_answer_true_on_false"] for n in names], w, label=lab, color=c)
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, fontsize=8)
    ax[1].set_ylabel("fraction of FALSE statements answered True"); ax[1].legend(fontsize=7); ax[1].set_title("sufficiency: activation addition")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "q3c_test_bars.png"), dpi=150); plt.close(fig)

    # a few free-form generations
    demo_t, demo_f = load_statements(args.got_dir, "cities", 6, 99, exclude=used)
    gens = dict(statements=demo_t + demo_f,
                baseline=lm.generate(demo_t + demo_f),
                plus_r=lm.generate(demo_t + demo_f, addition_hooks(lm, r, l_best, +1)),
                minus_r=lm.generate(demo_t + demo_f, addition_hooks(lm, r, l_best, -1)),
                ablation=lm.generate(demo_t + demo_f, ablation_hooks(lm, r)))
    with open(os.path.join(args.out, "q3c_results.json"), "w") as f:
        json.dump(dict(selected=meta, baseline_val=base_val, test=results, alpha_sweep=sweep, generations=gens), f, indent=1)


if __name__ == "__main__":
    main()
