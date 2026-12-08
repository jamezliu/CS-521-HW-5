# CS 521 HW5

| Problem | Files | Run |
|---|---|---|
| 1 LIME + SmoothGrad | `q1/explain.py` | `cd q1 && python explain.py --images ./imagenet_samples --out results` |
| 2(b) toy models | `q2/toy_repro.py` (the paper's notebook code, matplotlib plots) | `cd q2 && python toy_repro.py --out results` |
| 2(c) MNIST | `q2/mnist_superposition.py` | `cd q2 && python mnist_superposition.py --data_dir ./data --out results` |
| 3(b) refusal direction | `q3/q3_colab.ipynb` (or `q3/run_q3.sh`), `q3/plot_refusal.py` | Colab notebook, GPU |
| 3(c) truth direction | `q3/truth_direction.py` | last step of `run_q3.sh` |

Dependencies: `torch torchvision scikit-image scikit-learn scipy matplotlib einops pandas transformers accelerate`.

The explanation methods in `q1/explain.py` are written from scratch. Only the SLIC
superpixels (scikit-image) and the ridge fit (scikit-learn) come from libraries.
