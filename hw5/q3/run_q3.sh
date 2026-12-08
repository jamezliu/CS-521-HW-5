#!/bin/bash
# HW5 Problem 3. Needs a CUDA GPU (>= 16 GB for gemma-2b-it), Python 3.10, and a HuggingFace
# token with access to google/gemma-2b-it (accept the licence on its model page first).
set -e
MODEL=${MODEL:-google/gemma-2b-it}
ALIAS=$(basename $MODEL)

# ---------------- (b) reproduction with the official implementation
[ -d refusal_direction ] || git clone https://github.com/andyrdt/refusal_direction
cd refusal_direction
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
huggingface-cli login            # paste your HF token

# The safety score uses LlamaGuard 2 through the Together AI API. Without a TOGETHER_API_KEY in
# .env, only the refusal score (substring matching) can be computed:
if ! grep -q TOGETHER_API_KEY .env 2>/dev/null; then
  sed -i 's/jailbreak_eval_methodologies: Tuple\[str\] = ("substring_matching", "llamaguard2")/jailbreak_eval_methodologies: Tuple[str] = ("substring_matching",)/' pipeline/config.py
fi
# The CE-loss evaluation (2048 batches) is the slowest step and is not needed for Fig. 1 / 3.
sed -i 's/ce_loss_n_batches: int = 2048/ce_loss_n_batches: int = 256/' pipeline/config.py

# The repo ships the authors' artifacts for this model; move them so the run is our own.
[ -d pipeline/runs/$ALIAS ] && mv pipeline/runs/$ALIAS pipeline/runs/${ALIAS}_authors
python3 -m pipeline.run_pipeline --model_path $MODEL
cd ..
python3 plot_refusal.py --run_dir refusal_direction/pipeline/runs/$ALIAS --out results
python3 plot_refusal.py --run_dir refusal_direction/pipeline/runs/${ALIAS}_authors --out results/authors
cp refusal_direction/pipeline/runs/$ALIAS/select_direction/*.png results/

# ---------------- (c) truth direction
[ -d geometry-of-truth ] || git clone https://github.com/saprmarks/geometry-of-truth
pip install pandas matplotlib tqdm
python3 truth_direction.py --model $MODEL --got_dir geometry-of-truth/datasets \
    --alpaca refusal_direction/dataset/splits/harmless_val.json --filter_train --out results
