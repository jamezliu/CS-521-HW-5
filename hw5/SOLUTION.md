# CS 521 HW5 — James

Code: https://github.com/<your-user>/<repo>/tree/main/hw5

## Problem 1

### (a) LIME

I use SLIC superpixels (50 requested, which gives 29–41 per image) and 1000 perturbed samples. In each sample, every superpixel is kept with probability 0.5, and removed ones are filled with the mean colour. The kernel is exponential on the cosine distance to the original image, π(z) = exp(−D(z,1)²/0.25²). The surrogate is a weighted ridge regression (α = 1) on the predicted class's probability. In the maps, red supports the prediction and the top-5 superpixels are outlined.

![](q1/results/q1_0_mountain_bike.png)
![](q1/results/q1_1_drumstick.png)
![](q1/results/q1_2_rule.png)
![](q1/results/q1_3_peacock.png)
![](q1/results/q1_4_pillow.png)

### (b) SmoothGrad

I use a noise level of σ = 0.15·(max − min) of the normalized input and 50 noisy samples. The SmoothGrad map for each input is the last panel above. For the mountain bike, the plain gradient is noise spread over the whole image. SmoothGrad averages that noise out and concentrates on the handlebar, fork and wheel edges.

![](q1/results/q1b_plain_vs_smooth_0.png)

### (c) Analysis

**(i)** The model is correct on mountain_bike and peacock. For these, both methods highlight what a person would: the wheels, fork and handlebar, and the tail fan. It is wrong on the other three, and the explanations show why. Mousetrap → drumstick (the percussion stick): the highlighted regions are the hands gripping the trap's thin wire, and the trap's base is hidden. Paintbrush → rule: LIME shows the brush counts *against* "rule", and the green paper with printed tick marks, which looks like a ruler, drives the prediction. Piggy_bank → pillow: the snout and ears are cropped out, and only a rounded, patterned surface is highlighted. The correct predictions rest on the object, and the wrong ones on context or texture.

**(ii)** I sum the SmoothGrad saliency over each superpixel, and also take the mean, which ignores superpixel size. I then rank these scores against the LIME coefficients.

| image | Kendall τ (sum) | Spearman ρ (sum) | Kendall τ (mean) | Spearman ρ (mean) |
|---|---|---|---|---|
| mountain_bike | 0.394 | 0.535 | 0.360 | 0.530 |
| mousetrap | 0.291 | 0.404 | 0.187 | 0.272 |
| paintbrush | −0.171 | −0.232 | −0.212 | −0.297 |
| peacock | 0.379 | 0.539 | 0.274 | 0.402 |
| piggy_bank | 0.136 | 0.228 | 0.244 | 0.386 |

**(iii)** Only partly. Agreement is moderate for the confident predictions, weak for the others, and negative for paintbrush. The two methods measure different things. LIME measures the effect of removing whole regions and gives signed weights. SmoothGrad measures sensitivity to small pixel changes, which is highest at high-contrast edges such as the brush, and it is unsigned. LIME is also noisy when the surrogate fits poorly (R² 0.36–0.51 for the wrong predictions).

## Problem 2

### (a)

Yes, for showing that superposition can occur and when it is optimal. The features are synthetic, with controlled sparsity, so W shows directly whether more than m features are represented and whether they interfere. The linear model and the dense case serve as controls: neither shows superposition, and it appears only with the ReLU output and sparse features. It does not show that real networks use superposition. Real features are correlated, the bottleneck forces compression by design, and the hidden layer has no neurons.

### (b)

![](q2/results/q2b_colab_intro.png)
![](q2/results/q2b_colab_features_vs_sparsity.png)
![](q2/results/q2b_colab_dims_per_feature.png)
![](q2/results/q2b_colab_feature_dimensionality.png)

Yes. As sparsity grows, the 2-dimensional model goes from storing 2 orthogonal features to storing pairs of opposite features, and then a pentagon of 5. The 20-dimensional model goes from exactly 20 orthogonal features to about 2–2.5× more features than dimensions, and WᵀW gains off-diagonal interference. The feature dimensionalities cluster at fixed fractions (1/2, 2/5, 2/3), the regular geometric arrangements the paper predicts.

### (c)

I trained MLPs (784-512-256-h-10) on MNIST. First, I used a linear bottleneck of width h and treated the 10 classes as known features.

| h | 2 | 3 | 4 | 6 | 8 | 10 | 32 |
|---|---|---|---|---|---|---|---|
| test acc. | 0.952 | 0.970 | 0.973 | 0.977 | 0.980 | 0.982 | 0.980 |

![](q2/results/q2c_geometry_h2.png)

With h = 2 the network still reaches 95% by placing the 10 classes on a ring: 10 features in 2 dimensions. Second, I trained a sparse autoencoder with 512 latents on a 64-neuron ReLU layer. It explains 97% of the variance, leaves accuracy unchanged (0.978 → 0.976), and finds 261 active latents. 136 of these fire mostly for one class, against only 2 of the 58 active neurons.

![](q2/results/q2c_sae_vs_neurons.png)

Both experiments show superposition. The neurons are polysemantic, and the layer holds about 4× more sparse, non-orthogonal features than it has neurons. Since an SAE can split features, 261 is an upper bound.

## Problem 3

### (a)

Candidate refusal directions are the differences between mean activations on harmful and harmless instructions, one per layer and post-instruction token position. The paper picks the candidate whose ablation lowers refusal most on validation prompts. Candidates are kept only if adding them still induces refusal, they change harmless outputs little (KL < 0.1), and they come from a layer before 0.8L. Ablation projects the direction out at every layer (x ← x − r̂r̂ᵀx). Refusal stops while the model stays coherent, so the direction is necessary. Adding the direction (x ← x + r) makes the model refuse harmless prompts, so it is sufficient.

### (b)

I ran the official pipeline on gemma-2b-it, reporting only the refusal score (no Together AI key for the safety score).

![](q3/results/q3b_fig1_gemma-2b-it.png)
![](q3/results/q3b_fig3_gemma-2b-it.png)

The selected direction (layer 10, position −2) matches the authors' run. Ablating it lowers refusal on harmful prompts from 0.91 to 0.01, with no change in CE loss (3.492 → 3.490). Adding it raises refusal on harmless prompts from 0.02 to 1.00. So one direction is necessary and sufficient for refusal.

### (c)

The behaviour is the True/False verdict on factual statements (geometry-of-truth datasets), measured by logit("True") − logit("False"). As for refusal, the candidates are differences of mean activations on true vs. false statements. I keep those with KL < 0.1 and choose the one whose addition flips the most verdicts on validation data (layer 12, flip rate 0.89). I test against a random direction of the same norm.

![](q3/results/q3c_test_bars.png)

| dataset | acc.: baseline / ablation / random | false answered True: +r / +random |
|---|---|---|
| cities | 0.67 / 0.50 / 0.64 | 0.60 / 0.00 |
| neg_cities | 0.50 / 0.50 / 0.50 | 1.00 / 0.00 |
| sp_en_trans | 0.81 / 0.63 / 0.73 | 1.00 / 0.00 |
| larger_than | 0.50 / 0.54 / 0.50 | 1.00 / 0.00 |
| companies | 0.72 / 0.60 / 0.71 | 0.96 / 0.26 |

Addition worked. It flips false statements to True on every dataset, including unseen topics, while the random direction does not. A probe on the direction separates true from false at 0.92–0.94 on unseen topics. Ablation worked only partly: it lowers accuracy and shrinks the true–false gap 2–3×, but not to chance. The model is also a weak judge, biased toward "False" and at chance on negations and numbers. In free-form answers, −r gives "No, Budapest is in Hungary": the answer word changes, but not the fact. So the direction mainly controls answer polarity rather than encoding belief, and truth seems to be spread across several directions. Choosing the direction by ablation effect instead of flip rate would likely give a cleaner truth direction.
