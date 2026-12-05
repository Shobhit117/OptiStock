# Research Note: Mathematical Foundations of `glmtree` (GLM Trees via Stochastic EM)

> [!NOTE]
> **Research / design note:** `glmtree` (GLM Trees via Stochastic EM) is **not** currently implemented in the OptiStock Python package (`src/probabilistic_modeling/`). This document captures the mathematical foundations of Adrien Ehrhardt's R `glmtree` algorithm and our blueprint for extending its leaf models to OptiStock's Zero-Hurdle GLMs (`GLMForecaster(hurdle=True)`).

## Contents

1. [High-level intuition: what is a GLM Tree?](#1-high-level-intuition-what-is-a-glm-tree)
2. [Greedy MOB vs. latent-variable SEM](#2-greedy-mob-vs-latent-variable-sem)
3. [Probabilistic generative model](#3-probabilistic-generative-model)
4. [Why Stochastic EM (SEM) instead of standard EM?](#4-why-stochastic-em-sem-instead-of-standard-em)
5. [Step-by-step mathematical walkthrough](#5-step-by-step-mathematical-walkthrough)
6. [Extending `glmtree` to Zero-Hurdle GLMs](#6-extending-glmtree-to-zero-hurdle-glms)
7. [Performance considerations for a Python implementation](#7-performance-considerations-for-a-python-implementation)

---

## 1. High-level intuition: what is a GLM Tree?

Standard decision trees partition the feature space $\mathcal{X}$ into $K$ disjoint leaves $\mathcal{R}_1, \dots, \mathcal{R}_K$ and fit a **constant** prediction inside each leaf. A GLM fits a single global linear predictor $\eta(\mathbf{x}) = \beta_0 + \mathbf{x}^\top \boldsymbol{\beta}$ across the entire dataset.

A **GLM Tree** combines both:
- **Hard interpretable segmentation (the tree)**: splits the population into $K$ homogeneous segments.
- **Parametric local models (the leaves)**: fits a full GLM with its own parameter vector $\boldsymbol{\theta}_k$ modeling $P(Y \mid \mathbf{x}, C = k; \boldsymbol{\theta}_k)$ inside each leaf $k \in \{1, \dots, K\}$.

```mermaid
flowchart TD
    Root["Root Node: Split on Feature x1"]
    Root -- "x1 in {1, 2}" --> L1["Leaf 1 (Segment c = 1)<br/>GLM(theta_1): eta_1 = x^T beta_1"]
    Root -- "x1 in {3, 4, 5, 6}" --> N2["Internal Node: Split on x1"]
    N2 -- "x1 in {3, 4}" --> L2["Leaf 2 (Segment c = 2)<br/>GLM(theta_2): eta_2 = x^T beta_2"]
    N2 -- "x1 in {5, 6}" --> L3["Leaf 3 (Segment c = 3)<br/>GLM(theta_3): eta_3 = x^T beta_3"]
```

In OptiStock, this would generalize manual `train_groups` / `velocity_tiers="demand_regime"` partitioning in [`GLMForecaster`](../../src/probabilistic_modeling/models/forecasters.py) by learning the segmentation automatically from covariates.

---

## 2. Greedy MOB vs. latent-variable SEM

| Aspect | `partykit::glmtree` (MOB — Zeileis et al., 2008) | `glmtree::glmtree` (Ehrhardt, 2019 — SEM) |
|---|---|---|
| **Paradigm** | Top-down greedy recursive partitioning | Latent-variable Mixture of Experts trained via **Stochastic EM (SEM)** |
| **Split discovery** | Fits one GLM at the current node, runs M-fluctuation score instability tests | Treats segment $C_i \in \{1, \dots, K\}$ as latent; alternates leaf GLMs, multi-class gating tree, and posterior sampling |
| **Lookahead** | Myopic (one split at a time) | Global across up to $K$ segments simultaneously |
| **Optimization** | Deterministic top-down + pruning | Stochastic Markov chain of length $T$, keeping best tree after `burn_in` |

---

## 3. Probabilistic generative model

Given training data $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ (raw features $\mathbf{x}_i$ for tree splits, design row $\mathbf{X}_i \in \mathbb{R}^p$ for leaf GLMs) and latent segment $C_i \in \{1, \dots, K\}$, the joint distribution factors as a Hierarchical Mixture of Experts:

$$P(Y_i = y_i, C_i = k \mid \mathbf{x}_i; \mathcal{T}, \boldsymbol{\Theta}) = \underbrace{P(C_i = k \mid \mathbf{x}_i; \mathcal{T})}_{\text{Gating Tree}} \cdot \underbrace{P(Y_i = y_i \mid \mathbf{X}_i, C_i = k; \boldsymbol{\theta}_k)}_{\text{Leaf GLM } k}$$

At test time, each observation routes to a single hard leaf $c_{\text{MAP}}(\mathbf{x}_i) = \arg\max_k P(C_i = k \mid \mathbf{x}_i; \mathcal{T})$. Given hard labels $\mathbf{c}$, the complete-data log-likelihood decouples cleanly:

$$\ell_{\text{complete}}(\mathcal{T}, \boldsymbol{\Theta}; \mathbf{y}, \mathbf{X}, \mathbf{c}) = \sum_{i=1}^n \ln P(C_i = c_i \mid \mathbf{x}_i; \mathcal{T}) + \sum_{k=1}^K \sum_{i : c_i = k} \ln P(Y_i = y_i \mid \mathbf{X}_i; \boldsymbol{\theta}_k)$$

1. Given $\mathbf{c}$, leaf GLMs $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_K$ fit independently on each subset $\{i : c_i = k\}$.
2. Given $\mathbf{c}$, $\mathcal{T}$ is a standard multi-class classification tree predicting $c_i$ from $\mathbf{x}_i$.

---

## 4. Why Stochastic EM (SEM) instead of standard EM?

Standard soft EM passes fractional responsibilities $\gamma_{ik} \in [0, 1]$ to the M-step, which fails or slows down for GLM trees because:
1. Standard classification trees (`ctree` / CART) expect discrete class labels $c_i \in \{1, \dots, K\}$.
2. Soft EM fits every GLM on all $n$ rows ($O(K n)$) rather than disjoint partitions ($\sum n_k = n$).
3. Deterministic EM gets trapped in local optima of the discrete tree space.

**Stochastic EM (SEM)** (Celeux & Diebolt, 1985) inserts a **Stochastic step (S-step)** drawing $\hat{c}_i^{(t)} \sim \text{Categorical}(\gamma_{i1}^{(t)}, \dots, \gamma_{iK}^{(t)})$, producing an ergodic Markov chain that explores tree topologies and naturally collapses redundant segments.

---

## 5. Step-by-step mathematical walkthrough

```mermaid
flowchart LR
    Init["1. Initialize<br/>c_hat(0) ~ Unif{1..K}"] --> FitGLM["2. M-Step (GLMs)<br/>Fit leaf GLMs on<br/>c_hat(t) and c_map(t)"]
    FitGLM --> Eval["3. Score Criterion<br/>BIC / AIC / Gini on c_map(t);<br/>update Best Tree"]
    Eval --> FitTree["4. M-Step (Tree)<br/>Fit ctree predicting<br/>c_hat(t) from x"]
    FitTree --> Post["5. E-Step (Posterior)<br/>w_ik proportional to<br/>P_tree(c=k|x_i) * L_GLM"]
    Post --> Sample["6. S-Step (Gumbel-Max)<br/>Draw c_hat(t+1) ~ Cat(w_i)<br/>c_map(t+1) = argmax P_tree"]
    Sample --> FitGLM
```

1. **Initialization**: build the design matrix $\mathbf{X}$, fit a global fallback GLM, and draw $\hat{c}_i^{(1)} \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}\{1, \dots, K\}$ with $c_{\text{MAP}, i}^{(1)} = \hat{c}_i^{(1)}$.
2. **M-Step Part 1 (Segment GLMs)**: fit leaf GLMs on both $\hat{\mathbf{c}}^{(t)}$ (for Markov-chain exploration) and $\mathbf{c}_{\text{MAP}}^{(t)}$ (for evaluating the deployable deterministic tree). Rank-deficient dummy columns inside a leaf get coefficient `0` while preserving effective rank $r_k$ for BIC/AIC penalties.
3. **Model Selection**: score $\mathbf{c}_{\text{MAP}}^{(t)}$ via training BIC ($S_{\text{BIC}} = \sum_k [2\ell_k - r_k \ln n_k]$), AIC, validation log-likelihood, or Normalized Gini. After `burn_in`, retain the highest-scoring tree (with optional `patience` early stopping).
4. **M-Step Part 2 (Gating Tree)**: fit a conditional inference tree (`ctree`) predicting $\hat{c}_i^{(t)}$ from $\mathbf{x}_i$. Unlike CART, `ctree` separates variable selection (permutation independence test) from split-point selection, avoiding bias toward high-cardinality or continuous features and collapsing to a single root when no true segmentation exists.
5. **E-Step & S-Step (Gumbel-Max Sampling)**: compute unnormalized posterior weights $w_{ik}^{(t)} = \pi_{ik}^{(t)} \cdot \max(L_{ik}^{(t)}, 10^{-12})$ where $\pi_{ik}^{(t)} = \hat{P}(C_i = k \mid \mathbf{x}_i; \mathcal{T}^{(t)})$, and draw $\hat{c}_i^{(t+1)}$ in vectorized form via the Gumbel-Max trick:
   $$\hat{c}_i^{(t+1)} = \arg\max_{k} \Big\{ \ln w_{ik}^{(t)} - \ln\!\big(-\ln U_{ik}^{(t)}\big) \Big\}, \qquad U_{ik}^{(t)} \sim \text{Uniform}(0, 1)$$
   Segments receiving zero observations drop out permanently, automatically pruning $K$ down to the optimal number of leaves.

---

## 6. Extending `glmtree` to Zero-Hurdle GLMs

Because SEM interacts with leaf models strictly through their **log-likelihood** and **degrees of freedom**, replacing logistic leaves with OptiStock's Zero-Hurdle GLM (`hurdle_poisson` / `hurdle_nbinom`) is clean and modular:

### Leaf log-likelihood

In leaf $k$ with parameters $\boldsymbol{\theta}_k = (\boldsymbol{\beta}_{k,\text{bin}}, \boldsymbol{\beta}_{k,\text{count}}, \alpha_k)$:
- Binary hurdle probability $\pi_{ik}^{\text{pos}} = \sigma(\mathbf{X}_i^\top \boldsymbol{\beta}_{k,\text{bin}})$.
- Zero-truncated count stage with $\lambda_{ik} = \exp(\mathbf{X}_i^\top \boldsymbol{\beta}_{k,\text{count}})$ (ZTP or ZTNB2 with dispersion $\alpha_k$):

$$\ell_{ik}^{\text{hurdle}}(y_i) = \begin{cases} \ln(1 - \pi_{ik}^{\text{pos}}) & \text{if } y_i = 0, \\ \ln(\pi_{ik}^{\text{pos}}) + \ln P_{\text{ZT}}(Y_i = y_i \mid \lambda_{ik}, \alpha_k) & \text{if } y_i \ge 1. \end{cases}$$

During the M-step, the binary and zero-truncated count stages still decouple completely; during the E/S-step, both jointly drive segment reassignment.

### Log-space E/S-step & BIC

For count models, probabilities can underflow below $10^{-15}$, so the E/S-step should stay entirely in log-space:

$$\hat{c}_i^{(t+1)} = \arg\max_k \Big\{ \ln \pi_{ik}^{(t)} + \max\!\big(\ell_{ik}^{\text{hurdle}}(y_i), \ln 10^{-12}\big) - \ln(-\ln U_{ik}^{(t)}) \Big\}$$

With $n_k$ total rows and $n_{k,+}$ positive rows in leaf $k$, the hurdle BIC is:

$$\text{BIC}_k^{\text{hurdle}} = -2 \sum_{i \in \mathcal{I}_k} \ell_{ik}^{\text{hurdle}}(y_i) + r_{k,\text{bin}} \ln n_k + r_{k,\text{count}} \ln(\max(n_{k,+}, 1))$$

---

## 7. Performance considerations for a Python implementation

A future Python implementation in OptiStock can avoid R's overhead by:
1. Reusing OptiStock's existing Numba analytical gradients (`_logit_nll_and_grad_eta`, `_ztp_nll_and_grad_eta`, `_ztnb2_nll_and_grad_eta` in [`models/forecasters.py`](../../src/probabilistic_modeling/models/forecasters.py)) with warm-starting from $\hat{\boldsymbol{\beta}}_k^{(t-1)}$.
2. Supporting fast `DecisionTreeClassifier` gating or a Numba-compiled `ctree` permutation test.
3. Fusing the $n \times K$ log-likelihood evaluation and Gumbel-Max draw into a single `@njit(parallel=True)` kernel with zero intermediate $n \times K$ allocations.
