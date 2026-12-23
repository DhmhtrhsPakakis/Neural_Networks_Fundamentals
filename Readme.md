# SVHN Image Classification: Neural Networks & Support Vector Machines

An empirical study of Multi-Layer Perceptrons (MLPs) and Support Vector Machines (SVMs) on the **Street View House Numbers (SVHN)** dataset. The project spans two parts:
1. **10-Class Neural Networks:** Classical distance-based baselines, a verified NumPy MLP from scratch, initialization and capacity studies, a leak-free 5-fold cross-validation grid search, an optimized PyTorch MLP, and robustness testing under label poisoning.
2. **Binary Support Vector Machines (`1` vs `8`):** A verified dual-QP `SVC` implemented from scratch with `cvxopt`, Optuna hyperparameter tuning across Linear/RBF/Polynomial kernels, out-of-fold Youden threshold tuning for class imbalance, and a head-to-head comparison against distance-based baselines and a PyTorch Hinge-loss MLP.

> **Full Technical Reports:** For full mathematical derivations, methodology, plots, and discussions, see [`mlp_doc.pdf`](./mlp.pdf) (Part I) and [`svm_doc.pdf`](./svc_doc.pdf) (Part II).

---

## Dataset Overview

The **SVHN** dataset consists of $32 \times 32$ RGB street-view digit images across $10$ classes (`0`–`9`), characterized by real-world noise (varying illumination, motion blur, contrast polarity flips, diverse fonts, and distracting adjacent digits) and natural class imbalance:

- **Full 10-Class Split:** $73,257$ training images / $26,032$ official test images (imbalanced)
- **Binary Imbalanced Split (Part II — SVMs):** Digit `1` ($13,861$ training samples) vs. digit `8` ($5,045$ training samples), yielding **$18,906$ training samples** (~$2.75{:}1$ imbalance ratio), mapped to $y_i \in \{-1, +1\}$
- **Feature Representations Evaluated:**
  1. **Flattened Pixels:** Standardized raw pixel vectors ($D = 3072$)
  2. **PCA:** Principal Component Analysis retaining $95\%$ variance ($D = 53$–$54$ on 10-class subsets; $D = 47$ on the binary `1` vs `8` split)
  3. **ResNet18 Embeddings:** Pretrained CNN feature vectors ($D = 512$, standardized; used in Part I)

---

## Repository Structure

```text
.
├── neural_networks_report.pdf           # Part I report: MLP theory, plots & analysis
├── svm_report.pdf                       # Part II report: SVM theory, Optuna, ROC & error analysis
├── src/
│   ├── data_loader.py                   # SVHN loading, normalization, balanced & stratified subsampling
│   ├── features.py                      # Flattening, PCA, and ResNet18 feature extraction
│   ├── baselines.py                     # 1-NN, 3-NN, and Nearest Class Centroid evaluators
│   ├── mlp.py                           # Custom NumPy MLPFromScratch + Gradient Checking
│   ├── pytorch_mlp.py                   # PyTorch MLPClassifier (Adam, L2, SGDR, Class Weights, Checkpointing)
│   └── grid_search.py                   # Leak-free 5-Fold Stratified CV Grid Search
├── notebooks/
│   ├── baselines.ipynb                  # Baseline benchmarking (1-NN, 3-NN, NCC) & dataset visualization
│   ├── gradient_checking.ipynb          # Finite-difference validation of custom backpropagation
│   ├── mlp_scratch_initialization.ipynb # Weight initialization study (Zeros, Random, Xavier, He, Optimal)
│   ├── uat_studies.ipynb                # Universal Approximation Theorem & network capacity study
│   ├── grid_search.ipynb                # 108-config 5-Fold CV hyperparameter & feature ablation study
│   ├── optimal_mlp.ipynb                # Full-dataset Optimal MLP training, curves & qualitative analysis
│   ├── label_poisoning.ipynb            # Robustness evaluation under 0%–60% synthetic label noise
│   └── svm_classification.ipynb         # Part II: Scratch_SVC, Optuna HPO, OOF Youden, HingeMLP & Error Analysis
```

---

## Experiments

### Part I: Neural Networks (10-Class Classification)

#### 1. Distance-Based Baseline Models (`baselines.ipynb`)
Evaluated **Nearest Class Centroid (NCC)**, **1-Nearest Neighbor (1-NN)**, and **3-Nearest Neighbors (3-NN)** on the full imbalanced SVHN dataset using **Macro F1-Score** across all three feature representations.

#### 2. Custom MLP Validation — Gradient Checking (`gradient_checking.ipynb`)
Implemented a Multi-Layer Perceptron from scratch in NumPy (`src/mlp.py`) and verified analytical backpropagation against numerical **Finite-Difference Approximation** ($\epsilon = 10^{-7}$) on a lightweight `[128, 64]` network using a 3-image mini-batch.

#### 3. Weight Initialization Study (`mlp_scratch_initialization.ipynb`)
Benchmarked 5 initialization strategies (`zeros`, `random`, `Xavier`, `he`, `optimal`) on a balanced subset ($15,000$ train / $3,000$ test) with PCA ($53$ components) and a `[128, 128]` ReLU architecture.

#### 4. Universal Approximation Theorem & Capacity Analysis (`uat_studies.ipynb`)
Evaluated a single-hidden-layer PyTorch MLP without regularization across widths $[8, 16, 32, 64, 128, 256, 512, 1024]$ on the balanced PCA subset.

#### 5. 5-Fold Stratified CV Grid Search & Ablation Study (`grid_search.ipynb`)
Executed an exhaustive **108-configuration** Grid Search using **5-Fold Stratified Cross-Validation** on a $5,000$-sample imbalanced subset, testing:
- **Feature Extraction:** `['flatten', 'pca', 'resnet']`
- **Hidden Layers:** `[[64, 64], [128, 128], [256, 256], [256, 128, 64]]`
- **Learning Rate:** $[10^{-2}, 10^{-3}, 10^{-4}]$
- **Weight Decay ($L_2$):** $[10^{-3}, 10^{-4}, 10^{-5}]$

All feature scaling and PCA projections were fitted strictly **inside** each CV fold to prevent data leakage.

#### 6. Optimal PyTorch MLP Training & Evaluation (`optimal_mlp.ipynb`)
Trained the winning configuration on the full imbalanced SVHN dataset ($68,257$ train / $5,000$ stratified validation / $26,032$ official test) using:
- **Class-Weighted Cross-Entropy Loss** to counter SVHN class imbalance
- **Adam Optimizer** with explicit $L_2$ Weight Decay ($0.001$)
- **Cosine Annealing with Warm Restarts (SGDR)** ($T_0 = 15$, $60$ total epochs = $4$ complete cycles)
- **Macro F1-Based Model Checkpointing** to retain the best weights across learning rate restarts

#### 7. Label Poisoning & Noise Robustness Study (`label_poisoning.ipynb`)
Evaluated the degradation and noise-memorization dynamics of the Optimal MLP when injecting synthetic uniform label noise at levels **$[0\%, 10\%, 20\%, 40\%, 60\%]$** into the training labels while evaluating strictly on the **clean official test set** ($26,032$ images).

---

### Part II: Support Vector Machines (`1` vs `8`, `svm_classification.ipynb`)

#### 8. Dual-QP Verification from Scratch (`Scratch_SVC`)
Implemented a custom dual-form soft-margin SVM using `cvxopt` and validated it against `sklearn.svm.SVC` (LIBSVM) on a small SVHN subset:
- **Support Vectors:** `218 / 218` exact match ($100.0\%$)
- **Bias Term Difference ($\vert{}b_{\text{scratch}} - b_{\text{sklearn}}\vert{}$):** $3.25 \times 10^{-4}$
- **Decision Score Difference (200 test samples):** mean $0.00597$ (max $0.03652$)
- **Prediction Agreement:** $100.0\%$

#### 9. Hyperparameter Tuning with Optuna
Ran separate **30-trial Optuna (TPE)** studies per kernel on a stratified **$5,000$-sample** subset using 5-fold Stratified CV maximizing mean validation **AUROC**, with `StandardScaler` and `PCA(0.95)` fitted once per fold to prevent leakage and avoid redundant SVD calls:
- **Solvers:** `sklearn.svm.SVC` (LIBSVM) for RBF and Polynomial kernels; `sklearn.svm.LinearSVC` (`loss='hinge'`, `dual=True`, LIBLINEAR) for the linear kernel to avoid SMO stalls across overlapping samples.
- **Search Spaces:** $C \in [10^{-3}, 10^{2}]$ (log), $\gamma \in [10^{-5}, 10^{-1}]$ (log), $d \in \{2, 3, 4\}$, `coef0` $\in [0.0, 2.0]$.
- **Best 5-Fold CV AUROC:** Linear `0.6302` ($C = 0.00104$), RBF `0.9596` ($C = 53.99, \gamma = 1.41 \times 10^{-4}$), Polynomial `0.9674` ($d = 2, C = 0.00148, \gamma = 0.0449, r = 0.820$).

#### 10. Full-Dataset Comparison & Out-of-Fold Youden Thresholding
Unified evaluation via a `ModelEvaluator` class on all **$18,906$ training samples** ($47$ PCA components), comparing the tuned SVMs against `NCC`, `1-NN`, distance-weighted `3-NN`, and a single-hidden-layer PyTorch **`HingeMLP`** ($128$ ReLU units, `AdamW`, $\text{lr} = 10^{-3}$, weight decay $10^{-2}$, batch size $64$, $40$ epochs, no HPO). For score-based models, optimal operating thresholds $t^*$ were computed using 5-fold out-of-fold **Youden's Index** ($J = \text{TPR} - \text{FPR}$):

| Model | Train Time (s) | SVs | OOF AUROC | Opt $t^*$ | Test AUROC | Test F1 ($t=0$) | Test F1 ($t^*$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NCC | 0.071 | — | — | — | — | 0.4824 | — |
| 1-NN | 0.003 | — | — | — | — | 0.8231 | — |
| 3-NN (distance) | 0.002 | — | — | — | — | 0.8493 | — |
| MLP (Hinge Loss, untuned) | 9.815 | — | **0.9805** | -0.6400 | **0.9795** | 0.9290 | **0.9281** |
| Linear SVM (`LinearSVC`) | 0.366 | 15,531 | 0.6204 | -1.0000 | 0.6033 | 0.4300 | 0.6585 |
| RBF SVM | 7.757 | 4,123 | 0.9736 | -0.4658 | 0.9749 | 0.9240 | 0.9175 |
| Polynomial SVM ($d=2$) | 6.231 | 3,613 | 0.9755 | -0.5604 | 0.9768 | **0.9291** | 0.9267 |

**Key Findings:**
- **Linear Inseparability & Collapse:** Both linear models struggle in pixel/PCA space due to lighting variation and contrast polarity flips; `LinearSVC` collapsed onto the majority class at $t=0$ ($15,531$ support vectors, train Macro F1 $0.4230$).
- **Best Kernel Model:** Degree-2 Polynomial SVM slightly outperforms RBF in AUROC ($0.9768$ vs. $0.9749$), Macro F1 at $t=0$ ($0.9291$ vs. $0.9240$), SV sparsity ($3,613$ vs. $4,123$), and training time, with a smaller train-test F1 gap.
- **Youden's $t^*$ vs. Macro F1:** Negative thresholds rescued `LinearSVC` ($0.4300 \to 0.6585$), but slightly lowered Macro F1 on the well-separated non-linear models because Youden's $J$ ignores class prevalence under the $2.75{:}1$ imbalance.
- **Untuned MLP Potential:** Without hyperparameter tuning, `HingeMLP` reached the highest AUROC ($0.9795$) and nearly matched the tuned Polynomial SVM on Macro F1 ($0.9290$ vs. $0.9291$), suggesting a tuned and better-regularized MLP would likely outperform kernel SVMs on this task.

---

## Getting Started

### Prerequisites
Install the required Python packages (Python 3.10+ recommended):

```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch torchvision tqdm jupyter optuna cvxopt
```

### Running the Experiments
1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```
2. Launch Jupyter Notebook / Lab from the project root:
   ```bash
   jupyter notebook
   ```
3. Run the notebooks inside the `notebooks/` directory in order. The SVHN dataset is automatically downloaded to `data/raw/` via `torchvision.datasets.SVHN` on the first run.

---

## Documentation

All theoretical background, derivations, learning curves, ROC/Youden plots, qualitative error analysis, and discussions are documented in:
- [`neural_networks_report.pdf`](./neural_networks_report.pdf) — Part I (10-Class Neural Networks)
- [`svm_report.pdf`](./svm_report.pdf) — Part II (Binary SVMs: `1` vs `8`)
