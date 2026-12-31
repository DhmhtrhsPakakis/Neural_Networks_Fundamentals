# Neural Networks Fundamentals — Empirical Studies on SVHN

A collection of three hands-on machine learning and deep learning projects built around the **Street View House Numbers (SVHN)** dataset. Rather than treating models as black boxes, each study starts with classical baselines, verifies core algorithms from scratch, runs controlled experiments, and documents the findings in a dedicated report.

Together, the repository covers three distinct problems on the same real-world image dataset:
1. **Multi-Class Classification** with Multi-Layer Perceptrons (MLPs)
2. **Imbalanced Binary Classification** with Support Vector Machines (SVMs)
3. **Unsupervised Image Reconstruction** with Masked Autoencoders (MAEs)

---

## Dataset

All three projects use **SVHN** ($32 \times 32$ RGB street-view house numbers, digits `0`–`9`), consisting of **73,257 training images** and **26,032 test images**. SVHN is a realistic, noisy benchmark featuring varied lighting, inverted contrast (dark digits on light backgrounds and vice versa), motion blur, crowding from neighboring digits, and natural class imbalance.

---

## Projects at a Glance

| Project | Task | Core Models Studied | Key Highlight | Report |
| :--- | :--- | :--- | :--- | :--- |
| **1. Multi-Layer Perceptrons** | 10-class digit classification | k-NN, NCC, Scratch NumPy MLP, PyTorch MLP | Tuned MLP reaches **79.56% Test Macro F1** (vs. 42.11% best baseline) and stays resilient up to 60% label noise | [`mlp_doc.pdf`](./Multi_layer_perceptron/mlp_doc.pdf) |
| **2. Support Vector Machines** | Imbalanced binary classification (`1` vs. `8`) | Scratch Dual SVM, Linear / RBF / Poly SVMs, Hinge-Loss MLP | Non-linear kernels & MLP surpass **97.4% Test AUROC** and **92.4% Test Macro F1**, while linear models collapse | [`svc_doc.pdf`](./svm/svc_doc.pdf) |
| **3. Masked Autoencoders** | 75% masked image reconstruction | Linear PCA (90% / 95%), From-Scratch ViT-based MAE | Best MAE lifts frozen MLP recognition from **19.95%** (masked) to **70.41% Test Macro F1** using only 25% of the image | [`maskedautoencoder_doc.pdf`](./masked_autoencoder/maskedautoencoder_doc.pdf) |

---

## What You Will Find in This Repository

### 1. Multi-Layer Perceptrons (`Multi_layer_perceptron/`)
Explores how feedforward neural networks learn and generalize on noisy multi-class image data:
- **Baselines & Feature Representations:** Compares raw pixels, PCA features, and pretrained ResNet18 embeddings across distance-based classifiers (NCC, 1-NN, 3-NN).
- **From-Scratch Implementation & Fundamentals:** Builds an MLP from scratch in NumPy, verifies backpropagation with numerical gradient checking, studies weight initialization strategies, and tests network capacity (Universal Approximation Theorem).
- **Tuning & Final Model:** Runs a leak-free cross-validation search over features, architectures, and regularization, then trains an optimal MLP on the full imbalanced dataset.
- **Label Poisoning:** Measures how the trained pipeline handles synthetic label noise from 0% up to 60% while evaluating on clean test images.

### 2. Support Vector Machines (`svm/`)
Studies margin-based classification on an imbalanced binary slice of SVHN (digit `1` vs. digit `8`, ~2.75:1 ratio):
- **From-Scratch Verification:** Implements a custom dual-form SVM and verifies that its support vectors, bias term, and predictions match `scikit-learn`.
- **Kernel Comparison:** Tunes and compares Linear, RBF, and Polynomial kernels against distance-based baselines and a Hinge-loss MLP.
- **Handling Imbalance:** Studies post-hoc decision threshold calibration (Youden's Index) alongside qualitative error analysis showing why linear hyperplanes fail under contrast polarity flips.

### 3. Masked Autoencoders (`masked_autoencoder/`)
Moves from classification to self-supervised visual reconstruction, hiding 75% of each image at random and rebuilding the missing regions from the remaining 25%:
- **From-Scratch MAE:** Implements an asymmetric Vision Transformer Masked Autoencoder from scratch and checks its geometry, gradient flow, and small-batch convergence before full training.
- **Linear Baseline:** Benchmarks against Clean and Masked PCA (90% and 95% variance) to show where linear reconstruction breaks down.
- **Focused Ablation Studies:** Runs five controlled studies testing encoder–decoder asymmetry, model width, patch size ($4 \times 4$ vs. $8 \times 8$), loss formulation, and a zero-retraining stress test on a solid central block mask.
- **Semantic Evaluation:** Connects directly back to Project 1 by passing reconstructed test images through the frozen Optimal MLP to check whether reconstructed digits are actually readable—not just low in pixel error.

---

## Repository Structure

```text
Neural_Networks_Fundamentals/
├── README.md
├── Multi_layer_perceptron/
│   ├── mlp_doc.pdf                      # Full MLP report
│   ├── src/                             # Data loader, feature extraction, baselines, NumPy & PyTorch MLPs
│   └── notebooks/                       # Baselines, gradient checking, init, UAT, grid search, optimal MLP, label noise
├── svm/
│   ├── svc_doc.pdf                      # Full SVM report
│   └── svc.ipynb                        # Scratch SVM verification, kernel tuning, threshold calibration & analysis
└── masked_autoencoder/
    ├── maskedautoencoder_doc.pdf        # Full MAE report
    ├── mae.py                           # From-scratch Vision Transformer MAE implementation
    └── mae_svhn.ipynb                   # Verification, PCA baseline, frozen MLP evaluator, ablations & visual grids
```

---

## Getting Started

### Requirements
Python 3.10+ is recommended. Install the main dependencies with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch torchvision optuna cvxopt joblib jupyter
```

### Running the Notebooks
1. Clone the repository and open Jupyter from the project root:
   ```bash
   git clone <your-repo-url>
   cd Neural_Networks_Fundamentals
   jupyter notebook
   ```
2. Open the notebooks inside `Multi_layer_perceptron/notebooks/`, `svm/`, or `masked_autoencoder/`.
3. The SVHN dataset is downloaded automatically on the first run via `torchvision.datasets.SVHN` and reused across projects.

---

## Documentation

Each module includes its own technical report with full methodology, tables, learning curves, visual examples, and discussion:
- **MLP Study:** [`mlp_doc.pdf`](./Multi_layer_perceptron/mlp_doc.pdf)
- **SVM Study:** [`svc_doc.pdf`](./svm/svc_doc.pdf)
- **MAE Study:** [`maskedautoencoder_doc.pdf`](./masked_autoencoder/maskedautoencoder_doc.pdf)