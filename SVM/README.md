# Task 3: Support Vector Machines (SVM)

## Contents
- [Problem](#1-problem)
- [Approach](#2-approach)
- [Experiments and Results](#3-experiments-and-results)
- [Implementation Details](#4-implementation-details)
- [My contribution](#5-my-contribution)


## 1. Problem

Implement binary classification models using Linear and Kernel Support Vector Machines (SVM) from scratch with Quadratic Programming (QP).

The main objectives are to:

- Implement Linear SVM using the primal formulation.
- Implement Kernel SVM using the dual formulation.
- Explore linear and non-linear decision boundaries on synthetic 2D datasets.
- Analyze the role of support vectors and margin widths.
- Investigate the impact of hyperparameters: regularization parameter ($C$), polynomial degree ($p$), and RBF kernel width ($\gamma$).
- Compare model behavior on linearly separable, non-linearly separable, and overlapping datasets.

[↑ Back to contents](#contents)

## 2. Approach

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neardeev/MachineLearningProjects/blob/main/SVM/SVM.ipynb)

Both primal and dual SVM optimization problems were formulated as standard Quadratic Programming (QP) problems and solved using `cvxopt.solvers.qp`:

$\min_{\boldsymbol{z}} \frac{1}{2}\boldsymbol{z}^T\boldsymbol{P}\boldsymbol{z}+\boldsymbol{q}^T\boldsymbol{z}$

subject to:

$\boldsymbol{G}\boldsymbol{z}\leq\boldsymbol{h},
\qquad
\boldsymbol{A}\boldsymbol{z}=\boldsymbol{b}$

### 2.1. Linear SVM — Primal Formulation

Implemented a soft-margin Linear SVM that directly optimizes the weight vector ($\boldsymbol{w}$), bias ($b$), and slack variables ($\xi_n$).

The optimization problem is:

$\min_{\boldsymbol{w},b,\boldsymbol{\xi}}
\frac{1}{2}\|\boldsymbol{w}\|^2+C\sum_{n=1}^{N}\xi_n$

subject to:

$y_n(\boldsymbol{w}^T\boldsymbol{x}_n+b)\geq 1-\xi_n$

$\xi_n\geq 0$

The parameter ($C$) controls the trade-off between maximizing the margin and penalizing classification errors.

### 2.2. Explicit Feature Mapping

Implemented a quadratic feature transformation to extend the original 2D feature space:

$\phi(x_1,x_2)=
(x_1,x_2,x_1^2,x_1x_2,x_2^2)$

This allows a linear classifier in the transformed feature space to produce a non-linear decision boundary in the original input space.

### 2.3. Kernel SVM — Dual Formulation

Implemented Kernel SVM using the dual optimization problem:

$\max_{\boldsymbol{\alpha}}
\left[
\sum_{n=1}^{N}\alpha_n
-\frac{1}{2}
\sum_{n=1}^{N}\sum_{m=1}^{N}
\alpha_n\alpha_m y_ny_m
K(\boldsymbol{x}_n,\boldsymbol{x}_m)
\right]$

subject to:

$0\leq\alpha_n\leq C$

$\sum_{n=1}^{N}\alpha_n y_n=0$

Three kernel functions were implemented:

**Linear Kernel**

$K(\boldsymbol{x},\boldsymbol{x}')
=\boldsymbol{x}^T\boldsymbol{x}'$

**Polynomial Kernel**


$K(\boldsymbol{x},\boldsymbol{x}')
=(\boldsymbol{x}^T\boldsymbol{x}'+1)^p$

**Gaussian RBF Kernel**

$K(\boldsymbol{x},\boldsymbol{x}')
=\exp\left(
-\frac{\|\boldsymbol{x}-\boldsymbol{x}'\|^2}{2\gamma}
\right)$

The RBF parameter $\gamma$ controls the kernel bandwidth: smaller values produce wider kernels and smoother influence, while larger values produce narrower, more localized kernels.

Support vectors are identified using non-zero dual coefficients $\alpha_n > \text{tol}$. The bias term is estimated using support vectors with coefficients strictly between zero and $C$.

[↑ Back to contents](#contents)


## 3. Experiments and Results



### 3.1. Linear SVM

Tested the primal Linear SVM on synthetic 2D datasets with different levels of linear separability.

Investigated the influence of $C$ on:

- Decision boundaries and margin widths.
- Number of support vectors.
- The trade-off between margin maximization and classification errors.

The experiments demonstrate that smaller $C$ values impose stronger regularization, allowing more margin violations, while larger values penalize misclassifications more heavily.
<img src="images\img1.png" alt="$Linear Discriminant Analysis$" width="750">
<img src="images\img2.png" alt="$Linear Discriminant Analysis$" width="750">
<img src="images\img3.png" alt="$Linear Discriminant Analysis$" width="750">

### 3.2. Explicit Quadratic Feature Mapping

Applied quadratic feature expansion to transform non-linearly separable data into a higher-dimensional feature space.

The resulting linear decision boundary in the transformed space corresponds to a non-linear boundary in the original 2D space.

<img src="images\img4.png" alt="$Linear Discriminant Analysis$" width="750">

### 3.3. Kernel SVM Comparison

Compared Linear, Polynomial, and RBF kernels on synthetic 2D datasets.

- **Linear Kernel:** Provides a linear decision boundary and performs well when classes are approximately linearly separable.
- **Polynomial Kernel:** Captures non-linear relationships, with model flexibility influenced by polynomial degree $p$ and regularization parameter $C$.
- **RBF Kernel:** Produces flexible non-linear decision boundaries, with kernel bandwidth controlled by $\gamma$.

### 3.4. Polynomial Kernel Experiments

Investigated the influence of polynomial degree and regularization strength using different combinations of $C$ and $p$.

The experiments showed that increasing polynomial degree can reduce the number of support vectors and provide more flexible decision boundaries.

However, a lower number of support vectors does not necessarily indicate better generalization. Model performance must also be evaluated using decision boundaries and classification accuracy.

$p=2$: 

<img src="images\img5.png" alt="$Kernel:poly2$" width="750">

$p=5$:

<img src="images\img6.png" alt="$Kernel:poly5$" width="750">

### 3.5. RBF Kernel Experiments

Evaluated several values of $\gamma$ while keeping $C$ fixed.

The experiments demonstrated that:

- Small $\gamma$ produces a wider kernel bandwidth and smoother decision boundaries.
- Larger $\gamma$ produces more localized influence and potentially more complex boundaries.
- The number of support vectors does not necessarily change monotonically with $\gamma$.

These observations illustrate the importance of selecting an appropriate kernel bandwidth to balance model flexibility and generalization.

<img src="images\img7.png" alt="$Kernel:rbf$" width="750">

[↑ Back to contents](#contents)


## 4. Implementation Details

- **Optimization:** `cvxopt.solvers.qp`
- **Numerical Computing:** `NumPy`
- **Visualization:** `Matplotlib`
- **Synthetic Datasets:** `scikit-learn`
- **Evaluation:** support vector counts and decision boundary visualizations.

All SVM optimization formulations and classifier implementations were developed from scratch. External libraries were used for dataset generation, train/test splitting, evaluation, and visualization rather than for fitting the SVM models.

[↑ Back to contents](#contents)


## 5. My Contribution

- Derived and implemented primal and dual QP formulations, including matrices ($\boldsymbol{P}$), ($\boldsymbol{q}$), ($\boldsymbol{G}$), ($\boldsymbol{h}$), ($\boldsymbol{A}$), and ($\boldsymbol{b}$).
- Implemented Linear SVM and Kernel SVM classifiers from scratch using `cvxopt`.
- Implemented Linear, Polynomial, and Gaussian RBF kernel functions.
- Developed explicit quadratic feature mapping for non-linear classification.
- Generated synthetic 2D datasets with different levels of linear separability.
- Created visualizations of decision boundaries, margins, and support vectors.
- Conducted hyperparameter experiments involving ($C$), polynomial degree ($p$), and RBF bandwidth ($\gamma$).
- Analyzed the influence of hyperparameters on model flexibility, support vector counts, and classification behavior.

[↑ Back to contents](#contents)

