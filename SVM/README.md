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

The RBF parameter $\gamma$ controls the kernel bandwidth: smaller values produce narrower kernels with more localized influence, while larger values produce wider kernels with smoother influence.

Support vectors are identified using non-zero dual coefficients $\alpha_n > \text{tol}$. The bias term is estimated using support vectors with coefficients strictly between zero and $C$.

[↑ Back to contents](#contents)


## 3. Experiments and Results

### 3.1. Linear SVM

The primal Linear SVM was tested on three synthetic 2D datasets with different levels of linear separability:

- Linearly Separable
- Non-Linearly Separable
- Poorly Separable

The influence of the regularization parameter `C` on the number of support vectors was investigated.

**Linearly Separable Dataset**

| C | Number of Support Vectors |
|---:|---:|
| 0.01 | 36 |
| 0.1 | 9 |
| 1 | 3 |
| 10 | 3 |
| 100 | 3 |

<img src="images\img1.png" alt="$*Linearly Separable Dataset$" width="850">

**Non-Linearly Separable Dataset**

| C | Number of Support Vectors |
|---:|---:|
| 0.01 | 200 |
| 0.1 | 200 |
| 1 | 200 |
| 10 | 200 |
| 100 | 200 |

<img src="images\img2.png" alt="$Non-Linearly Separable Dataset$" width="850">

**Poorly Separable Dataset**

| C | Number of Support Vectors |
|---:|---:|
| 0.01 | 84 |
| 0.1 | 49 |
| 1 | 39 |
| 10 | 36 |
| 100 | 35 |

<img src="images\img3.png" alt="$Poorly Separable Dataset$" width="850">

#### Observations

- **Linearly Separable Dataset:** With a small value of `C = 0.01`, the margin is more flexible, resulting in 36 support vectors. As `C` increases, the number of support vectors decreases. For `C >= 1`,the dataset is classified without errors, and the solution stabilizes at 3 support vectors, indicating that the dataset can be separated with a maximum-margin hyperplane.

- **Non-Linearly Separable Dataset:** All 200 samples become support vectors for every tested value of `C`. A linear decision boundary cannot adequately represent the circular structure of the data, regardless of the regularization parameter.

- **Poorly Separable Dataset:** The number of support vectors decreases from 84 to 35 as `C` increases. A stricter penalty for classification errors leads to a more constrained margin. However, the number of support vectors remains higher than for the linearly separable dataset because of the overlap between classes.

Overall, the experiments demonstrate that the effect of `C` depends on the structure of the dataset. Increasing `C` generally reduces the number of support vectors in the linearly and poorly separable cases, while it has no effect on the support vector count for the non-linearly separable dataset.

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

Investigated the influence of polynomial degree (`p`) and regularization parameter (`C`) on the decision boundary and the number of support vectors.


**Polynomial Kernel, degree = 2**

| C | Number of Support Vectors |
|---:|---:|
| 0.01 | 200 |
| 0.1 | 143 |
| 1 | 29 |
| 10 | 8 |
| 100 | 6 |

<img src="images\img5.png" alt="$Kernel:poly2$" width="850">

**Polynomial Kernel, degree = 5**

| C | Number of Support Vectors |
|---:|---:|
| 0.01 | 106 |
| 0.1 | 25 |
| 1 | 13 |
| 10 | 13 |
| 100 | 13 |

<img src="images\img6.png" alt="$Kernel:poly5$" width="850">

#### Observations

- **Effect of polynomial degree:** Increasing the polynomial degree from 2 to 5 substantially reduces the number of support vectors at the same values of `C`. For example, at `C = 0.1`, the number decreases from 143 to 25, while at `C = 0.01`, it decreases from 200 to 106. This indicates that a higher-degree polynomial kernel provides a more flexible decision boundary.

- **Effect of regularization for degree = 2:** The number of support vectors decreases from 200 to 6 as `C` increases. The decision boundary achieves error-free separation at `C = 10`.

- **Effect of regularization for degree = 5:** Error-free separation is achieved at a lower regularization value, `C = 1`, with 13 support vectors. Increasing `C` further does not change the number of support vectors.

Overall, increasing the polynomial degree allows the model to achieve error-free separation with a smaller value of `C` and substantially fewer support vectors. However, a lower support vector count does not necessarily imply better generalization, so decision boundaries and classification accuracy should also be considered.


### 3.5. RBF Kernel Experiments

Investigated the influence of the RBF kernel parameter (`gamma`) while keeping the regularization parameter fixed at `C = 1`.

#### Experimental Results

| Gamma | Number of Support Vectors |
|---:|---:|
| 0.01 | 119 |
| 0.5 | 41 |
| 1 | 60 |
| 12 | 200 |

<img src="images\img7.png" alt="$Kernel:rbf$" width="850">

#### Observations

- **Gamma = 0.01:** The very narrow kernel bandwidth results in highly localized influence of individual training samples. The model can produce a more flexible decision boundary.

- **Gamma = 0.5:** The number of support vectors reaches its minimum (41) among the tested configurations. This suggests a more compact SVM solution.

- **Gamma = 1:** The number of support vectors increases to 60, showing that the support vector count does not change monotonically with the kernel parameter.

- **Gamma = 12:** The very wide kernel bandwidth results in all 200 training samples becoming support vectors.

Classification errors were observed for all tested values of `gamma`, meaning that none of the tested configurations achieved perfect separation of the training data.

Overall, the experiments demonstrate that the RBF kernel parameter controls the width of the kernel and influences the resulting decision boundary and number of support vectors. Among the tested configurations, `gamma = 0.5` produced the smallest number of support vectors, but this alone does not establish better classification performance or generalization.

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

