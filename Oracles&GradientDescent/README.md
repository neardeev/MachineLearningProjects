# Task 4: Oracles and Gradient Descent

## Contents
- [Problem](#1-problem)
- [Approach](#2-approach)
- [Experiments and Results](#3-experiments-and-results)
- [Implementation Details](#4-implementation-details)
- [My contribution](#5-my-contribution)


## 1. Problem

This assignment focuses on implementing smooth optimization oracles and gradient-based optimization methods for unconstrained minimization problems.

The main objectives are to:

- Implement line-search strategies: Constant, Armijo backtracking, and strong Wolfe conditions with an Armijo fallback.
- Implement Gradient Descent and an inexact Newton method using Conjugate Gradient (Newton-CG).
- Provide smooth-function oracles for quadratic objectives and L2-regularized binary logistic regression.
- Investigate how the condition number and problem dimension affect Gradient Descent convergence.
- Compare Gradient Descent and Newton-CG on real-world sparse logistic regression datasets.

[↑ Back to contents](#contents)

## 2. Approach

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neardeev/MachineLearningProjects/blob/main/Oracles&GradientDescent/oracles_grad.ipynb)

### Optimization methods

The `LineSearchTool` class supports three step-size strategies:

- **Constant:** uses a fixed step size, $\alpha_k=c$.
- **Armijo:** starts from an initial step and repeatedly halves it until the sufficient-decrease condition is satisfied:
  
  $f(x_k+\alpha d_k)\leq f(x_k)+c_1\alpha\nabla f(x_k)^Td_k.$
- **Wolfe:** uses SciPy's `scalar_search_wolfe2` to search for a step satisfying the Wolfe conditions. If no step is returned, the implementation falls back to Armijo backtracking.

Gradient Descent `gradient_descent_sparse` updates the iterate according to

$x_{k+1}=x_k-\alpha_k\nabla f(x_k).$

The implementation supports a gradient-norm stopping tolerance, an iteration limit, optional tracing, and optional progress output.

Newton-CG `newton_sparse` computes an approximate search direction by solving

$H(x_k)d_k=-\nabla f(x_k)$

with the Conjugate Gradient method. It uses a `LinearOperator` and Hessian-vector products, so the full Hessian matrix does not need to be constructed.

### Smooth-function oracles

`QuadraticOracle` represents

$f(x)=\frac12x^TAx-b^Tx,$

with gradient $\nabla f(x)=Ax-b$ and Hessian $A$.

`SparseLogRegOracle` implements L2-regularized binary logistic regression:

$f(x)=\frac1m\sum_{i=1}^{m}\log\left(1+\exp(-b_i a_i^Tx)\right)
+\frac{\lambda}{2}\|x\|_2^2.$
It operates on CSR sparse matrices and provides the objective, gradient, and Hessian-vector product. The Hessian-vector product is used by Newton-CG without explicitly forming the Hessian.

[↑ Back to contents](#contents)


## 3. Experiments and Results

### 3.1. Gradient Descent trajectories on 2D quadratic functions

**Purpose:** Visualize how the objective's geometry and the step-size strategy affect Gradient Descent trajectories.

Three quadratic problems were used:


| Problem | Matrix $A$) | Condition number |
|---|---|---:|
| Well-conditioned | $A1$ | $\kappa\approx1.5$ |
| Ill-conditioned | $A2$ | $\kappa\approx100$ |
| Correlated variables | $A3$ | $\kappa=9$ |

where:
A1= 
```math
\begin{pmatrix} 3 & 0 \\ 0 & 2 \end{pmatrix}
```
A2= 
```math
\begin{pmatrix}100&0\\0&1\end{pmatrix}
```
A2= 
```math
\begin{pmatrix}5&4\\4&5\end{pmatrix}
```
All problems used $x_0=(5,5)^T$. The step-size configurations were:

| Strategy | Parameters |
|---|---|
| Constant | $c=0.015$ |
| Armijo | $c_1=10^{-4}$, $\alpha_0=0.3$|
| Wolfe | $c_1=10^{-4}$, $c_2=0.9$ |

A three-by-three set of contour and trajectory plots was generated. The plots illustrate the relatively direct trajectories on the well-conditioned problem, the slow progress and narrow valley associated with the ill-conditioned problem, and the rotated contours produced by correlated variables.

For plotting, the notebook performs an additional 40 optimization steps and records those points separately. Therefore, these plotted paths are 40-step visualization trajectories, not necessarily the complete histories of the preceding optimizer calls.

<img src="images\img1.png" alt="$GD trajectories$" width="750">

### 3.2. Dependence of iteration count on condition number and dimension

**Purpose:** Measure how the number of Gradient Descent iterations changes with the condition number for two problem dimensions.

Diagonal quadratic problems were generated with

$A=\{diag}(1,\ldots,\kappa)$
The experiment used dimensions $n\in\{10,100\}$, 13 logarithmically spaced condition numbers from $1$ to $10^6$, and three repetitions for each setting. The initial point was zero, the stopping tolerance was $10^{-6}$, and the maximum iteration count was 20,000. Armijo line search was used with $c_1=10^{-4}$ and initial step size $1.0$.

The plotted results show that the iteration count increases substantially as $\kappa$ grows. The curves for dimensions 10 and 100 are close to one another in this experiment. At large condition numbers, the curves reach the 20,000-iteration limit.

The 20,000-iteration plateau represents the configured maximum, not verified convergence. The notebook plots the iteration counts but does not print the exact values for all condition numbers.

<img src="images\img2.png" alt="$Gradient Descent: Dependence on Condition Number$" width="750">

### 3.3. Gradient Descent and Newton-CG on logistic regression datasets

**Purpose:** Compare objective and gradient-norm convergence against wall-clock time on real-world LIBSVM datasets.

For each dataset, the notebook used L2-regularized logistic regression with $\lambda=1/m$ and $x_0=0$. Gradient Descent used tolerance $10^{-6}$, a maximum of 200 iterations, and Armijo line search with initial step size 1.0. Newton-CG used tolerance $10^{-6}$, a maximum of 20 iterations, Wolfe line search, and CG tolerance $10^{-5}$.

| Dataset | Samples \(m\) | Features \(n\) |
|---|---:|---:|
| `w8a` | 49,749 | 300 |
| `gisette_scale` | 6,000 | 5,000 |
| `real-sim` | 72,309 | 20,958 |

For each run, the notebook plotted the objective $f(x_k)$ and the relative squared gradient norm
$\frac{\|\nabla f(x_k)\|_2^2}{\|\nabla f(x_0)\|_2^2}$
against elapsed time.

Both methods were evaluated on three LIBSVM datasets: w8a, gisette_scale, and real-sim. The experiments compare their convergence behavior and computational efficiency using the objective function, gradient norm, and execution time.

The following table summarizes the final results:

| Dataset |	Method |	Status	| Iterations |	Final gradient norm	Time (sec) |
|---|---|---|---|---|
| w8a |	Gradient Descent	| Not converged	| 200	| 1.018e-2	| 3.07 |
| w8a	| Newton-CG	| Converged	| 9	| 3.259e-7	| 4.69 |
| gisette_scale |	Gradient Descent	| Not converged	| 200	| 1.062	| 178.89 |
| gisette_scale |	Newton-CG	| Converged	| 12	| 8.680e-10	| 382.27 |
| real-sim | Gradient Descent |	Not converged	| 200	| 2.235e-2	| 19.70 |
| real-sim | Newton-CG	| Converged	| 6 |	3.188e-7 |	7.17 |

Newton-CG converged on all three datasets in 6–12 iterations, while Gradient Descent did not reach the stopping criterion within the 200-iteration limit. However, Newton-CG was not always faster: it required more time on `w8a` and `gisette_scale`, but performed better on `real-sim`. This illustrates the trade-off between the number of iterations and the computational cost of each iteration.

**w8a**:

<img src="images\img3.png" alt="$w8a$" width="750">

**gisette_scale**:

<img src="images\img4.png" alt="$gisette_scale$" width="750">

**real-sim**:

<img src="images\img5.png" alt="$real-sim$" width="750">

[↑ Back to contents](#contents)


## 4. Implementation Details

- **Programming language:** Python.
- **Datasets:** `w8a.txt`, `gisette_scale.bz2`, `real-sim.bz2`.
- **Libraries:** NumPy, SciPy (`scipy.sparse`, `scipy.sparse.linalg`, `scipy.optimize`, `scipy.special`), Matplotlib, scikit-learn.
- **Optimization classes and functions:** `LineSearchTool`, `get_line_search_tool`, `gradient_descent_sparse`, and `newton_sparse`.
- **Oracle classes:** `BaseSmoothOracle`, `QuadraticOracle`, and `SparseLogRegOracle`.
- **Sparse computation:** CSR matrices, `LinearOperator`, Conjugate Gradient, and Hessian-vector products are used to support large sparse problems.
- **Data loading:** `sklearn.datasets.load_svmlight_file` loads the LIBSVM datasets.
- **Visualization:** Matplotlib is used for contour plots, optimization trajectories, and convergence curves. The 2D trajectory experiment also imports `plot_levels` and `plot_trajectory` from `plot_trajectory_2d`.

[↑ Back to contents](#contents)


## 5. My Contribution

- Implemented line-search step selection with Constant, Armijo backtracking, and Wolfe strategies, including an Armijo fallback.
- Implemented Gradient Descent with configurable stopping criteria, iteration limits, tracing, and progress output.
- Implemented Newton-CG using Conjugate Gradient and Hessian-vector products.
- Developed quadratic and sparse logistic-regression oracles, including objective and gradient computations and a Hessian-vector product for logistic regression.
- Generated and visualized optimization trajectories for three 2D quadratic problems using three step-size strategies.
- Evaluated the dependence of Gradient Descent iteration counts on condition number for dimensions 10 and 100.
- Compared Gradient Descent and Newton-CG on `w8a`, `gisette_scale`, and `real-sim` using objective and relative squared gradient-norm plots against wall-clock time.

[↑ Back to contents](#contents)
