# Machine Learning Projects

A collection of practical machine learning projects completed as part of a university-level **Machine Learning course**.

The repository covers fundamental machine learning algorithms, statistical methods, classification techniques, dimensionality reduction, and numerical optimization. Each project focuses on understanding the underlying mathematical concepts and implementing algorithms from scratch using Python, followed by experiments, visualizations, and performance analysis.

## Projects

### 1. Principal Component Analysis (PCA) and k-Nearest Neighbors (kNN)

**Topics:** Dimensionality Reduction, Classification, Eigenvalue Decomposition, MNIST

Implementation of PCA and kNN from scratch using NumPy, applied to the MNIST handwritten digit dataset.

**Key features:**
- Implemented PCA using covariance matrix computation and eigenvalue decomposition.
- Analyzed eigenvalue distribution and cumulative explained variance.
- Visualized MNIST data in a reduced-dimensional space.
- Implemented a kNN classifier using Euclidean distance and majority voting.
- Compared classification performance on original and PCA-transformed features.
- Investigated the influence of the number of principal components and neighbors on classification accuracy.

**Results:**
- Reduced dimensionality from 784 to 54 features (approximately 93.1% reduction).
- Achieved 93.9% test accuracy using PCA + kNN, compared to 93.2% using standard kNN.

[View Project](./PCA&kNN/README.md) | [Open Notebook in Google Colab](https://colab.research.google.com/github/neardeev/MachineLearningProjects/blob/main/PCA&kNN/PCA_kNN.ipynb)

---

### 2. Gaussian Distributions, Linear Discriminant Analysis (LDA), and Naive Bayes

**Topics:** Probability Theory, Bayesian Classification, Gaussian Distributions, Statistical Learning

Exploration of Gaussian probability distributions and Bayesian classification, including custom implementations of LDA and Gaussian Naive Bayes.

**Key features:**
- Estimated class means, covariance matrices, and prior probabilities.
- Visualized Bayesian decision boundaries for binary classification.
- Implemented a custom Linear Discriminant Analysis classifier (`myLDA`).
- Implemented a custom Gaussian Naive Bayes classifier (`myNB`).
- Compared classification performance using accuracy, precision, and recall.

**Results:**

| Metric | Gaussian Naive Bayes | LDA |
|---|---:|---:|
| Accuracy | 0.860 | 0.860 |
| Precision | 0.846 | 0.875 |
| Recall | 0.880 | 0.840 |

Both classifiers achieved 86% accuracy, demonstrating comparable overall performance while exhibiting different precision-recall trade-offs.

[View Project](./LDA&NaiveBayes/README.md) | [Open Notebook in Google Colab](https://colab.research.google.com/github/neardeev/MachineLearningProjects/blob/main/LDA&NaiveBayes/LDA_NaiveBayes.ipynb)

---

### 3. Support Vector Machines (SVM)

**Topics:** Binary Classification, Quadratic Programming, Kernel Methods, Support Vectors

Implementation of Linear and Kernel Support Vector Machines from scratch using Quadratic Programming (QP).

**Key features:**
- Implemented soft-margin Linear SVM using the primal formulation.
- Implemented Kernel SVM using the dual formulation.
- Solved optimization problems using `cvxopt.solvers.qp`.
- Implemented Linear, Polynomial, and Gaussian RBF kernels.
- Developed explicit quadratic feature mapping for non-linear classification.
- Visualized decision boundaries, margins, and support vectors.
- Investigated the influence of regularization parameter `C`, polynomial degree `p`, and RBF bandwidth `gamma`.

**Results:**

- **Linear SVM:** On linearly separable data, increasing $C$ reduced the number of support vectors from 36 to 3. On poorly separable data, the number decreased from 84 to 35. For non-linearly separable data, all 200 samples remained support vectors across the tested $C$ values.

- **Polynomial Kernel:** Increasing the polynomial degree reduced the number of support vectors. The degree-5 kernel achieved error-free separation at $C=1$ with 13 support vectors, while the degree-2 kernel achieved it at $C=10$ with 8 support vectors.

- **RBF Kernel:** The number of support vectors varied with $\gamma$, ranging from 41 at $\gamma=0.5$ to 200 at $\gamma=12$. None of the tested $\gamma$ values achieved error-free classification.

[View Project](./SVM/README.md) | [Open Notebook in Google Colab](https://colab.research.google.com/github/neardeev/MachineLearningProjects/blob/main/SVM/SVM.ipynb)

---

### 4. Oracles and Gradient Descent

**Topics:** Numerical Optimization, Gradient Descent, Newton's Method, Conjugate Gradient, Logistic Regression

Implementation and experimental evaluation of gradient-based optimization methods for unconstrained minimization problems.

**Key features:**
- Implemented line-search strategies: Constant, Armijo backtracking, and Wolfe conditions.
- Developed Gradient Descent with configurable stopping criteria.
- Implemented an inexact Newton method using Conjugate Gradient (Newton-CG).
- Developed quadratic and sparse logistic regression oracles.
- Implemented Hessian-vector products for efficient second-order optimization.
- Investigated the influence of condition number and problem dimension on convergence.
- Compared optimization methods on real-world LIBSVM datasets.

**Results:**

Newton-CG converged on all three datasets within 6–12 iterations, while Gradient Descent did not reach the stopping criterion within the configured 200-iteration limit.

| Dataset | Gradient Descent | Newton-CG |
|---|---|---|
| `w8a` | Not converged | Converged (9 iterations) |
| `gisette_scale` | Not converged | Converged (12 iterations) |
| `real-sim` | Not converged | Converged (6 iterations) |

The experiments demonstrate the trade-off between the number of iterations and computational cost per iteration.

[View Project](./Oracles&GradientDescent/README.md) | [Open Notebook in Google Colab](https://colab.research.google.com/github/neardeev/MachineLearningProjects/blob/main/Oracles&GradientDescent/oracles_grad.ipynb)

---

## Technologies and Libraries

The projects are implemented primarily in Python and use the following libraries:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computations and linear algebra |
| SciPy | Scientific computing, optimization, and sparse operations |
| Matplotlib | Data visualization and experimental analysis |
| scikit-learn | Dataset loading, data splitting, evaluation, and estimator interfaces |
| CVXOPT | Quadratic Programming optimization |

## Repository Structure

```text
MachineLearningProjects/
│
├── PCA&kNN/
│   ├── README.md
│   ├── PCA_kNN.ipynb
│   └── images/
│
├── LDA&NaiveBayes/
│   ├── README.md
│   ├── LDA_NaiveBayes.ipynb
│   └── images/
│
├── SVM/
│   ├── README.md
│   ├── SVM.ipynb
│   └── images/
│
├── Oracles&GradientDescent/
│   ├── README.md
│   ├── oracles_grad.ipynb
│   └── images/
│
└── README.md
```

## Learning Objectives

Through these projects, the following concepts and practical skills are explored:

- Understanding the mathematical foundations of machine learning algorithms.
- Implementing algorithms from scratch rather than relying entirely on high-level libraries.
- Applying linear algebra, probability theory, and numerical optimization.
- Working with synthetic and real-world datasets.
- Visualizing data distributions, classification boundaries, and optimization trajectories.
- Evaluating models using appropriate performance metrics.
- Comparing algorithms and analyzing their strengths, limitations, and computational efficiency.

## About

These projects were completed as part of a university Machine Learning course.

The main focus was on developing a deeper understanding of machine learning methods through mathematical derivations, independent implementations, and experimental evaluation.

**Author:** [neardeev](https://github.com/neardeev)

**GitHub:** [github.com/neardeev](https://github.com/neardeev)

---

*This repository documents the practical application of machine learning theory through hands-on implementations and experiments.*
