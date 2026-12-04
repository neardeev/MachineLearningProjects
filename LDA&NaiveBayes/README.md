# Task 2: Gaussian Distribution, Linear Discriminant Analysis, and Naive Bayes

## Contents
- [Problem](#1-problem)
- [Approach](#2-approach)
- [Experiments and Results](#3-experiments-and-results)
- [Implementation Details](#4-implementation-details)
- [My contribution](#5-my-contribution)


## 1. Problem

This project explores Gaussian probability distributions, Bayesian classification, Linear Discriminant Analysis (LDA), and Gaussian Naive Bayes.

The main objectives are:
- Estimate class means, covariance matrices, and prior probabilities.
- Visualize Bayesian decision boundaries for binary classification.
- Implement a custom LDA classifier.
- Implement a custom Gaussian Naive Bayes classifier.
- Compare both classifiers using accuracy, precision, and recall.

[↑ Back to contents](#contents)

  
## 2. Approach

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neardeev/MachineLearningProjects/blob/main/LDA&NaiveBayes/LDA_NaiveBayes.ipynb)

### 2.1 Bayesian Binary Classification

A synthetic two-dimensional binary classification dataset was generated using multivariate Gaussian distributions.

Each class was defined by its own mean vector and covariance matrix. The following parameters were estimated from the generated data:
- Class means ($\mu_0$ and $\mu_1$)
- Class covariance matrices ($C_0$ and $C_1$)
- Class prior probabilities ($p(y=0)$ and $p(y=1)$ )

The class posterior scores were calculated using:

$p(x|y=c)p(y=c)$

The difference between the two scores was visualized as a heatmap. The decision boundary was obtained by plotting the zero-level contour:

$p(x|y=0)p(y=0)-p(x|y=1)p(y=1)=0$

This visualization demonstrates how Bayesian classification separates two classes using their probability distributions.

<img src="images\img1.png" alt="Bayesian Binary Classification" width="750">


### 2.2. Linear Discriminant Analysis (LDA)

LDA assumes that the classes follow Gaussian distributions with a shared covariance matrix:

$C_0=C_1=C$

Under this assumption, the decision boundary is linear.

A custom binary LDA classifier (`myLDA`) was implemented using the `sklearn.base.BaseEstimator` interface.

The `fit()` method estimates:
- Class prior probabilities
- Class mean vectors
- Pooled covariance matrix
- Inverse covariance matrix
- Linear decision boundary parameters

The pooled covariance matrix is calculated as:


$C=\frac{(X_0-\mu_0)^T(X_0-\mu_0)+(X_1-\mu_1)^T(X_1-\mu_1)}{N-2}$

The classifier calculates the linear decision function:


$f(x)=x^Tw+b$


The predicted class is determined by the sign of this function.



A synthetic dataset with two classes sharing the same covariance matrix was generated. The implemented LDA classifier was used to predict labels over a two-dimensional grid and visualize the resulting linear decision boundary.

<img src="images\img2.png" alt="$Linear Discriminant Analysis$" width="750">

### 2.3. Gaussian Naive Bayes

Gaussian Naive Bayes assumes that features are conditionally independent given the class label.

Each feature is modeled using a one-dimensional Gaussian distribution:


$p(x_j|y=c)=
\frac{1}{\sqrt{2\pi\sigma_{cj}^2}}
\exp\left(
-\frac{(x_j-\mu_{cj})^2}{2\sigma_{cj}^2}
\right)$

The implementation (`myNB`) estimates the following parameters for each class:
- Class prior probability
- Mean of each feature
- Variance of each feature

To improve numerical stability, the classifier calculates log-posterior scores instead of multiplying many small probabilities.

The predicted class is the one with the highest log-posterior score:

$\hat{y}=\arg\max_c \log p(y=c|x)$



The Gaussian Naive Bayes classifier was trained on a two-dimensional dataset and used to visualize its decision boundary.

<img src="images\img3.png" alt="$Gaussian Naive Bayes$" width="750">


[↑ Back to contents](#contents)


## 3. Experiments and Results

Both custom classifiers were evaluated on a synthetic binary classification dataset generated using `sklearn.datasets.make_classification`.

The dataset contained 500 samples and two features. It was split into training and test sets, with 70% used for training and 30% for testing.

The models were evaluated using three metrics:
- **Accuracy** — the proportion of correctly classified samples.
- **Precision** — the proportion of predicted positive samples that are actually positive.
- **Recall** — the proportion of actual positive samples correctly identified.

| Metric | Gaussian Naive Bayes | LDA |
|---|---:|---:|
| Accuracy | 0.860 | 0.860 |
| Precision | 0.846 | 0.875 |
| Recall | 0.880 | 0.840 |


Both classifiers achieved the same accuracy of **0.86**, showing comparable overall classification performance on this dataset.

However, their precision and recall values differed:

- **LDA achieved higher precision (0.875)** compared to Naive Bayes (0.846). This means that LDA produced fewer false positive predictions.
- **Naive Bayes achieved higher recall (0.880)** compared to LDA (0.840). This means that Naive Bayes identified a larger proportion of actual positive samples and produced fewer false negatives.

[↑ Back to contents](#contents)


## 4. Implementation Details

- **Language:** Python
- **Libraries:** NumPy, Matplotlib, SciPy, scikit-learn
- **Classifiers:** Custom implementations of LDA `myLDA` and Gaussian Naive Bayes `myNB`
- **Evaluation metrics:** Accuracy, Precision, Recall
- **Dataset:** Synthetic datasets generated using NumPy and scikit-learn

[↑ Back to contents](#contents)


## 5. My Contribution
- Estimated class means, covariance matrices, and prior probabilities.
- Visualized Bayesian decision boundaries for binary classification.
- Implemented a custom LDA classifier.
- Implemented a custom Gaussian Naive Bayes classifier.
- Compared both classifiers using accuracy, precision, and recall.
- Analyzed the experimental results and compared the strengths of the two classification approaches

[↑ Back to contents](#contents)

