# Task 1: Principal Component Analysis (PCA) and k-Nearest Neighbors (kNN)

## Contents
- [Problem](#1-problem)
- [Approach](#2-approach)
- [Experiments and Results](#3-experiments-and-results)
- [Implementation Details](#4-implementation-details)
- [My contribution](#5-my-contribution)

## 1. Problem

Implement Principal Component Analysis (PCA) and a k-Nearest Neighbors (kNN) classifier from scratch and apply them to the MNIST handwritten digit dataset.

The main objectives are to:

- Implement PCA using eigenvalue decomposition of the covariance matrix.
- Analyze the distribution of eigenvalues and cumulative explained variance.
- Reduce the dimensionality of MNIST images while preserving important information.
- Visualize digit classes in a lower-dimensional PCA space.
- Implement a kNN classifier using Euclidean distance and majority voting.
- Compare classification performance on raw pixel features and PCA-transformed features.
- Investigate the influence of the number of principal components and the number of neighbors on classification accuracy.

[↑ Back to contents](#contents)


## 2. Approach

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neardeev/MachineLearningProjects/blob/main/PCA&kNN/PCA_kNN.ipynb)

### 2.1. Dataset Preparation

Used the MNIST dataset containing handwritten digit images.

Each image has dimensions of 28 × 28 pixels and is flattened into a 784-dimensional feature vector.

The training dataset was used for the experiments. A subset of 5,000 samples was selected and split into training and testing sets using an 80/20 ratio.

### 2.2. Principal Component Analysis (PCA)

Implemented a custom PCA class (`my_PCA`) using NumPy.

The algorithm consists of the following steps:

1. **Centering the data:** Subtract the mean of each feature from the corresponding observations.

$X_{\text{centered}} = X - \mu$

2. **Computing the covariance matrix:**

$C = X_{\text{centered}}^T X_{\text{centered}}$

3. **Eigenvalue decomposition:** Compute eigenvalues and eigenvectors of the covariance matrix.


$C v_i = \lambda_i v_i$


4. **Sorting principal components:** Sort eigenvalues and their corresponding eigenvectors in descending order.

5. **Dimensionality reduction:** Project the centered data onto the selected principal components.

$Y = X_{\text{centered}} V$


The implementation retains up to 64 principal components for subsequent analysis and classification experiments.

### 2.3. Explained Variance Analysis

Analyzed the distribution of eigenvalues and calculated the cumulative explained variance ratio:


$R_k = \frac{\sum_{i=1}^{k}\lambda_i}
{\sum_{i=1}^{d}\lambda_i}$

This measures how much of the total data variance is preserved when using the first \(k\) principal components.

### 2.4. k-Nearest Neighbors (kNN)

Implemented a custom kNN classifier (`my_kNN`) using NumPy.

The classification procedure is:

1. Compute Euclidean distances between a test sample and all training samples.


$d(x,x_i)=\sqrt{\sum_{j=1}^{d}(x_j-x_{ij})^2}$


2. Select the $k$ nearest neighbors.
3. Determine the most frequent class among the selected neighbors using majority voting.
4. Assign the most frequent class as the prediction.

The implementation uses the `Counter` class to perform majority voting.

[↑ Back to contents](#contents)


## 3. Experiments and Results

### 3.1. MNIST Data Visualization

Visualized sample handwritten digit images to inspect the dataset and its class labels.

<img src="images\img1.png" alt="$MNIST Data Visualization$" width="750">

### 3.2. Eigenvalue Distribution

Plotted the distribution of PCA eigenvalues to examine how variance is distributed across principal components.

The eigenvalues are sorted in descending order, allowing the most informative components to be identified.

<img src="images\img2.png" alt="$Eigenvalue Distribution$" width="750">

### 3.3. Cumulative Explained Variance

Calculated and visualized the cumulative explained variance ratio.

**Observation:** The first 15 principal components capture approximately 60% of the total variance. This demonstrates that a relatively small number of components can represent a substantial portion of the information in the original 784-dimensional dataset.

<img src="images\img3.png" alt="$Cumulative Explained Variance$" width="750">

### 3.4. Two-Dimensional PCA Visualization

Projected MNIST samples onto the first two principal components and visualized the resulting points using a scatter plot, with colors representing digit classes.

**Observation:** The digit classes exhibit significant overlap in the two-dimensional PCA space and are not linearly separable. The first two components are therefore insufficient for accurately distinguishing all digit classes.

<img src="images\img4.png" alt="$Two-Dimensional PCA Visualization$" width="750">

### 3.5. Classification Performance Comparison

To evaluate the effect of PCA on classification performance, I compared kNN using the original MNIST features with kNN using PCA-transformed features.

The hyperparameters were selected using a validation set, while the test set was used for the final evaluation.

Two comparisons were performed:

1. **Same number of neighbors:** Raw kNN and PCA + kNN were evaluated using `k = 7`. Raw kNN achieved an accuracy of **0.932**, while PCA + kNN achieved **0.939**.
2. **Optimized Raw kNN:** The best number of neighbors for Raw kNN was `k = 4`, resulting in a test accuracy of **0.932**.

| Model | Number of features | k | Test accuracy |
|---|---:|---:|---:|
| Raw kNN (same k as PCA) | 784 | 7 | 0.932 |
| PCA + kNN | 54 | 7 | 0.939 |
| Raw kNN (best k) | 784 | 4 | 0.932 |

PCA reduced the feature dimensionality from 784 to 54 features, corresponding to approximately **93.1% fewer features**.

The results show that PCA slightly improved classification accuracy while significantly reducing the dimensionality of the data. Although the accuracy improvement was modest (0.7 percentage points), the reduction in the number of features is substantial.

[↑ Back to contents](#contents)


## 4. Implementation Details

- **Dataset:** MNIST handwritten digits.
- **Programming Language:** Python.
- **Numerical Computing:** NumPy.
- **Visualization:** Matplotlib.
- **Data Splitting:** `scikit-learn` (`train_test_split`).
- **Evaluation:** `scikit-learn` (`accuracy_score`).
- **Classification:** Custom kNN implementation.
- **Dimensionality Reduction:** Custom PCA implementation.

Both PCA and kNN were implemented from scratch. External libraries were used for dataset loading, data splitting, evaluation, and visualization rather than for fitting the PCA or kNN models.

[↑ Back to contents](#contents)


## 5. My Contribution

- Implemented PCA from scratch using covariance matrix computation and eigenvalue decomposition.
- Implemented data centering, principal component sorting, and projection into a reduced feature space.
- Analyzed eigenvalue distribution and cumulative explained variance.
- Visualized MNIST samples and digit class distributions in the first two principal components.
- Implemented a kNN classifier from scratch using Euclidean distance and majority voting.
- Evaluated kNN on the original 784-dimensional pixel features.
- Combined PCA and kNN to investigate the effect of dimensionality reduction on classification.
- Performed a grid search over the number of principal components and the number of nearest neighbors to identify the best-performing configuration.\

[↑ Back to contents](#contents)

