# Unsupervised Learning and Ensemble Learning

## 1. Introduction to Unsupervised Learning

### 1.1 What is Unsupervised Learning?

Unsupervised Learning is a type of Machine Learning in which a model learns patterns, structures, and relationships from data without using predefined output labels.

In supervised learning, the model is trained using input data along with their correct outputs. However, in unsupervised learning, only input data is provided. The algorithm independently discovers hidden patterns and groups within the dataset.

**Example:**

Consider an online shopping platform containing customer information such as:

- Age
- Annual income
- Purchase frequency
- Total spending

The dataset does not contain predefined customer categories. An unsupervised learning algorithm can analyze these features and automatically group customers with similar purchasing behaviour.

These groups may represent:

- High-value customers
- Regular customers
- Occasional customers
- Low-spending customers

### 1.2 Characteristics of Unsupervised Learning

1. **Unlabelled Data:** The dataset does not contain predefined output labels.
2. **Pattern Discovery:** Identifies hidden structures and relationships.
3. **Automatic Grouping:** Groups similar observations based on their characteristics.
4. **Exploratory Analysis:** Helps understand large and complex datasets.
5. **No Direct Target Prediction:** The primary objective is to discover patterns rather than predict a known output.

### 1.3 Difference Between Supervised, Unsupervised and Reinforcement Learning

| Feature | Supervised Learning | Unsupervised Learning | Reinforcement Learning |
|---|---|---|---|
| Training Data | Labelled | Unlabelled | Interaction-based |
| Output | Known target | Hidden patterns or groups | Actions and rewards |
| Main Objective | Predict output | Discover structure | Maximize reward |
| Feedback | Correct answers | No direct feedback | Rewards or penalties |
| Examples | Classification, Regression | Clustering, Association | Game-playing, Robotics |

### 1.4 Need for Unsupervised Learning

Unsupervised learning is useful when labelled data is unavailable, expensive, or difficult to obtain.

**Major reasons:**

1. **Discover Hidden Patterns:** Identifies relationships that may not be obvious through manual analysis.
2. **Customer Segmentation:** Divides customers into groups according to their behaviour and preferences.
3. **Data Exploration:** Helps understand the structure and distribution of large datasets.
4. **Anomaly Detection:** Helps identify unusual observations that differ from normal patterns.
5. **Data Compression:** Helps reduce complexity by grouping similar observations or identifying compact representations.
6. **Feature Learning:** Can discover useful patterns that support further Machine Learning tasks.

### 1.5 Basic Concepts Used in Clustering

Before understanding clustering algorithms, it is important to understand the following terms:

**1. Cluster:** A collection of data points that are more similar to one another than to points in other groups.

**2. Similarity:** A measure of how closely two data points resemble each other.

**3. Distance Metric:** A mathematical method used to calculate the distance between two data points.

Common distance measures include:

- Euclidean Distance
- Manhattan Distance
- Minkowski Distance
- Cosine Distance

**Euclidean Distance Formula:**

For two points \(A(x_1,y_1)\) and \(B(x_2,y_2)\):

\[
d(A,B)=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

**4. Centroid:** The average position of all data points belonging to a cluster.

**5. Medoid:** An actual data point selected as the representative centre of a cluster.

**6. Outlier:** A data point that is significantly different from the majority of observations.

**7. Intra-Cluster Distance:** Measures the distance between data points within the same cluster. Smaller values generally indicate more compact clusters.

**8. Inter-Cluster Distance:** Measures the separation between different clusters. Larger values generally indicate better-separated clusters.

---

## 2. Introduction to Clustering

### 2.1 What is Clustering?

Clustering is an unsupervised learning technique that divides a dataset into groups called clusters based on similarities between data points.

Data points belonging to the same cluster have similar characteristics, whereas points belonging to different clusters are comparatively dissimilar.

The main objective is to achieve:

- High similarity within the same cluster.
- Low similarity between different clusters.
- Compact and meaningful groups.

**Example:**

A college wants to group students according to their academic performance.

The clustering algorithm may automatically identify:

- Cluster 1: Students with consistently high marks.
- Cluster 2: Students with average performance.
- Cluster 3: Students requiring additional academic support.

No predefined student categories are required during training.

### 2.2 Need for Clustering

Clustering is required for:

1. **Customer Segmentation:** Grouping customers based on purchasing habits.
2. **Document Organization:** Grouping similar documents and articles.
3. **Image Segmentation:** Dividing an image into meaningful regions.
4. **Market Research:** Identifying groups of customers with similar preferences.
5. **Anomaly Analysis:** Identifying unusual observations.
6. **Biological Research:** Grouping organisms or genes based on similarities.
7. **Recommendation Systems:** Discovering groups of users with similar interests.

### 2.3 Types of Clustering

Clustering algorithms can be classified into different categories based on how they form clusters.

| Clustering Type | Description | Algorithms |
|---|---|---|
| Partitioning-Based | Divides data into a fixed number of clusters | K-Means, K-Medoids |
| Hierarchical | Creates a tree-like structure of clusters | Agglomerative, Divisive |
| Density-Based | Groups closely packed data points | DBSCAN |
| Distribution-Based | Assumes data is generated from probability distributions | Gaussian Mixture Model |
| Grid-Based | Divides the data space into grid cells | STING, CLIQUE |

The major clustering techniques covered in this section are hierarchical, partitioning, density-based and distribution-based clustering.

---

## 3. Hierarchical Clustering

### 3.1 Introduction

Hierarchical Clustering is an unsupervised learning technique that creates a hierarchy of clusters.

Instead of directly dividing the dataset into a fixed number of clusters, it builds a tree-like structure showing how individual data points or groups are connected.

This structure is called a **Dendrogram**.

Hierarchical clustering is mainly divided into two methods:

1. Agglomerative Clustering
2. Divisive Clustering

### 3.2 Agglomerative Clustering

Agglomerative Clustering is a bottom-up hierarchical clustering technique.

Initially, every data point is treated as an individual cluster. The algorithm repeatedly combines the two closest clusters until all points form one cluster or the required number of clusters is obtained.

**Working Steps:**

1. Consider each data point as a separate cluster.
2. Calculate the distance between all clusters.
3. Identify the two closest clusters.
4. Merge these clusters into one cluster.
5. Recalculate the distances between the newly formed cluster and the remaining clusters.
6. Repeat the process until the stopping condition is satisfied.
7. Use the dendrogram to select the required number of clusters.

**Example:**

Consider five data points: A, B, C, D and E.

Initially:

- Cluster 1 = A
- Cluster 2 = B
- Cluster 3 = C
- Cluster 4 = D
- Cluster 5 = E

If A and B are closest, they are merged into one cluster.

The process continues until larger groups are formed.

**Linkage Methods**

Linkage determines how the distance between two clusters is calculated.

**1. Single Linkage**

Calculates the minimum distance between any two points belonging to different clusters.

\[
D(A,B)=\min_{a\in A,b\in B}d(a,b)
\]

- Can create long and irregular clusters.
- May suffer from the chaining effect.

**2. Complete Linkage**

Calculates the maximum distance between any two points belonging to different clusters.

\[
D(A,B)=\max_{a\in A,b\in B}d(a,b)
\]

- Usually produces compact clusters.
- Can be affected by outliers.

**3. Average Linkage**

Calculates the average distance between all pairs of points from two different clusters.

\[
D(A,B)=\frac{1}{|A||B|}
\sum_{a\in A}\sum_{b\in B}d(a,b)
\]

- Provides a balance between single and complete linkage.

**4. Ward's Linkage**

Merges clusters that produce the smallest increase in within-cluster variance.

- Generally produces compact clusters.
- Commonly used with Euclidean distance.

### 3.3 Divisive Clustering

Divisive Clustering is a top-down hierarchical clustering technique.

Initially, all data points belong to one large cluster. The algorithm repeatedly divides the cluster into smaller clusters until the required number of groups is obtained or every data point becomes a separate cluster.

**Working Steps:**

1. Consider the entire dataset as one cluster.
2. Identify the most appropriate cluster to divide.
3. Split the selected cluster into smaller clusters.
4. Evaluate the resulting groups.
5. Continue dividing until the stopping condition is reached.

**Example:**

Suppose a company has 100 employees.

Initially, all employees belong to one cluster. The algorithm may divide them into technical and non-technical employees. These groups can then be divided further according to departments or responsibilities.

### 3.4 Dendrogram

A Dendrogram is a tree-like diagram used to represent the merging or splitting process in hierarchical clustering.

It displays:

- Individual data points.
- The order in which clusters are combined.
- The distance at which clusters are merged.
- Possible cluster groupings.

A horizontal cut across the dendrogram determines the number of clusters.

**Advantages of Hierarchical Clustering**

1. Does not require the number of clusters to be specified initially.
2. Provides a visual representation through dendrograms.
3. Helps understand relationships between data points.
4. Supports different distance and linkage methods.
5. Useful for exploratory data analysis.

**Limitations of Hierarchical Clustering**

1. Computationally expensive for large datasets.
2. Sensitive to noise and outliers.
3. Early merging or splitting decisions generally cannot be reversed.
4. Results depend on the selected distance and linkage method.
5. Selecting the appropriate number of clusters may require interpretation.

### 3.5 Agglomerative Clustering Using Python

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Generate sample dataset
X, y = make_blobs(
    n_samples=100,
    centers=3,
    random_state=42
)

# Create dendrogram
Z = linkage(X, method="ward")

plt.figure(figsize=(10, 5))
dendrogram(Z)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()

# Apply Agglomerative Clustering
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

labels = model.fit_predict(X)

# Visualize clusters
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis"
)

plt.title("Agglomerative Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()
```

---

## 4. Partitioning-Based Clustering

### 4.1 Introduction

Partitioning-Based Clustering divides a dataset into a predefined number of clusters.

Each data point belongs to one cluster, and the algorithm attempts to group similar observations while minimizing the distance between data points and their representative cluster centres.

The two important partitioning algorithms are:

1. K-Means Clustering
2. K-Medoids Clustering

---

## 5. K-Means Clustering Algorithm

### 5.1 What is K-Means Clustering?

K-Means is a partitioning-based unsupervised learning algorithm that divides a dataset into K clusters.

Each cluster is represented by a centroid, which is calculated as the mean position of all data points belonging to that cluster.

The algorithm assigns each data point to the nearest centroid and repeatedly updates the centroids until the clusters become stable.

Here, K represents the number of clusters specified before training.

**Example:**

A shopping company wants to divide customers into three groups based on annual income and spending score.

By choosing K = 3, the K-Means algorithm creates three customer groups based on similarities in their features.

### 5.2 Objective of K-Means

The main objective of K-Means is to minimize the Within-Cluster Sum of Squares (WCSS).

WCSS measures the sum of squared distances between each data point and the centroid of its assigned cluster.

**Formula:**

\[
WCSS=\sum_{j=1}^{K}\sum_{x_i\in C_j}
\|x_i-\mu_j\|^2
\]

Where:

- K = Number of clusters.
- \(C_j\) = Data points belonging to cluster j.
- \(x_i\) = Individual data point.
- \(\mu_j\) = Centroid of cluster j.
- \(\|x_i-\mu_j\|^2\) = Squared Euclidean distance from the point to its centroid.

The algorithm attempts to minimize this value.

### 5.3 Working of K-Means Algorithm

The K-Means algorithm works through the following steps:

**Step 1: Select the Number of Clusters**

Choose the value of K based on the required number of groups.

For example, K = 3 means the dataset will be divided into three clusters.

**Step 2: Initialize Centroids**

Select K initial centroids from the dataset.

Centroids can be initialized randomly or by using the K-Means++ method.

**Step 3: Calculate Distance**

Calculate the distance between every data point and each centroid.

Euclidean distance is commonly used.

**Step 4: Assign Data Points**

Assign each data point to the cluster whose centroid is nearest.

**Step 5: Update Centroids**

Calculate the mean of all data points belonging to each cluster.

The new mean becomes the updated centroid.

\[
\mu_j=\frac{1}{|C_j|}
\sum_{x_i\in C_j}x_i
\]

**Step 6: Repeat the Process**

Repeat distance calculation, assignment and centroid updating.

**Step 7: Stop the Algorithm**

The algorithm stops when:

- Centroids no longer change significantly.
- Cluster assignments remain unchanged.
- The maximum number of iterations is reached.

### 5.4 K-Means++ Initialization

K-Means++ is an improved centroid initialization technique.

It selects initial centroids in a way that generally spreads them across the dataset.

**Working:**

1. Select the first centroid randomly.
2. Calculate the squared distance of every data point from its nearest selected centroid.
3. Select the next centroid with probability proportional to this squared distance.
4. Repeat until K centroids are selected.
5. Continue with the standard K-Means algorithm.

K-Means++ generally provides better initialization than simple random selection.

### 5.5 Advantages of K-Means

1. Simple and easy to understand.
2. Easy to implement.
3. Computationally efficient for many datasets.
4. Works effectively with large numerical datasets.
5. Produces understandable cluster centres.
6. Useful for customer segmentation and pattern discovery.

### 5.6 Limitations of K-Means

1. The number of clusters K must be selected before training.
2. Results depend on initial centroid selection.
3. Sensitive to outliers because centroids are calculated using means.
4. Performs poorly with irregularly shaped clusters.
5. Can struggle when clusters have different densities or sizes.
6. Requires numerical features and a meaningful distance measure.
7. Feature scaling is important when variables have different ranges.
8. May converge to a local optimum rather than the global optimum.

### 5.7 Importance of Feature Scaling

K-Means uses distance calculations. Therefore, features with larger numerical ranges can dominate the clustering process.

For example:

- Age may range from 18 to 70.
- Annual income may range from 10,000 to 1,000,000.

Income may dominate the distance calculation if the features are not scaled.

Standardization or normalization helps bring features to comparable scales.

### 5.8 K-Means Implementation Using Python

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Generate sample dataset
X, y = make_blobs(
    n_samples=200,
    centers=3,
    random_state=42
)

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create K-Means model
model = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    random_state=42
)

# Train the model and predict clusters
labels = model.fit_predict(X_scaled)

# Display cluster information
print("Cluster Labels:")
print(labels)

print("Inertia:", model.inertia_)

# Visualize clusters
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis"
)

plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Centroids"
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()
```

---

## 6. Methods for Selecting the Optimal Number of Clusters

Selecting the correct value of K is important because the quality of K-Means clustering depends on the number of clusters.

Two commonly used evaluation techniques are:

1. Elbow Method
2. Silhouette Method

### 6.1 Elbow Method

The Elbow Method is used to estimate the appropriate number of clusters in K-Means.

It calculates WCSS for different values of K and plots the results on a graph.

As the number of clusters increases, WCSS generally decreases because data points become closer to their assigned centroids.

The objective is to identify the point where the decrease in WCSS becomes less significant.

This point is called the **Elbow Point**.

**Working Steps:**

1. Select a range of K values, such as 1 to 10.
2. Apply K-Means separately for each K value.
3. Calculate WCSS for every model.
4. Plot K values on the X-axis.
5. Plot WCSS on the Y-axis.
6. Identify the point where the curve starts becoming less steep.
7. Select that K value as a possible number of clusters.

**Example:**

Suppose WCSS decreases significantly from K = 1 to K = 3 but only slightly after K = 3.

K = 3 may be a suitable choice because additional clusters provide relatively small improvements.

**Python Implementation:**

```python
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# Generate dataset
X, y = make_blobs(
    n_samples=200,
    centers=4,
    random_state=42
)

wcss = []

# Calculate WCSS for different K values
for k in range(1, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X)

    wcss.append(model.inertia_)

# Plot Elbow graph
plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.show()
```

**Advantages:**

- Simple to understand.
- Easy to implement.
- Helps identify a reasonable number of clusters.
- Useful for K-Means optimization.

**Limitations:**

- The elbow point may not always be clearly visible.
- Different datasets may produce ambiguous curves.
- It does not directly measure how well-separated clusters are.

### 6.2 Silhouette Method

The Silhouette Method evaluates the quality of clustering by measuring how closely a data point belongs to its own cluster compared with other clusters.

It considers two distances:

**1. Intra-Cluster Distance (a):**

The average distance between a data point and all other points in the same cluster.

**2. Nearest-Cluster Distance (b):**

The average distance between a data point and the points in the nearest different cluster.

**Silhouette Score Formula:**

\[
s=\frac{b-a}{\max(a,b)}
\]

Where:

- a = Average distance within the same cluster.
- b = Lowest average distance to another cluster.
- s = Silhouette coefficient.

The silhouette score ranges from -1 to +1.

**Interpretation:**

| Score | Meaning |
|---|---|
| Close to +1 | Data point is well matched to its own cluster |
| Close to 0 | Data point may lie between two clusters |
| Close to -1 | Data point may be assigned to an incorrect cluster |

The average silhouette score can be used to compare different clustering configurations.

**Python Implementation:**

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Generate dataset
X, y = make_blobs(
    n_samples=200,
    centers=4,
    random_state=42
)

scores = []

# Evaluate different cluster counts
for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    scores.append(score)

    print("K =", k, "Silhouette Score =", score)

# Plot scores
plt.plot(
    range(2, 11),
    scores,
    marker="o"
)

plt.title("Silhouette Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.show()
```

**Advantages:**

1. Measures cluster cohesion and separation.
2. Helps compare different numbers of clusters.
3. Provides an interpretable score.
4. Can identify poorly separated clusters.

**Limitations:**

1. Can be computationally expensive for large datasets.
2. Interpretation depends on the dataset structure.
3. A high average score does not guarantee that every cluster is meaningful.
4. Requires at least two clusters and fewer clusters than data points.

### 6.3 Difference Between Elbow and Silhouette Methods

| Feature | Elbow Method | Silhouette Method |
|---|---|---|
| Main Purpose | Estimate optimal K | Evaluate clustering quality |
| Measurement | WCSS | Silhouette Score |
| Range | Non-negative | -1 to +1 |
| Evaluation | Cluster compactness | Compactness and separation |
| Best Result | Clear elbow point | Higher average score |
| Limitation | Elbow may be unclear | Can be expensive |

---

## 7. K-Medoids Clustering

### 7.1 What is K-Medoids?

K-Medoids is a partitioning-based clustering algorithm similar to K-Means.

However, instead of representing a cluster using the mean of its data points, K-Medoids selects an actual data point as the cluster centre.

This representative data point is called a **Medoid**.

The algorithm attempts to minimize the total dissimilarity between data points and their assigned medoids.

### 7.2 Working of K-Medoids

A commonly used K-Medoids algorithm is Partitioning Around Medoids (PAM).

**Working Steps:**

1. Select K actual data points as initial medoids.
2. Assign every data point to its nearest medoid.
3. Calculate the total clustering cost.
4. Select a medoid and consider replacing it with a non-medoid data point.
5. Calculate the new clustering cost.
6. Accept the replacement if it reduces the total cost.
7. Repeat the process until no beneficial swap is found.

### 7.3 Advantages of K-Medoids

1. More resistant to outliers than K-Means.
2. Uses actual data points as cluster representatives.
3. Can work with different distance or dissimilarity measures.
4. Useful when calculating a meaningful average is not possible.
5. Can be applied to certain non-numerical data when an appropriate dissimilarity measure is available.

### 7.4 Limitations of K-Medoids

1. Generally more computationally expensive than K-Means.
2. Can become slow for very large datasets.
3. The number of clusters K must be specified.
4. Results may depend on initial medoid selection.
5. Requires an appropriate distance or dissimilarity measure.

### 7.5 Difference Between K-Means and K-Medoids

| Feature | K-Means | K-Medoids |
|---|---|---|
| Cluster Centre | Centroid | Medoid |
| Centre Representation | Mean of data points | Actual data point |
| Outlier Sensitivity | More sensitive | Generally less sensitive |
| Distance | Commonly Euclidean | Supports different dissimilarities |
| Computational Cost | Usually lower | Usually higher |
| Data Type | Primarily numerical | Can support non-numerical data with suitable distances |
| Main Objective | Minimize squared distances | Minimize total dissimilarity |

---

## 8. Density-Based Clustering

### 8.1 Introduction to Density-Based Clustering

Density-Based Clustering identifies clusters based on the density of data points in a particular region.

A cluster is formed when many data points are located close to one another, creating a dense region.

Regions containing very few data points are considered low-density areas and may be treated as noise or outliers.

Unlike K-Means, density-based clustering does not require the number of clusters to be specified in advance.

The most commonly used density-based algorithm is DBSCAN.

### 8.2 DBSCAN Algorithm

DBSCAN stands for **Density-Based Spatial Clustering of Applications with Noise**.

It groups data points that are closely packed together and identifies isolated points as noise.

DBSCAN is particularly useful for discovering clusters with irregular or non-circular shapes.

### 8.3 Important Parameters of DBSCAN

DBSCAN uses two main parameters:

**1. Epsilon (eps)**

Epsilon defines the maximum distance between two points for them to be considered neighbours.

A larger epsilon creates larger neighbourhoods, while a smaller epsilon creates smaller neighbourhoods.

**2. Minimum Samples (min_samples)**

Defines the minimum number of data points required within the epsilon neighbourhood for a point to be considered a core point.

The point itself is included in this count in scikit-learn's DBSCAN implementation.

### 8.4 Types of Points in DBSCAN

**1. Core Point**

A core point has at least the minimum required number of points within its epsilon neighbourhood.

It belongs to a dense region and can help expand a cluster.

**2. Border Point**

A border point does not have enough neighbours to become a core point, but it lies within the neighbourhood of a core point.

It can belong to a cluster without expanding it.

**3. Noise Point**

A noise point is neither a core point nor a border point.

It does not belong to any identified cluster and is assigned the label -1 in scikit-learn.

### 8.5 Working of DBSCAN

**Step 1: Select Parameters**

Choose suitable values for epsilon and min_samples.

**Step 2: Select an Unvisited Point**

Choose a data point that has not yet been processed.

**Step 3: Find Neighbouring Points**

Calculate the epsilon neighbourhood of the selected point.

**Step 4: Check Density**

If the neighbourhood contains fewer than min_samples points, mark the point as noise temporarily.

Otherwise, identify it as a core point and create a new cluster.

**Step 5: Expand the Cluster**

Add neighbouring points to the cluster.

If a neighbouring point is also a core point, include its neighbours in the cluster expansion process.

**Step 6: Continue Processing**

Repeat the process for unvisited points.

**Step 7: Complete Clustering**

Stop when all points have been processed.

The final output contains clusters and possible noise points.

### 8.6 Advantages of DBSCAN

1. Does not require the number of clusters to be specified.
2. Can identify irregularly shaped clusters.
3. Detects noise and outliers.
4. Works well when clusters are separated by low-density regions.
5. Does not depend on centroid calculations.

### 8.7 Limitations of DBSCAN

1. Selecting suitable eps and min_samples values can be difficult.
2. Struggles when clusters have significantly different densities.
3. Distance calculations become less meaningful in very high-dimensional spaces.
4. Results are sensitive to feature scaling.
5. May perform poorly when clusters overlap heavily.

### 8.8 DBSCAN Implementation Using Python

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Generate sample dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create DBSCAN model
model = DBSCAN(
    eps=0.3,
    min_samples=5
)

# Apply clustering
labels = model.fit_predict(X_scaled)

# Display cluster labels
print("Cluster Labels:")
print(labels)

# Visualize clusters
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis"
)

plt.title("DBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()
```

**Note:** The label `-1` represents noise points. The values of `eps` and `min_samples` should be selected according to the dataset.

---

## 9. Distribution-Based Clustering

### 9.1 Introduction

Distribution-Based Clustering assumes that data points are generated from a combination of probability distributions.

Each cluster is represented by a probability distribution rather than only a geometric centre.

The algorithm estimates the parameters of these distributions and determines how likely each data point belongs to each cluster.

A commonly used distribution-based clustering algorithm is the Gaussian Mixture Model.

### 9.2 Gaussian Mixture Model (GMM)

A Gaussian Mixture Model is a probabilistic clustering technique that assumes the dataset is generated from a mixture of multiple Gaussian distributions.

Each Gaussian distribution represents one cluster.

Unlike K-Means, which assigns every data point to exactly one cluster, GMM calculates the probability that a data point belongs to each cluster.

This is called **Soft Clustering**.

### 9.3 Gaussian Distribution

A Gaussian distribution, also known as a Normal Distribution, is a continuous probability distribution characterized by:

1. Mean: Determines the centre of the distribution.
2. Variance: Measures the spread of the distribution.
3. Covariance: Describes relationships between features in multivariate data.

A Gaussian distribution generally has a bell-shaped curve.

### 9.4 Mathematical Representation of GMM

The probability density function of a Gaussian Mixture Model is:

\[
p(x)=\sum_{k=1}^{K}\pi_k
\mathcal{N}(x\mid\mu_k,\Sigma_k)
\]

Where:

- K = Number of Gaussian components.
- \(\pi_k\) = Mixing weight of component k.
- \(\mu_k\) = Mean vector of component k.
- \(\Sigma_k\) = Covariance matrix of component k.
- \(\mathcal{N}\) = Gaussian probability distribution.

The mixing weights satisfy:

\[
\sum_{k=1}^{K}\pi_k=1
\]

Each mixing weight represents the relative contribution of its Gaussian component.

### 9.5 Working of Gaussian Mixture Model

GMM commonly uses the Expectation-Maximization (EM) algorithm to estimate model parameters.

The EM algorithm works through two main steps:

**Step 1: Initialization**

Initialize the Gaussian components with initial means, covariance matrices and mixing weights.

**Step 2: Expectation Step (E-Step)**

Calculate the probability that each data point belongs to each Gaussian component.

These probabilities are called responsibilities.

A data point may have different membership probabilities for different clusters.

**Step 3: Maximization Step (M-Step)**

Update the parameters of each Gaussian component using the calculated responsibilities.

The algorithm updates:

- Mean values.
- Covariance matrices.
- Mixing weights.

**Step 4: Repeat**

Repeat the E-step and M-step until the model parameters or likelihood converge.

**Step 5: Final Clustering**

Assign each data point to the component with the highest membership probability when a hard cluster label is required.

### 9.6 Soft Clustering in GMM

In soft clustering, a data point can belong to multiple clusters with different probabilities.

**Example:**

Suppose a customer has the following membership probabilities:

| Cluster | Probability |
|---|---:|
| Cluster 1 | 0.70 |
| Cluster 2 | 0.20 |
| Cluster 3 | 0.10 |

The customer has the highest probability of belonging to Cluster 1, but the model retains information about the other possible memberships.

### 9.7 Advantages of GMM

1. Supports soft clustering.
2. Can represent elliptical clusters.
3. Provides probability-based membership.
4. More flexible than K-Means for clusters with different covariance structures.
5. Useful for overlapping clusters.

### 9.8 Limitations of GMM

1. The number of Gaussian components must be selected.
2. Assumes that data can be represented using Gaussian distributions.
3. Sensitive to initialization.
4. May converge to a local optimum.
5. Can be computationally expensive with many components and complex covariance matrices.
6. Performance may decrease when the actual data distribution is very different from the Gaussian mixture assumption.

### 9.9 Selecting the Number of Components

Two commonly used methods are:

**1. Akaike Information Criterion (AIC)**

AIC balances model fit with model complexity.

**2. Bayesian Information Criterion (BIC)**

BIC also evaluates model fit while penalizing unnecessary complexity.

Lower AIC or BIC values generally indicate a better balance between fit and complexity when comparing suitable candidate models on the same dataset.

### 9.10 GMM Implementation Using Python

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Generate dataset
X, y = make_blobs(
    n_samples=200,
    centers=3,
    random_state=42
)

# Scale the dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create GMM model
model = GaussianMixture(
    n_components=3,
    covariance_type="full",
    random_state=42
)

# Train the model
model.fit(X_scaled)

# Predict cluster labels
labels = model.predict(X_scaled)

# Calculate membership probabilities
probabilities = model.predict_proba(X_scaled)

print("Cluster Labels:")
print(labels)

print("Membership Probabilities:")
print(probabilities[:5])

print("AIC:", model.aic(X_scaled))
print("BIC:", model.bic(X_scaled))

# Visualize clusters
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis"
)

plt.title("Gaussian Mixture Model Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()
```

---

## 10. Comparison of Clustering Algorithms

| Feature | K-Means | Hierarchical | DBSCAN | GMM |
|---|---|---|---|---|
| Approach | Partitioning | Hierarchical | Density-Based | Distribution-Based |
| Number of Clusters | Required | Can be selected by cutting dendrogram | Not required | Number of components required |
| Cluster Centre | Centroid | Depends on linkage | No centroid | Gaussian mean |
| Cluster Shape | Best for compact, roughly spherical groups | Depends on linkage | Can find irregular shapes | Can represent elliptical groups |
| Outlier Handling | Sensitive | Sensitive | Identifies noise | Depends on distribution fit |
| Assignment | Hard | Hard | Hard | Probabilistic |
| Main Advantage | Simple and efficient | Shows cluster hierarchy | Detects noise | Supports soft clustering |

---

## 11. Applications of Clustering

Clustering is used in many real-world domains.

### 11.1 Customer Segmentation

Businesses group customers based on income, purchase frequency, spending patterns and preferences.

This helps companies create targeted marketing strategies.

### 11.2 Document Clustering

Documents, news articles and research papers are grouped according to their content and similarity.

### 11.3 Image Segmentation

Clustering groups pixels with similar colour or intensity values to divide images into meaningful regions.

### 11.4 Fraud and Anomaly Analysis

Clustering can help identify unusual transactions or observations that do not belong to common groups.

However, suspicious clusters or outliers require further investigation before being classified as fraud.

### 11.5 Healthcare Research

Researchers can group patient records according to patterns in available data to support exploratory analysis.

Such groupings are not automatically medical diagnoses.

### 11.6 Recommendation Systems

Users with similar interests or purchasing patterns can be grouped to support recommendation strategies.

### 11.7 Geographic Analysis

Clustering can group locations based on population, geographical coordinates or other regional characteristics.

### 11.8 Biological Data Analysis

Clustering can help identify groups of genes, proteins or biological samples with similar characteristics.

---

# 12. Introduction to Ensemble Learning

## 12.1 What is Ensemble Learning?

Ensemble Learning is a Machine Learning technique that combines the predictions of multiple individual models to produce a final prediction.

Instead of relying on only one model, ensemble learning uses several models and combines their outputs to improve prediction performance.

The individual models are called **Base Learners** or **Weak Learners**, depending on their role and performance.

The final prediction is generated by combining the predictions of these models through techniques such as voting, averaging, bagging, boosting or stacking.

**Example:**

Suppose three classification models predict whether an email is spam.

- Model 1 predicts: Spam.
- Model 2 predicts: Spam.
- Model 3 predicts: Not Spam.

Using majority voting, the final prediction becomes Spam.

This combination may produce a more reliable prediction than relying on one model alone.

## 12.2 Need for Ensemble Learning

A single Machine Learning model may suffer from:

1. High variance.
2. High bias.
3. Overfitting.
4. Unstable predictions.
5. Limited ability to capture complex patterns.

Ensemble learning combines multiple models to address some of these problems.

**Main objectives:**

- Improve prediction accuracy.
- Reduce model variance.
- Reduce certain forms of bias.
- Improve generalization.
- Increase prediction stability.
- Combine different learning capabilities.

## 12.3 Important Concepts in Ensemble Learning

**1. Base Learner**

An individual model used as part of an ensemble.

Examples include Decision Trees, Logistic Regression, KNN and Support Vector Machines.

**2. Weak Learner**

A model that performs only slightly better than random guessing for a particular learning problem.

**3. Strong Learner**

A model that achieves better predictive performance by combining multiple learning components.

**4. Model Diversity**

Diversity means that the individual models make different types of errors.

Combining diverse models can be more useful than combining several nearly identical models.

**5. Aggregation**

The process of combining the predictions of individual models into one final prediction.

---

## 13. Types of Ensemble Learning

Ensemble methods are mainly classified into two categories:

1. Homogeneous Ensemble Methods
2. Heterogeneous Ensemble Methods

### 13.1 Homogeneous Ensemble Methods

Homogeneous ensemble methods combine multiple models of the same algorithm type.

The models may differ in their training data, parameters or random initialization.

**Example:**

A Random Forest combines multiple Decision Trees to produce a final prediction.

Other examples include:

- Bagging with Decision Trees.
- Boosting with Decision Trees.
- Multiple Logistic Regression models combined using an aggregation method.

**Characteristics:**

1. Uses the same type of base learning algorithm.
2. Models may be trained on different subsets of data.
3. Predictions are combined through voting or averaging.
4. Can improve stability and predictive performance.

### 13.2 Heterogeneous Ensemble Methods

Heterogeneous ensemble methods combine different types of Machine Learning algorithms.

Each algorithm may learn different patterns from the same dataset.

**Example:**

An ensemble may combine:

- Logistic Regression.
- Decision Tree.
- K-Nearest Neighbors.
- Support Vector Machine.

Their predictions are combined to generate the final output.

**Characteristics:**

1. Uses different types of learning algorithms.
2. Can capture different patterns in data.
3. Encourages model diversity.
4. Requires careful model selection and combination.

### 13.3 Difference Between Homogeneous and Heterogeneous Ensemble

| Feature | Homogeneous Ensemble | Heterogeneous Ensemble |
|---|---|---|
| Base Models | Same algorithm type | Different algorithm types |
| Model Diversity | Through data, parameters or randomness | Through different algorithms and training |
| Complexity | Often simpler | Can be more complex |
| Example | Random Forest | Voting Classifier with different algorithms |
| Main Benefit | Reduces instability and variance | Combines different learning strengths |

---

## 14. Advantages and Limitations of Ensemble Learning

### 14.1 Advantages

1. **Improved Accuracy:** Combining multiple models can improve prediction performance.
2. **Reduced Variance:** Methods such as bagging can make predictions more stable.
3. **Better Generalization:** Properly designed ensembles can perform better on unseen data.
4. **Model Diversity:** Different models can capture different patterns.
5. **Flexibility:** Can be applied to classification and regression.
6. **Robust Predictions:** Combining predictions can reduce the effect of individual model errors.

### 14.2 Limitations

1. **Computational Cost:** Training and evaluating multiple models requires more resources.
2. **Complexity:** Ensembles are often more difficult to understand than individual models.
3. **Memory Requirements:** Multiple trained models may require additional storage.
4. **Longer Training Time:** Some ensemble methods train models sequentially.
5. **Interpretability:** Understanding the final decision may be difficult.
6. **Overfitting Risk:** Poorly configured ensembles can still overfit.
7. **Implementation Complexity:** Some methods require careful tuning and validation.

---

# 15. Basic Ensemble Techniques

Basic ensemble techniques combine predictions from multiple models using simple aggregation methods.

The major techniques include:

1. Max Voting.
2. Averaging.
3. Weighted Averaging.

## 15.1 Voting

Voting is an ensemble technique mainly used for classification problems.

It combines the predicted classes of multiple models and selects the final class based on their votes or predicted probabilities.

Voting is commonly divided into:

- Hard Voting (Max Voting).
- Soft Voting.

### 15.1.1 Max Voting (Hard Voting)

Max Voting is a classification technique in which each model predicts a class label.

The class receiving the highest number of votes becomes the final prediction.

**Example:**

Suppose three models classify an email:

| Model | Prediction |
|---|---|
| Model 1 | Spam |
| Model 2 | Spam |
| Model 3 | Not Spam |

Final Prediction = Spam

This is because Spam receives two votes while Not Spam receives one vote.

**Mathematical Representation:**

\[
\hat{y}=\operatorname{mode}
\{h_1(x),h_2(x),...,h_M(x)\}
\]

Where:

- \(\hat{y}\) = Final predicted class.
- \(h_i(x)\) = Prediction of model i.
- M = Number of models.
- Mode = Most frequently predicted class.

**Advantages:**

1. Simple to implement.
2. Easy to understand.
3. Combines predictions from multiple classifiers.
4. Does not require probability estimates.

**Limitations:**

1. Ignores confidence levels.
2. Treats every model equally unless weights are introduced.
3. May produce ties.
4. Performance depends on the quality and diversity of the models.

### 15.1.2 Soft Voting

Soft Voting combines the predicted class probabilities of multiple classification models.

Instead of counting only class labels, it calculates the average probability for each class and selects the class with the highest combined probability.

**Example:**

Suppose two models predict the probability of an email being spam.

| Model | Spam Probability | Not Spam Probability |
|---|---:|---:|
| Model 1 | 0.80 | 0.20 |
| Model 2 | 0.60 | 0.40 |
| Average | 0.70 | 0.30 |

The final prediction is Spam because it has the highest average probability.

**Formula:**

\[
P(c\mid x)=\frac{1}{M}
\sum_{i=1}^{M}P_i(c\mid x)
\]

Where:

- M = Number of models.
- \(P_i(c\mid x)\) = Probability predicted by model i for class c.

**Advantages:**

1. Uses confidence information.
2. Can provide better results than hard voting when probabilities are informative.
3. Combines predictions more flexibly.

**Limitations:**

1. Models must support probability prediction.
2. Poorly calibrated probabilities can affect the result.
3. Requires additional computation.

## 15.2 Averaging

Averaging is commonly used for regression problems.

Each model predicts a numerical value, and the final prediction is calculated by taking the average of all model outputs.

**Example:**

Suppose three models predict the price of a house:

- Model 1 = ₹40 lakh.
- Model 2 = ₹42 lakh.
- Model 3 = ₹44 lakh.

Final Prediction:

\[
\hat{y}=\frac{40+42+44}{3}
\]

\[
\hat{y}=42\text{ lakh}
\]

**General Formula:**

\[
\hat{y}=\frac{1}{M}\sum_{i=1}^{M}h_i(x)
\]

Where:

- M = Number of models.
- \(h_i(x)\) = Prediction of model i.

**Advantages:**

1. Simple and easy to implement.
2. Reduces the effect of individual prediction errors in suitable settings.
3. Useful for regression tasks.

**Limitations:**

1. Treats all models equally.
2. Poor predictions can affect the final average.
3. Does not automatically solve systematic bias.

## 15.3 Weighted Averaging

Weighted Averaging is an ensemble technique in which different models are assigned different importance weights.

Models with better expected performance can receive higher weights.

**Example:**

Suppose three models predict a house price:

| Model | Prediction | Weight |
|---|---:|---:|
| Model 1 | 40 lakh | 0.50 |
| Model 2 | 42 lakh | 0.30 |
| Model 3 | 44 lakh | 0.20 |

Final Prediction:

\[
\hat{y}=\sum_{i=1}^{M}w_i h_i(x)
\]

\[
\hat{y}=0.5(40)+0.3(42)+0.2(44)
\]

\[
\hat{y}=41.4\text{ lakh}
\]

Where:

- \(w_i\) = Weight assigned to model i.
- \(h_i(x)\) = Prediction of model i.

For a conventional weighted average, the weights are non-negative and sum to one.

\[
\sum_{i=1}^{M}w_i=1
\]

**Advantages:**

1. Gives more importance to stronger models.
2. Allows flexible model combination.
3. Can improve prediction performance when weights are selected appropriately.

**Limitations:**

1. Selecting suitable weights can be difficult.
2. Incorrect weights may reduce accuracy.
3. Requires model evaluation and validation.

### 15.4 Difference Between Max Voting, Averaging and Weighted Averaging

| Feature | Max Voting | Averaging | Weighted Averaging |
|---|---|---|---|
| Main Use | Classification | Regression or probabilities | Regression or probabilities |
| Method | Majority class | Equal average | Weighted average |
| Model Importance | Usually equal | Equal | Different weights |
| Input | Class labels | Numerical predictions | Numerical predictions |
| Output | Most voted class | Average value | Weighted value |

---

## 16. Advanced Ensemble Techniques

Advanced ensemble methods use more structured approaches to train and combine multiple models.

The major techniques are:

1. Bagging.
2. Random Forest.
3. Boosting.
4. Stacking.

---

# 17. Bagging

## 17.1 What is Bagging?

Bagging stands for **Bootstrap Aggregating**.

It is an ensemble learning technique that trains multiple models independently on different bootstrap samples of the original training dataset.

The predictions of these models are then combined using voting or averaging.

Bagging is mainly used to reduce variance and improve model stability.

### 17.2 Bootstrap Sampling

Bootstrap sampling is a statistical technique in which random samples are created from the original dataset with replacement.

Sampling with replacement means the same observation can appear more than once in a bootstrap sample, while some observations may not appear at all.

**Example:**

Original Dataset:

A, B, C, D, E

Possible Bootstrap Samples:

- Sample 1: A, B, B, D, E
- Sample 2: A, C, C, D, D
- Sample 3: B, B, C, E, E

Each sample is used to train a separate model.

### 17.3 Working of Bagging

**Step 1: Prepare Training Data**

Start with the original training dataset.

**Step 2: Generate Bootstrap Samples**

Create multiple random samples with replacement.

**Step 3: Train Base Models**

Train an individual model on each bootstrap sample.

The models are generally trained independently and can be trained in parallel.

**Step 4: Generate Predictions**

Each trained model predicts the output for new data.

**Step 5: Aggregate Predictions**

For classification, use majority voting.

For regression, calculate the average prediction.

**Step 6: Produce Final Output**

Return the combined prediction.

### 17.4 Advantages of Bagging

1. Reduces variance.
2. Improves prediction stability.
3. Helps reduce overfitting for high-variance models.
4. Base models can be trained independently.
5. Supports parallel processing.
6. Useful for classification and regression.

### 17.5 Limitations of Bagging

1. Requires more memory and computational resources.
2. Less effective for models with very high bias.
3. Final models are harder to interpret.
4. Training multiple models increases storage requirements.
5. Does not guarantee improved accuracy for every dataset.

### 17.6 Bagging Implementation Using Python

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

# Generate dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Bagging model
model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=100,
    max_samples=1.0,
    bootstrap=True,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict output
y_pred = model.predict(X_test)

# Evaluate accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))
```

---

# 18. Random Forest

## 18.1 What is Random Forest?

Random Forest is an ensemble learning algorithm that combines multiple Decision Trees to generate a final prediction.

It is an extension of the bagging technique.

Each Decision Tree is trained using a bootstrap sample of the training dataset.

Additionally, Random Forest considers a random subset of features when searching for the best split at each node.

This feature randomness helps reduce similarity between trees and improves the diversity of the ensemble.

### 18.2 Working of Random Forest

**Step 1: Bootstrap Sampling**

Create multiple random training datasets from the original dataset using sampling with replacement.

**Step 2: Build Decision Trees**

Train one Decision Tree on each bootstrap sample.

**Step 3: Random Feature Selection**

At each split, consider only a randomly selected subset of available features.

**Step 4: Grow Multiple Trees**

Repeat the process to construct many Decision Trees.

**Step 5: Generate Predictions**

Each tree predicts the output for a new observation.

**Step 6: Combine Predictions**

For classification, the most frequently predicted class is selected.

For regression, the average of tree predictions is calculated.

### 18.3 Example of Random Forest

Suppose five Decision Trees classify whether a customer will purchase a product.

| Decision Tree | Prediction |
|---|---|
| Tree 1 | Yes |
| Tree 2 | Yes |
| Tree 3 | No |
| Tree 4 | Yes |
| Tree 5 | No |

Final Prediction = Yes

Yes receives three votes out of five.

### 18.4 Important Random Forest Parameters

| Parameter | Description |
|---|---|
| n_estimators | Number of Decision Trees |
| max_depth | Maximum depth of each tree |
| max_features | Number or proportion of features considered at each split |
| min_samples_split | Minimum samples required to split a node |
| min_samples_leaf | Minimum samples required in a leaf node |
| bootstrap | Whether bootstrap samples are used |
| random_state | Controls randomness for reproducibility |
| oob_score | Whether out-of-bag evaluation is calculated |

### 18.5 Out-of-Bag (OOB) Evaluation

During bootstrap sampling, some training observations are not selected for a particular tree.

These observations are called Out-of-Bag samples for that tree.

They can be used to estimate model performance without requiring a separate validation dataset for that estimate.

OOB evaluation is available when bootstrap sampling is enabled.

### 18.6 Advantages of Random Forest

1. Usually provides strong performance on many tabular datasets.
2. Reduces variance compared with an individual Decision Tree.
3. Handles complex relationships.
4. Can be used for classification and regression.
5. Supports feature importance analysis.
6. Requires relatively little feature scaling.
7. Can estimate OOB performance.

### 18.7 Limitations of Random Forest

1. Requires more computational resources than a single Decision Tree.
2. Can require significant memory.
3. Less interpretable than an individual tree.
4. Prediction can be slower when many trees are used.
5. Feature importance measures may be misleading in some situations, especially when features have different characteristics or are strongly correlated.

### 18.8 Random Forest Implementation Using Python

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Generate dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))
```

---

# 19. Boosting

## 19.1 What is Boosting?

Boosting is an ensemble learning technique that combines multiple weak learners to create a strong predictive model.

Unlike bagging, where models are trained independently, boosting generally trains models sequentially.

Each new model attempts to improve the performance of the existing ensemble by focusing on errors or patterns that previous models have not learned well.

The final prediction is generated by combining the contributions of all trained learners.

### 19.2 Working of Boosting

**Step 1: Initialize the Model**

Start with an initial prediction or a simple weak learner.

**Step 2: Train the First Learner**

Train the first model using the training dataset.

**Step 3: Identify Errors**

Evaluate the predictions and identify incorrectly predicted observations or remaining errors.

**Step 4: Train the Next Learner**

Train another model that focuses on the errors or residual patterns of the current ensemble.

**Step 5: Combine Predictions**

Add the contribution of the new learner to the existing ensemble.

**Step 6: Repeat**

Continue training additional learners until the stopping condition is reached.

**Step 7: Final Prediction**

Combine all learner contributions to produce the final output.

### 19.3 Types of Boosting

Important boosting algorithms include:

1. AdaBoost.
2. Gradient Boosting.

---

## 20. AdaBoost

### 20.1 What is AdaBoost?

AdaBoost stands for **Adaptive Boosting**.

It is an ensemble learning algorithm that combines multiple weak learners to create a strong classifier.

AdaBoost gives different weights to training observations.

Initially, all training observations receive equal weights. After each learner is trained, incorrectly classified observations receive higher importance so that the next learner focuses more on them.

### 20.2 Working of AdaBoost

**Step 1: Initialize Sample Weights**

Assign equal weights to all training observations.

If the dataset contains N observations:

\[
w_i=\frac{1}{N}
\]

**Step 2: Train a Weak Learner**

Train a weak learner using the weighted training data.

A Decision Stump, which is a Decision Tree with one split, is commonly used.

**Step 3: Calculate Weighted Error**

Calculate the total weight of incorrectly classified observations.

\[
\epsilon_t=\sum_{i=1}^{N}
w_i I(y_i\neq h_t(x_i))
\]

Where:

- \(\epsilon_t\) = Weighted classification error.
- \(w_i\) = Weight of observation i.
- \(h_t(x_i)\) = Prediction of learner t.
- \(I\) = Indicator function.

**Step 4: Calculate Learner Weight**

Calculate the importance of the weak learner.

For the standard binary AdaBoost formulation:

\[
\alpha_t=\frac{1}{2}
\ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right)
\]

A learner with lower weighted error receives a higher contribution.

**Step 5: Update Sample Weights**

Increase the importance of incorrectly classified observations and decrease the relative importance of correctly classified observations.

**Step 6: Train Additional Learners**

Repeat the process for the required number of weak learners.

**Step 7: Combine Predictions**

Combine the predictions using weighted voting.

### 20.3 Advantages of AdaBoost

1. Combines multiple weak learners.
2. Can improve classification performance.
3. Focuses on incorrectly classified observations.
4. Relatively simple to understand.
5. Can work well with simple base estimators.

### 20.4 Limitations of AdaBoost

1. Sensitive to noisy data.
2. Outliers can receive excessive importance.
3. Performance depends on the selected weak learner.
4. Requires careful tuning.
5. Sequential training limits parallelization across boosting rounds.

### 20.5 AdaBoost Implementation Using Python

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Generate dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create AdaBoost model
model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict output
y_pred = model.predict(X_test)

# Evaluate performance
print("Accuracy:", accuracy_score(y_test, y_pred))
```

---

## 21. Gradient Boosting

### 21.1 What is Gradient Boosting?

Gradient Boosting is an ensemble learning technique that builds a strong model by combining multiple weak learners sequentially.

Each new learner is trained to correct the remaining errors of the current ensemble.

Unlike AdaBoost, which updates observation weights based on classification errors, Gradient Boosting uses the gradient of a selected loss function to determine the direction of improvement.

Decision Trees are commonly used as base learners.

### 21.2 Important Concepts

**1. Loss Function**

A loss function measures the difference between actual values and predicted values.

Examples include:

- Mean Squared Error for regression.
- Log Loss for classification.

**2. Residuals**

Residuals represent the difference between actual and predicted values.

For regression:

\[
r_i=y_i-\hat{y}_i
\]

Where:

- \(y_i\) = Actual value.
- \(\hat{y}_i\) = Predicted value.
- \(r_i\) = Residual.

**3. Learning Rate**

Learning rate controls how much each new learner contributes to the existing ensemble.

A smaller learning rate generally requires more boosting iterations.

### 21.3 Working of Gradient Boosting

**Step 1: Initialize the Model**

Start with an initial prediction that minimizes the selected loss function.

**Step 2: Calculate Residuals or Pseudo-Residuals**

Calculate the negative gradient of the loss function with respect to the current predictions.

For squared-error regression, these values correspond to the ordinary residuals.

**Step 3: Train a Weak Learner**

Train a Decision Tree to predict the residual or negative gradient values.

**Step 4: Update the Model**

Add the new learner's contribution to the existing model.

\[
F_m(x)=F_{m-1}(x)+\eta h_m(x)
\]

Where:

- \(F_m(x)\) = Updated model.
- \(F_{m-1}(x)\) = Previous model.
- \(\eta\) = Learning rate.
- \(h_m(x)\) = New learner.

**Step 5: Repeat**

Calculate updated residuals and train another learner.

**Step 6: Final Prediction**

Combine all learners to generate the final prediction.

### 21.4 Advantages of Gradient Boosting

1. Provides strong predictive performance on many structured datasets.
2. Supports classification and regression.
3. Can model complex non-linear relationships.
4. Uses a loss-function-based optimization approach.
5. Allows control over model complexity.

### 21.5 Limitations of Gradient Boosting

1. Sequential training can be time-consuming.
2. Sensitive to hyperparameter selection.
3. Can overfit when too many complex trees are trained.
4. Requires careful tuning of learning rate and tree depth.
5. Less interpretable than a simple model.

### 21.6 Important Gradient Boosting Parameters

| Parameter | Description |
|---|---|
| n_estimators | Number of boosting stages |
| learning_rate | Contribution of each new learner |
| max_depth | Maximum depth of individual trees |
| subsample | Fraction of training samples used for each stage |
| min_samples_split | Minimum samples required to split a node |
| min_samples_leaf | Minimum samples required in a leaf |

### 21.7 Gradient Boosting Implementation Using Python

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report

# Generate dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Gradient Boosting model
model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict output
y_pred = model.predict(X_test)

# Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))
```

---

## 22. Stacking

### 22.1 What is Stacking?

Stacking, also known as Stacked Generalization, is an ensemble learning technique that combines multiple different Machine Learning models using another model called a Meta-Learner.

The base models first generate predictions. These predictions are then used as input features for the meta-learner.

The meta-learner learns how to combine the outputs of the base models to produce the final prediction.

### 22.2 Components of Stacking

**1. Base Learners**

These are the individual models that make initial predictions.

Examples:

- Logistic Regression.
- Decision Tree.
- K-Nearest Neighbors.
- Support Vector Machine.

**2. Meta-Learner**

The model that receives predictions from the base learners and learns how to combine them.

Common choices include Logistic Regression and other suitable classification or regression models.

### 22.3 Working of Stacking

**Step 1: Select Base Models**

Choose multiple Machine Learning algorithms with different learning characteristics.

**Step 2: Divide Training Data into Folds**

Use cross-validation to divide the training dataset into multiple folds.

**Step 3: Generate Out-of-Fold Predictions**

Train each base model on some folds and predict the fold that was left out.

Repeat this process until every training observation has an out-of-fold prediction.

**Step 4: Create a New Dataset**

Use the out-of-fold predictions from the base models as input features for the meta-learner.

**Step 5: Train the Meta-Learner**

Train the meta-model using these predictions and the original target values.

**Step 6: Refit Base Models**

Train the base models using the complete training dataset.

**Step 7: Final Prediction**

For new data, obtain predictions from the trained base models and pass those predictions to the meta-learner.

The meta-learner generates the final output.

### 22.4 Importance of Out-of-Fold Predictions

The meta-learner must be trained using predictions made on observations that were not used to train the corresponding base model.

Using in-sample predictions can cause data leakage and overfitting.

Cross-validation helps generate suitable out-of-fold predictions.

### 22.5 Advantages of Stacking

1. Combines different types of Machine Learning models.
2. Learns how to combine individual predictions.
3. Can improve prediction performance.
4. Supports classification and regression.
5. Uses model diversity effectively.

### 22.6 Limitations of Stacking

1. More complex than basic voting.
2. Requires careful cross-validation.
3. Training multiple models increases computational cost.
4. Can overfit if data leakage occurs.
5. More difficult to interpret and maintain.

### 22.7 Stacking Implementation Using Python

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Generate dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Define base models
base_models = [
    ("decision_tree", DecisionTreeClassifier(max_depth=5)),
    ("knn", KNeighborsClassifier(n_neighbors=5))
]

# Create Stacking Classifier
model = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(),
    cv=5
)

# Train model
model.fit(X_train, y_train)

# Predict output
y_pred = model.predict(X_test)

# Evaluate performance
print("Accuracy:", accuracy_score(y_test, y_pred))
```

---

## 23. Comparison of Bagging, Random Forest, Boosting and Stacking

| Feature | Bagging | Random Forest | Boosting | Stacking |
|---|---|---|---|---|
| Training | Parallel or independent | Parallel or independent | Sequential | Base models followed by meta-model |
| Base Models | Usually same type | Decision Trees | Usually weak learners | Can be different models |
| Main Technique | Bootstrap sampling | Bagging and random feature selection | Sequential error correction | Meta-learning |
| Main Objective | Reduce variance | Reduce variance and tree correlation | Improve predictive performance | Learn the best combination |
| Prediction Combination | Voting or averaging | Voting or averaging | Weighted or additive combination | Meta-learner |
| Example | Bagging Classifier | Random Forest | AdaBoost, Gradient Boosting | Stacking Classifier |

---

## 24. Applications of Ensemble Learning

### 24.1 Fraud Detection

Ensemble models can combine different classifiers to identify unusual financial transactions and suspicious activity.

### 24.2 Email Spam Detection

Multiple classification models can work together to identify spam and legitimate emails.

### 24.3 Medical Data Analysis

Ensemble methods can combine predictions from different models to support analysis of medical datasets. Their outputs require appropriate clinical validation before being used in medical decisions.

### 24.4 Financial Prediction

Ensemble learning can be used for credit-risk modelling, default prediction and financial forecasting.

### 24.5 Customer Behaviour Prediction

Businesses can combine multiple models to predict purchasing behaviour, customer retention and customer response.

### 24.6 Image Classification

Ensemble methods can combine predictions from different image classification models to improve recognition performance.

### 24.7 Natural Language Processing

Ensemble learning can combine text classification models for sentiment analysis, spam detection and document categorization.

### 24.8 Weather and Demand Forecasting

Multiple predictive models can be combined to improve forecasting of weather conditions, energy demand and product requirements.

---

## 25. Choosing the Appropriate Clustering or Ensemble Technique

Different algorithms are suitable for different types of problems.

| Requirement | Suitable Technique |
|---|---|
| Divide data into a fixed number of groups | K-Means |
| Use actual data points as cluster centres | K-Medoids |
| Understand hierarchical relationships | Hierarchical Clustering |
| Detect irregularly shaped dense groups | DBSCAN |
| Identify probability-based cluster membership | Gaussian Mixture Model |
| Reduce variance using multiple independent models | Bagging |
| Combine multiple Decision Trees | Random Forest |
| Improve predictions sequentially | Boosting |
| Combine different models using a learned strategy | Stacking |
| Combine class predictions using votes | Voting |
| Combine numerical predictions | Averaging |

### Practical Considerations

Before selecting an algorithm, consider:

1. Dataset size.
2. Number of features.
3. Presence of noise and outliers.
4. Feature types and scaling requirements.
5. Expected cluster shapes.
6. Computational resources.
7. Model interpretability.
8. Evaluation requirements.

---

## 26. Evaluation of Clustering and Ensemble Models

### 26.1 Clustering Evaluation

Clustering does not normally have predefined labels. Therefore, evaluation often uses internal clustering metrics.

**1. Silhouette Score**

Measures how well data points fit within their assigned clusters compared with other clusters.

Higher values generally indicate better-separated and more compact clusters.

**2. Davies-Bouldin Index**

Measures the average similarity between each cluster and its most similar cluster.

Lower values generally indicate better clustering.

**3. Calinski-Harabasz Index**

Compares between-cluster dispersion with within-cluster dispersion.

Higher values generally indicate better-separated clusters.

When actual labels are available for evaluation, external metrics such as Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI) can also be used.

### 26.2 Ensemble Model Evaluation

For classification tasks, common evaluation metrics include:

- Accuracy.
- Precision.
- Recall.
- F1-Score.
- Confusion Matrix.
- ROC-AUC.

For regression tasks, common evaluation metrics include:

- Mean Absolute Error (MAE).
- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- R-Squared Score.

The selected evaluation metric should match the problem and the consequences of different prediction errors.

---

## 27. Important Differences: Clustering and Classification

| Feature | Clustering | Classification |
|---|---|---|
| Learning Type | Unsupervised | Supervised |
| Training Data | Unlabelled | Labelled |
| Objective | Discover groups | Predict predefined classes |
| Output | Cluster assignments | Class labels |
| Example | Customer segmentation | Spam detection |
| Algorithms | K-Means, DBSCAN, GMM | KNN, SVM, Decision Tree |

---

## 28. Summary

Unsupervised Learning discovers hidden patterns and structures in unlabelled datasets. Clustering is one of its most important techniques and groups similar data points together.

The major clustering approaches include:

- **Hierarchical Clustering:** Creates a hierarchy of clusters using agglomerative or divisive methods.
- **K-Means:** Divides data into a predefined number of clusters using centroids.
- **K-Medoids:** Uses actual data points as representative cluster centres.
- **DBSCAN:** Identifies dense regions and detects noise points.
- **Gaussian Mixture Model:** Uses probability distributions to perform soft clustering.

Ensemble Learning combines multiple Machine Learning models to improve prediction performance and stability.

Its important techniques include:

- **Voting:** Combines classification predictions through majority voting or probability aggregation.
- **Averaging:** Combines numerical predictions.
- **Bagging:** Trains models independently on bootstrap samples.
- **Random Forest:** Combines multiple Decision Trees using bootstrap sampling and random feature selection.
- **AdaBoost:** Focuses on incorrectly classified observations by updating sample weights.
- **Gradient Boosting:** Builds models sequentially using gradients of a loss function.
- **Stacking:** Uses a meta-learner to combine predictions from multiple base models.

Both unsupervised learning and ensemble learning are important areas of Machine Learning. Unsupervised learning helps discover meaningful patterns in data, while ensemble learning combines multiple predictive models to produce more reliable results.

---

## 29. Quick Revision Table

| Concept | Key Point |
|---|---|
| Unsupervised Learning | Learns from unlabelled data |
| Clustering | Groups similar data points |
| Hierarchical Clustering | Creates a tree-like cluster structure |
| Agglomerative | Bottom-up approach |
| Divisive | Top-down approach |
| Dendrogram | Visual representation of hierarchical clusters |
| K-Means | Uses centroids |
| WCSS | Measures within-cluster squared distances |
| Elbow Method | Helps estimate K using WCSS |
| Silhouette Method | Evaluates cluster cohesion and separation |
| K-Medoids | Uses actual data points as centres |
| DBSCAN | Uses density to identify clusters |
| Core Point | Has sufficient neighbours |
| Border Point | Lies within the neighbourhood of a core point |
| Noise Point | Does not belong to an identified cluster |
| GMM | Uses Gaussian probability distributions |
| EM Algorithm | Alternates between E-step and M-step |
| Ensemble Learning | Combines multiple models |
| Homogeneous Ensemble | Uses the same model type |
| Heterogeneous Ensemble | Uses different model types |
| Max Voting | Selects the majority-predicted class |
| Averaging | Calculates the mean of predictions |
| Weighted Averaging | Assigns different weights to predictions |
| Bagging | Uses bootstrap samples |
| Random Forest | Combines multiple randomized Decision Trees |
| Boosting | Trains models sequentially |
| AdaBoost | Increases importance of misclassified samples |
| Gradient Boosting | Uses loss-function gradients |
| Stacking | Uses a meta-learner to combine model predictions |

---

## 30. Important Formulas

**1. Euclidean Distance**

\[
d(A,B)=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

**2. K-Means WCSS**

\[
WCSS=\sum_{j=1}^{K}\sum_{x_i\in C_j}
\|x_i-\mu_j\|^2
\]

**3. K-Means Centroid**

\[
\mu_j=\frac{1}{|C_j|}
\sum_{x_i\in C_j}x_i
\]

**4. Silhouette Coefficient**

\[
s=\frac{b-a}{\max(a,b)}
\]

**5. Gaussian Mixture Model**

\[
p(x)=\sum_{k=1}^{K}\pi_k
\mathcal{N}(x\mid\mu_k,\Sigma_k)
\]

**6. Average Prediction**

\[
\hat{y}=\frac{1}{M}\sum_{i=1}^{M}h_i(x)
\]

**7. Weighted Average**

\[
\hat{y}=\sum_{i=1}^{M}w_i h_i(x)
\]

**8. AdaBoost Learner Weight**

\[
\alpha_t=\frac{1}{2}
\ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right)
\]

**9. Gradient Boosting Update**

\[
F_m(x)=F_{m-1}(x)+\eta h_m(x)
\]

**10. Regression Residual**

\[
r_i=y_i-\hat{y}_i
\]
