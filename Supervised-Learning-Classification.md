# Supervised Learning – Classification

# 1. Introduction to Classification

## 1.1 What is Classification?

Classification is a **Supervised Machine Learning technique** used to predict the category or class label of an observation based on patterns learned from labelled training data.

In classification, the model learns the relationship between input features and their corresponding class labels. After training, it uses this learned relationship to assign a class to new, unseen observations.

The output of classification is categorical, meaning it represents a class or category rather than a continuous numerical value.

### Example: Email Classification

Suppose an email service wants to automatically identify spam emails.

It uses previously labelled emails to learn patterns such as suspicious words, sender information and email structure.

| Email Content | Actual Class |
|---|---|
| Congratulations! You won a free prize. | Spam |
| Your examination timetable is available. | Not Spam |
| Claim your reward immediately. | Spam |
| Your meeting is scheduled for tomorrow. | Not Spam |

After learning from these examples, the model can classify new emails as Spam or Not Spam.

## 1.2 How Classification Works

Classification follows a sequence of steps:

1. **Data Collection:** Collect relevant observations, such as emails, transactions or images.
2. **Data Labelling:** Assign the correct class label to each training observation.
3. **Data Preprocessing:** Handle missing values, remove duplicates and prepare features.
4. **Feature Extraction:** Identify useful characteristics that help distinguish classes.
5. **Model Selection:** Select a suitable classification algorithm, such as KNN or SVM.
6. **Model Training:** Train the model using labelled training data.
7. **Model Evaluation:** Compare predictions with actual labels using evaluation metrics.
8. **Prediction:** Use the trained model to classify new observations.

**Classification Workflow:**

`Labelled Dataset → Preprocessing → Feature Extraction → Model Training → Trained Classifier → New Data → Predicted Class`

## 1.3 Important Terminologies

| Term | Meaning | Example |
|---|---|---|
| Observation | A single record in a dataset. | One email |
| Feature | An input variable used for prediction. | Email length |
| Label | The correct output associated with an observation. | Spam |
| Class | One possible output category. | Spam / Not Spam |
| Classifier | A trained model that predicts class labels. | Spam detection model |
| Training Data | Labelled data used to train the model. | Previously classified emails |
| Testing Data | Unseen data used to evaluate the model. | New emails with known labels |
| Prediction | The class assigned by the model. | Spam |
| Decision Boundary | A boundary that separates predicted classes. | A line separating two classes |

## 1.4 Mathematical Representation

A classification model learns a mapping between input features and class labels.

\[
f:X\rightarrow Y
\]

Where:

- X = Input feature space.
- Y = Set of possible class labels.
- f = Classification function.

For example:

\[
X=(Age,Income,TransactionAmount)
\]

\[
Y=\{Fraud,Legitimate\}
\]

The model uses the input features to predict whether a transaction is fraudulent or legitimate.

## 1.5 Classification vs Regression

| Classification | Regression |
|---|---|
| Predicts categorical outputs. | Predicts continuous numerical values. |
| Output represents a class or category. | Output represents a numerical quantity. |
| Example: Spam or Not Spam. | Example: House price prediction. |
| Uses classification algorithms. | Uses regression algorithms. |
| Evaluated using Accuracy, Precision, Recall and F1-Score. | Evaluated using MAE, MSE, RMSE and R². |
| Example algorithms: KNN Classifier, SVM Classifier. | Example algorithms: Linear Regression, Decision Tree Regressor. |

---

# 2. Need for Classification

Classification is required when a system needs to automatically identify, recognise or assign observations to predefined categories.

It helps organisations analyse large amounts of data and make decisions without manually examining every observation.

## 2.1 Importance of Classification

1. **Automated Categorisation:** Automatically assigns data to predefined categories.
2. **Decision-Making:** Supports decisions using patterns learned from historical data.
3. **Pattern Recognition:** Identifies similarities and differences between classes.
4. **Fraud Detection:** Identifies potentially fraudulent financial transactions.
5. **Medical Diagnosis Support:** Helps classify medical observations into possible disease categories.
6. **Email Filtering:** Separates spam emails from legitimate emails.
7. **Image Recognition:** Identifies objects, animals and other image categories.
8. **Cybersecurity:** Classifies network traffic or files as malicious or benign.
9. **Customer Analysis:** Classifies customers according to behaviour and purchasing patterns.

## 2.2 Real-World Applications

| Field | Application | Classification Output |
|---|---|---|
| Banking | Fraud Detection | Fraud / Legitimate |
| Healthcare | Disease Classification | Disease / No Disease |
| Education | Student Result Prediction | Pass / Fail |
| Cybersecurity | Malware Detection | Malicious / Benign |
| Email Systems | Spam Filtering | Spam / Not Spam |
| Computer Vision | Object Recognition | Car / Bike / Bus |
| Social Media | Sentiment Analysis | Positive / Negative / Neutral |
| Manufacturing | Quality Inspection | Defective / Non-Defective |
| Agriculture | Plant Disease Identification | Healthy / Diseased |
| Finance | Loan Risk Classification | Low / Medium / High Risk |

## 2.3 Advantages of Classification

- Reduces manual classification work.
- Can process large datasets.
- Identifies complex patterns in data.
- Supports automated decision-making.
- Can be applied to different industries.
- Can improve as more representative labelled data becomes available.

## 2.4 Limitations of Classification

- Requires labelled data for supervised training.
- Poor-quality training data can reduce prediction performance.
- Imbalanced datasets can cause majority-class bias.
- Complex models may require significant computational resources.
- Predictions may be affected by changes in real-world data.

---

# 3. Types of Classification

Classification problems are commonly divided into two main types based on the number of output classes:

1. Binary Classification.
2. Multiclass Classification.

## 3.1 Binary Classification

**Definition:** Binary Classification is a supervised learning problem in which a model predicts exactly one of two possible classes.

The output is generally represented using two labels, such as 0 and 1.

- Class 0: Negative class.
- Class 1: Positive class.

### Examples

- Spam / Not Spam.
- Fraud / Not Fraud.
- Pass / Fail.
- Disease / No Disease.
- Defective / Non-Defective.

### Example Dataset

| Transaction ID | Amount | Actual Class |
|---|---:|---|
| 101 | ₹500 | Legitimate (0) |
| 102 | ₹50,000 | Fraud (1) |
| 103 | ₹1,200 | Legitimate (0) |
| 104 | ₹75,000 | Fraud (1) |

The model learns from these labelled transactions and predicts the class of new transactions.

### Characteristics

1. Contains exactly two possible classes.
2. Uses a binary output label.
3. Can use algorithms such as Logistic Regression, KNN and SVM.
4. Often uses a probability threshold to convert a score into a class.
5. Performance is commonly evaluated using a 2 × 2 confusion matrix.

## 3.2 Multiclass Classification

**Definition:** Multiclass Classification is a supervised learning problem in which a model predicts one class from three or more mutually exclusive classes.

Each observation is assigned to one of the available classes.

### Examples

- Animal classification: Cat, Dog or Bird.
- Flower classification: Setosa, Versicolor or Virginica.
- News classification: Sports, Politics, Business or Technology.
- Grade prediction: A, B, C or D.

### Example Dataset

| Image ID | Actual Category |
|---|---|
| 1 | Cat |
| 2 | Dog |
| 3 | Bird |
| 4 | Cat |
| 5 | Dog |

The model learns to distinguish between all available categories.

### Characteristics

1. Contains three or more classes.
2. Each observation belongs to one class in standard multiclass classification.
3. May require multiclass strategies such as OvO or OvA.
4. Uses a C × C confusion matrix for C classes.
5. Requires class-wise or averaged evaluation metrics.

## 3.3 Important Difference: Multiclass vs Multilabel Classification

These terms are not the same.

| Multiclass Classification | Multilabel Classification |
|---|---|
| Each observation belongs to one class. | One observation can belong to multiple classes. |
| Classes are mutually exclusive. | Classes are not necessarily mutually exclusive. |
| Example: An image is Cat, Dog or Bird. | Example: An image contains a Dog and a Person. |
| Usually predicts one final category. | Predicts multiple labels for one observation. |

---

# 4. Binary vs Multiclass Classification

| Comparison | Binary Classification | Multiclass Classification |
|---|---|---|
| Definition | Predicts one of two classes. | Predicts one of three or more classes. |
| Number of Classes | Exactly 2 | 3 or more |
| Output | Two possible labels. | Multiple possible labels. |
| Complexity | Generally simpler. | May require more complex class separation. |
| Decision Boundaries | Separates two classes. | Separates multiple classes. |
| Evaluation | 2 × 2 confusion matrix. | C × C confusion matrix. |
| Algorithms | Binary KNN, Binary SVM. | Multiclass KNN, OvO SVM, OvA SVM. |
| Example | Spam / Not Spam | Cat / Dog / Bird |
| Applications | Fraud detection, disease screening. | Image recognition, document classification. |

**Important:** Multiclass classification normally assigns one class to each observation. If multiple labels can be assigned to the same observation, it is a multilabel problem.

---

# 5. Balanced and Imbalanced Classification Problems

## 5.1 Balanced Classification

**Definition:** A Balanced Classification Problem occurs when the number of observations in each class is approximately equal.

In a balanced dataset, no class significantly dominates the training data.

### Example

A dataset contains 1,000 observations.

| Class | Number of Records | Percentage |
|---|---:|---:|
| Class 0 | 500 | 50% |
| Class 1 | 500 | 50% |
| Total | 1,000 | 100% |

Both classes have equal representation.

### Characteristics

1. Each class has approximately equal representation.
2. The model receives sufficient examples from each class.
3. Class imbalance is less likely to dominate model training.
4. Accuracy can be useful when considered with other evaluation metrics.
5. Class-specific performance should still be checked.

## 5.2 Imbalanced Classification

**Definition:** An Imbalanced Classification Problem occurs when one class has significantly more observations than another class.

The class containing more observations is called the **majority class**, while the class containing fewer observations is called the **minority class**.

### Example

A fraud detection dataset contains 1,000 transactions.

| Class | Number of Records | Percentage |
|---|---:|---:|
| Legitimate | 950 | 95% |
| Fraudulent | 50 | 5% |
| Total | 1,000 | 100% |

The dataset is imbalanced because legitimate transactions greatly outnumber fraudulent transactions.

### Characteristics

1. One class dominates the dataset.
2. The model may learn to favour the majority class.
3. Minority-class predictions may be poor.
4. Accuracy may provide a misleading performance estimate.
5. Special handling techniques may be required.

## 5.3 Why is Class Imbalance a Problem?

Consider the fraud detection dataset:

- Legitimate transactions = 950.
- Fraudulent transactions = 50.

Suppose a model predicts every transaction as legitimate.

It correctly predicts all 950 legitimate transactions but fails to detect all 50 fraudulent transactions.

### Accuracy Calculation

\[
Accuracy=\frac{Correct\ Predictions}{Total\ Predictions}
\]

\[
Accuracy=\frac{950}{1000}=0.95
\]

\[
Accuracy=95\%
\]

The model appears to have 95% accuracy, but it has completely failed at fraud detection.

### What Does This Tell Us?

Accuracy alone does not indicate whether a model performs well on every class.

For imbalanced datasets, we should also examine:

- Precision.
- Recall.
- F1-Score.
- Confusion Matrix.
- Per-class performance.

## 5.4 Techniques to Handle Imbalanced Data

### 1. Oversampling

Oversampling increases the number of minority-class observations in the training dataset.

It may duplicate existing minority examples or generate synthetic observations.

**Example:** Increasing fraud observations from 50 to 300.

**Advantage:** Helps the model learn minority-class patterns.

**Limitation:** Simple duplication may cause overfitting.

### 2. Undersampling

Undersampling reduces the number of majority-class observations.

**Example:** Reducing legitimate transactions from 950 to 300.

**Advantage:** Reduces class dominance and training data size.

**Limitation:** Removing too many observations may discard useful information.

### 3. SMOTE

**SMOTE (Synthetic Minority Over-sampling Technique)** creates synthetic minority-class observations using existing minority-class examples and their nearest neighbours.

It does not simply duplicate every existing observation.

**Advantage:** Adds more variety to minority-class training data.

**Limitation:** Synthetic examples may be unsuitable when data contains noise or complex class boundaries.

### 4. Class Weights

Class weighting assigns different importance to different classes during model training.

Errors involving the minority class can be given a higher penalty.

**Example:** A fraud detection model may assign more weight to fraudulent transactions.

### 5. Threshold Adjustment

Many classifiers produce probabilities or scores before assigning a class.

The decision threshold can be changed to increase or decrease the number of positive predictions.

A lower threshold may increase recall but can also increase false positives.

### 6. Stratified Sampling

Stratified sampling preserves approximately the same class proportions when dividing a dataset into training and testing sets.

This helps ensure that minority classes are represented in both sets.

## 5.5 Balanced vs Imbalanced Classification

| Balanced Classification | Imbalanced Classification |
|---|---|
| Classes have approximately equal samples. | Classes have unequal samples. |
| Less majority-class dominance. | Majority class may dominate learning. |
| Accuracy may be more informative. | Accuracy may be misleading. |
| Usually requires fewer imbalance-specific techniques. | May require oversampling, undersampling or class weighting. |
| Example: 500 positive and 500 negative samples. | Example: 950 negative and 50 positive samples. |

---

# 6. Binary Classification

## 6.1 Definition

Binary Classification predicts one of two possible class labels using input features.

A binary classifier learns a decision rule that separates observations into positive and negative categories.

### Example: Student Result Prediction

A model predicts whether a student will pass or fail using study hours and attendance.

| Study Hours | Attendance | Result |
|---:|---:|---|
| 2 | 50% | Fail (0) |
| 5 | 75% | Pass (1) |
| 7 | 90% | Pass (1) |
| 1 | 40% | Fail (0) |

The model learns the patterns associated with each result.

## 6.2 Probability-Based Classification

Some binary classifiers estimate the probability that an observation belongs to the positive class.

For example:

\[
P(y=1|X)=0.85
\]

This means the model estimates an 85% probability that the observation belongs to Class 1.

A threshold is used to convert this probability into a class label.

### Classification Rule

\[
\hat{y}=
\begin{cases}
1 & \text{if }P(y=1|X)\geq t\\
0 & \text{if }P(y=1|X)<t
\end{cases}
\]

Where:

- X = Input features.
- t = Decision threshold.
- ŷ = Predicted class.

The threshold is often set to 0.5 as a default, but it can be adjusted according to application requirements.

### Example

If the predicted probability is 0.85:

- With threshold 0.50, prediction = Class 1.
- With threshold 0.90, prediction = Class 0.

This demonstrates how threshold selection changes classification decisions.

---

# 7. Linear Classification Model

## 7.1 Definition

A **Linear Classification Model** uses a linear combination of input features to separate observations into different classes.

It calculates a decision score using feature values, model weights and a bias term.

The score is then used to determine the predicted class.

## 7.2 Mathematical Representation

For n input features:

\[
f(X)=w_1x_1+w_2x_2+\cdots+w_nx_n+b
\]

In vector form:

\[
f(X)=w^TX+b
\]

Where:

- X = Input feature vector.
- w = Weight vector.
- b = Bias or intercept.
- f(X) = Decision score.

For a simple binary linear classifier:

\[
\hat{y}=
\begin{cases}
1 & \text{if }f(X)\geq0\\
0 & \text{if }f(X)<0
\end{cases}
\]

## 7.3 Role of Weights and Bias

### Weights

Weights indicate how strongly each input feature contributes to the decision score.

- Positive weight increases the score as the feature increases.
- Negative weight decreases the score as the feature increases.
- Larger absolute weights indicate a stronger contribution, subject to feature scaling.

### Bias

Bias is an additional constant that shifts the decision boundary.

It allows the model to position the decision boundary without requiring it to pass through the origin.

## 7.4 Solved Example

Suppose a student classification model uses:

- x₁ = Study hours.
- x₂ = Attendance percentage.

Consider the hypothetical decision function:

\[
f(X)=2x_1+0.05x_2-5
\]

For a student with:

- Study hours = 5.
- Attendance = 80%.

Substitute the values:

\[
f(X)=2(5)+0.05(80)-5
\]

\[
f(X)=10+4-5
\]

\[
f(X)=9
\]

Since the score is positive:

\[
\hat{y}=1
\]

The model predicts Class 1.

This is an illustrative decision rule, not a trained classifier.

## 7.5 Characteristics of Linear Classification

1. Uses a linear combination of input features.
2. Produces a linear decision boundary.
3. Often efficient for high-dimensional data.
4. Can be easier to interpret than complex nonlinear models.
5. May not capture complex nonlinear patterns without feature transformation.
6. Performance depends on the quality and scaling of input features.

---

# 8. Decision Boundary

## 8.1 Definition

A **Decision Boundary** is a line, plane or higher-dimensional surface that separates different predicted classes in a feature space.

It determines how a classification model divides the input space into different class regions.

For a linear classifier, the decision boundary is formed where the decision score equals zero.

## 8.2 Mathematical Representation

For two input features:

\[
w_1x_1+w_2x_2+b=0
\]

For multiple features:

\[
w^TX+b=0
\]

This equation represents the points where the classifier is equally positioned between its decision regions.

## 8.3 Types of Decision Boundaries

### 1. Linear Decision Boundary

A linear decision boundary is a straight line in two-dimensional space or a hyperplane in higher-dimensional space.

**Example:** A Linear SVM separates two classes using a straight boundary.

### 2. Nonlinear Decision Boundary

A nonlinear decision boundary is a curved or complex boundary that separates classes when a straight line is insufficient.

**Example:** An RBF Kernel SVM can create curved boundaries.

## 8.4 Example

Suppose a classifier uses:

- X-axis: Study hours.
- Y-axis: Attendance.

It separates students into Pass and Fail categories.

Observations on one side of the boundary are predicted as Pass, while observations on the other side are predicted as Fail.

The decision boundary is determined by the learned model parameters.

## 8.5 Importance of Decision Boundaries

1. Separate different classes.
2. Determine predicted categories.
3. Help visualise classification behaviour.
4. Explain how a model divides feature space.
5. Help identify whether a linear or nonlinear classifier is appropriate.

---

# 9. Performance Evaluation of Classification

## 9.1 Introduction

Performance evaluation measures how effectively a classification model predicts the correct class labels.

A model should be evaluated using data that was not used to train it, so that its performance on unseen observations can be estimated.

The commonly used evaluation techniques are:

1. Confusion Matrix.
2. Accuracy.
3. Precision.
4. Recall.
5. F1-Score.

## 9.2 Training Accuracy vs Testing Accuracy

| Training Accuracy | Testing Accuracy |
|---|---|
| Measures performance on training data. | Measures performance on unseen testing data. |
| Shows how well the model fits training observations. | Shows how well the model generalises. |
| May be very high when the model overfits. | Helps identify poor generalisation. |

A large difference between training and testing performance can indicate overfitting.

## 9.3 Actual vs Predicted Values

Classification evaluation compares the actual class with the predicted class.

| Actual Class | Predicted Class | Result |
|---|---|---|
| Positive | Positive | Correct |
| Positive | Negative | Incorrect |
| Negative | Positive | Incorrect |
| Negative | Negative | Correct |

These outcomes form the confusion matrix.

---

# 10. Confusion Matrix

## 10.1 Definition

A **Confusion Matrix** is a table used to evaluate a classification model by comparing actual class labels with predicted class labels.

It shows the number of correct and incorrect predictions made by the model.

For binary classification, it contains four possible outcomes:

1. True Positive (TP).
2. True Negative (TN).
3. False Positive (FP).
4. False Negative (FN).

## 10.2 Binary Confusion Matrix

| Actual / Predicted | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | True Positive (TP) | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN) |

## 10.3 Explanation of Four Outcomes

### 1. True Positive (TP)

The actual class is positive, and the model correctly predicts positive.

**Example:** A fraudulent transaction is correctly identified as fraud.

### 2. True Negative (TN)

The actual class is negative, and the model correctly predicts negative.

**Example:** A legitimate transaction is correctly identified as legitimate.

### 3. False Positive (FP)

The actual class is negative, but the model incorrectly predicts positive.

It is also called a **Type I Error**.

**Example:** A legitimate transaction is incorrectly marked as fraudulent.

### 4. False Negative (FN)

The actual class is positive, but the model incorrectly predicts negative.

It is also called a **Type II Error**.

**Example:** A fraudulent transaction is incorrectly classified as legitimate.

## 10.4 Worked Example

Consider a fraud detection model evaluated on 100 transactions.

| Actual / Predicted | Predicted Fraud | Predicted Legitimate |
|---|---:|---:|
| Actual Fraud | 30 (TP) | 10 (FN) |
| Actual Legitimate | 5 (FP) | 55 (TN) |

Therefore:

- TP = 30.
- TN = 55.
- FP = 5.
- FN = 10.

Total observations:

\[
N=TP+TN+FP+FN
\]

\[
N=30+55+5+10=100
\]

## 10.5 Important Observations

- TP and TN represent correct predictions.
- FP and FN represent incorrect predictions.
- A high number of FP indicates many false positive alerts.
- A high number of FN indicates many missed positive cases.

## 10.6 Importance of Confusion Matrix

1. Shows correct and incorrect predictions.
2. Identifies false positives and false negatives.
3. Helps calculate evaluation metrics.
4. Reveals class-specific performance.
5. Helps analyse imbalanced datasets.
6. Provides more information than accuracy alone.

---

# 11. Accuracy, Precision, Recall and F1-Score

These are commonly used evaluation metrics for classification models.

## 11.1 Accuracy

**Definition:** Accuracy measures the proportion of total predictions that are correct.

It considers both positive and negative correct predictions.

### Formula

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

### Solved Example

Using the confusion matrix:

- TP = 30.
- TN = 55.
- FP = 5.
- FN = 10.

\[
Accuracy=\frac{30+55}{30+55+5+10}
\]

\[
Accuracy=\frac{85}{100}=0.85
\]

\[
Accuracy=85\%
\]

**Interpretation:** The model correctly classifies 85% of all transactions.

### Advantages

- Easy to calculate.
- Simple to understand.
- Useful when classes are reasonably balanced.

### Limitations

- Can be misleading for imbalanced datasets.
- Does not explain the types of classification errors.
- May hide poor minority-class performance.

## 11.2 Precision

**Definition:** Precision measures the proportion of predicted positive observations that are actually positive.

It answers:

**Out of all observations predicted as positive, how many were actually positive?**

### Formula

\[
Precision=\frac{TP}{TP+FP}
\]

### Solved Example

\[
Precision=\frac{30}{30+5}
\]

\[
Precision=\frac{30}{35}=0.8571
\]

\[
Precision=85.71\%
\]

**Interpretation:** Approximately 85.71% of transactions predicted as fraudulent were actually fraudulent.

### Importance

Precision is important when false positive predictions are costly.

**Example:** In fraud detection, high precision helps reduce incorrect fraud alerts on legitimate customers.

## 11.3 Recall

**Definition:** Recall measures the proportion of actual positive observations that are correctly identified by the model.

It is also called **Sensitivity** or **True Positive Rate (TPR)**.

It answers:

**Out of all actual positive observations, how many did the model correctly identify?**

### Formula

\[
Recall=\frac{TP}{TP+FN}
\]

### Solved Example

\[
Recall=\frac{30}{30+10}
\]

\[
Recall=\frac{30}{40}=0.75
\]

\[
Recall=75\%
\]

**Interpretation:** The model correctly identifies 75% of all fraudulent transactions.

### Importance

Recall is important when missing positive cases is costly.

**Example:** In disease screening, high recall helps reduce the number of actual positive cases that are missed.

## 11.4 F1-Score

**Definition:** F1-Score is the harmonic mean of Precision and Recall. It combines both metrics into one value.

### Formula

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

It can also be calculated directly from the confusion matrix:

\[
F1=\frac{2TP}{2TP+FP+FN}
\]

### Solved Example

Precision = 0.8571.

Recall = 0.75.

\[
F1=2\times\frac{0.8571\times0.75}{0.8571+0.75}
\]

\[
F1\approx0.80
\]

\[
F1\approx80\%
\]

**Interpretation:** The model has an F1-Score of approximately 80%, combining precision and recall.

### Importance

- Useful when both false positives and false negatives matter.
- Helpful when evaluating imbalanced datasets.
- Provides a single measure combining precision and recall.

### Limitation

F1-Score does not include True Negatives directly. Therefore, it should be considered along with other metrics when negative-class performance matters.

## 11.5 Comparison of Evaluation Metrics

| Metric | Formula | Main Purpose |
|---|---|---|
| Accuracy | (TP + TN) / Total | Measures overall correctness. |
| Precision | TP / (TP + FP) | Measures correctness of positive predictions. |
| Recall | TP / (TP + FN) | Measures identification of actual positives. |
| F1-Score | 2 × (Precision × Recall) / (Precision + Recall) | Balances precision and recall. |

## 11.6 When Should Each Metric Be Used?

| Situation | Important Metric | Reason |
|---|---|---|
| Balanced classification | Accuracy | Overall correctness is useful. |
| Fraud alert system | Precision | Reduce false fraud alerts. |
| Disease screening | Recall | Avoid missing actual positive cases. |
| Imbalanced dataset | F1-Score and per-class metrics | Balance precision and recall. |
| General evaluation | Confusion Matrix | Understand all prediction outcomes. |

## 11.7 Important Difference: Precision vs Recall

| Precision | Recall |
|---|---|
| Focuses on predicted positive observations. | Focuses on actual positive observations. |
| Answers: How many predicted positives are correct? | Answers: How many actual positives were found? |
| Uses TP and FP. | Uses TP and FN. |
| High precision means fewer false positives. | High recall means fewer false negatives. |

---

# 12. Multiclass Classification

## 12.1 Definition

Multiclass Classification is a supervised learning problem in which a model predicts one class from three or more possible categories.

Unlike binary classification, it handles multiple output classes.

### Example: Flower Classification

A model identifies three flower species:

1. Setosa.
2. Versicolor.
3. Virginica.

| Flower | Predicted Category |
|---|---|
| Flower 1 | Setosa |
| Flower 2 | Versicolor |
| Flower 3 | Virginica |
| Flower 4 | Setosa |

## 12.2 Working Principle

1. Collect labelled data containing multiple classes.
2. Preprocess the dataset.
3. Extract useful features.
4. Select a multiclass classification algorithm.
5. Train the model.
6. Calculate class scores or probabilities.
7. Select the predicted class.
8. Evaluate performance using multiclass metrics.

## 12.3 Multiclass Classification Approaches

There are two important strategies for extending binary classifiers to multiclass problems:

- One-vs-One (OvO).
- One-vs-All (OvA), also called One-vs-Rest (OvR).

Some algorithms, such as decision trees and KNN, can directly handle multiple classes without requiring these strategies.

---

# 13. One-vs-One (OvO) Classification

## 13.1 Definition

**One-vs-One (OvO)** is a multiclass classification strategy in which a separate binary classifier is trained for every possible pair of classes.

Each classifier learns to distinguish between only two classes.

The final class is selected using combined predictions or votes from all pairwise classifiers.

## 13.2 Working Principle

Suppose a dataset contains three classes:

- Class A.
- Class B.
- Class C.

OvO creates one classifier for each possible pair.

### Classifier Formation

| Classifier | Classes Compared |
|---|---|
| Classifier 1 | A vs B |
| Classifier 2 | A vs C |
| Classifier 3 | B vs C |

### Number of Classifiers

For C classes:

\[
Number\ of\ Classifiers=\frac{C(C-1)}{2}
\]

Where C represents the total number of classes.

For three classes:

\[
\frac{3(3-1)}{2}
\]

\[
=\frac{6}{2}=3
\]

Therefore, three binary classifiers are required.

## 13.3 Step-by-Step Example

Suppose a model has to classify an observation into A, B or C.

The classifiers produce the following predictions:

| Classifier | Prediction |
|---|---|
| A vs B | A |
| A vs C | A |
| B vs C | C |

### Voting

| Class | Number of Votes |
|---|---:|
| A | 2 |
| B | 0 |
| C | 1 |

Class A receives the highest number of votes.

**Final Prediction = Class A**

## 13.4 Advantages

1. Each classifier handles only two classes.
2. Works with binary classification algorithms.
3. Useful for multiclass SVM classification.
4. Pairwise classification problems may be easier to solve.
5. Each classifier focuses on a specific class pair.

## 13.5 Limitations

1. The number of classifiers increases rapidly with the number of classes.
2. Prediction may require evaluating several classifiers.
3. Some implementations may produce tied votes.
4. Training and prediction can become expensive for large numbers of classes.

---

# 14. One-vs-All (OvA) Classification

## 14.1 Definition

**One-vs-All (OvA)**, also called One-vs-Rest (OvR), is a multiclass classification strategy in which one binary classifier is trained for each class.

Each classifier learns to identify whether an observation belongs to its assigned class or to any of the remaining classes.

## 14.2 Working Principle

Suppose a dataset contains three classes:

- Class A.
- Class B.
- Class C.

OvA creates three binary classifiers.

### Classifier Formation

| Classifier | Positive Class | Negative Class |
|---|---|---|
| Classifier 1 | A | B and C |
| Classifier 2 | B | A and C |
| Classifier 3 | C | A and B |

### Number of Classifiers

For C classes:

\[
Number\ of\ Classifiers=C
\]

For three classes:

\[
Number\ of\ Classifiers=3
\]

## 14.3 Step-by-Step Example

Suppose a new observation is passed through all three classifiers.

Each classifier returns a score representing its support for the positive class.

| Classifier | Positive-Class Score |
|---|---:|
| A vs Rest | 0.25 |
| B vs Rest | 0.80 |
| C vs Rest | 0.35 |

The highest score is 0.80.

**Final Prediction = Class B**

The scores are illustrative. Depending on the algorithm, these values may be decision scores rather than calibrated probabilities.

## 14.4 Advantages

1. Requires only one classifier per class.
2. Simple to implement.
3. Often computationally efficient compared with OvO when many classes are present.
4. Can be used with different binary classification algorithms.
5. Each classifier focuses on identifying one particular class.

## 14.5 Limitations

1. Each classifier must separate one class from all remaining classes.
2. The positive and negative groups may be highly imbalanced.
3. Scores from different classifiers may not be directly comparable.
4. Some observations may receive weak or conflicting scores.

---

# 15. One-vs-One vs One-vs-All

| Comparison | One-vs-One (OvO) | One-vs-All (OvA) |
|---|---|---|
| Full Form | One-vs-One | One-vs-All |
| Approach | Compares every pair of classes. | Compares one class against all remaining classes. |
| Number of Classifiers | C(C-1)/2 | C |
| Training Data | Each classifier uses a pair of classes. | Each classifier uses all classes. |
| Complexity | More classifiers as class count increases. | Fewer classifiers. |
| Prediction | Uses pairwise votes or scores. | Selects the class with the highest score. |
| Common Use | Multiclass SVM. | Linear classifiers and other binary models. |

### Example with Five Classes

| Method | Calculation | Number of Classifiers |
|---|---|---:|
| OvO | 5 × 4 / 2 | 10 |
| OvA | 5 | 5 |

**Important:** OvO and OvA are strategies for extending binary classifiers to multiclass problems. They are not separate learning algorithms.

---

# 16. Multiclass Confusion Matrix

## 16.1 Definition

A **Multiclass Confusion Matrix** is a table used to evaluate a classification model that predicts three or more classes.

For C classes, the confusion matrix contains C rows and C columns.

- Rows represent actual classes.
- Columns represent predicted classes.
- Diagonal elements represent correct predictions.
- Off-diagonal elements represent incorrect predictions.

## 16.2 Example: Three-Class Confusion Matrix

Consider a flower classification model with three classes:

- Setosa.
- Versicolor.
- Virginica.

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 45 | 2 | 3 |
| Versicolor | 4 | 40 | 6 |
| Virginica | 1 | 5 | 44 |

## 16.3 Interpretation

### Setosa

- 45 flowers are correctly predicted as Setosa.
- 2 are incorrectly predicted as Versicolor.
- 3 are incorrectly predicted as Virginica.

### Versicolor

- 40 flowers are correctly predicted as Versicolor.
- 4 are incorrectly predicted as Setosa.
- 6 are incorrectly predicted as Virginica.

### Virginica

- 44 flowers are correctly predicted as Virginica.
- 1 is incorrectly predicted as Setosa.
- 5 are incorrectly predicted as Versicolor.

## 16.4 Total Correct Predictions

Correct predictions are the diagonal values.

\[
Correct=45+40+44=129
\]

Total observations:

\[
Total=150
\]

Overall accuracy:

\[
Accuracy=\frac{129}{150}
\]

\[
Accuracy=0.86=86\%
\]

## 16.5 Importance

1. Evaluates performance across multiple classes.
2. Identifies which classes are confused with one another.
3. Shows correct and incorrect predictions.
4. Helps calculate per-class Precision and Recall.
5. Provides information about class-specific errors.

---

# 17. Per-Class Precision and Per-Class Recall

In multiclass classification, Precision and Recall can be calculated separately for every class.

For each calculation, the selected class is treated as positive and all other classes are treated as negative.

This is called the **One-vs-Rest evaluation approach**.

## 17.1 Per-Class Precision

**Definition:** Per-Class Precision measures how many observations predicted as a particular class actually belong to that class.

### Formula

\[
Precision_i=\frac{TP_i}{TP_i+FP_i}
\]

Where:

- TPᵢ = Correct predictions for class i.
- FPᵢ = Observations from other actual classes incorrectly predicted as class i.

### Example: Setosa

From the confusion matrix:

- TP = 45.
- FP = 4 + 1 = 5.

\[
Precision_{Setosa}=\frac{45}{45+5}
\]

\[
Precision_{Setosa}=0.90=90\%
\]

**Interpretation:** 90% of all observations predicted as Setosa actually belong to Setosa.

## 17.2 Per-Class Recall

**Definition:** Per-Class Recall measures how many actual observations belonging to a particular class are correctly identified.

### Formula

\[
Recall_i=\frac{TP_i}{TP_i+FN_i}
\]

Where:

- TPᵢ = Correct predictions for class i.
- FNᵢ = Observations of class i incorrectly predicted as other classes.

### Example: Setosa

From the confusion matrix:

- TP = 45.
- FN = 2 + 3 = 5.

\[
Recall_{Setosa}=\frac{45}{45+5}
\]

\[
Recall_{Setosa}=0.90=90\%
\]

**Interpretation:** The model correctly identifies 90% of all actual Setosa flowers.

## 17.3 Per-Class Calculation

Using the same confusion matrix:

| Class | TP | FP | FN |
|---|---:|---:|---:|
| Setosa | 45 | 5 | 5 |
| Versicolor | 40 | 7 | 10 |
| Virginica | 44 | 9 | 6 |

### Precision and Recall Results

| Class | Precision | Recall |
|---|---:|---:|
| Setosa | 90% | 90% |
| Versicolor | 85.11% | 80% |
| Virginica | 83.02% | 88% |

## 17.4 Importance

- Identifies the performance of individual classes.
- Helps find classes that are difficult to predict.
- Prevents poor minority-class performance from being hidden by overall accuracy.
- Helps compare class-specific model behaviour.

---

# 18. Macro, Micro and Weighted Averaging Methods

## 18.1 Introduction

In multiclass classification, Precision, Recall and F1-Score are calculated separately for each class.

To obtain a single overall metric, the class-wise results can be combined using different averaging methods.

The three common methods are:

1. Macro Averaging.
2. Micro Averaging.
3. Weighted Averaging.

They differ in how they assign importance to each class.

## 18.2 Macro Averaging

**Definition:** Macro Averaging calculates the metric separately for every class and then takes the simple arithmetic mean of the class-wise results.

Every class receives equal importance, regardless of the number of observations in that class.

### Formula

\[
Macro\ Precision=\frac{\sum_{i=1}^{C}Precision_i}{C}
\]

\[
Macro\ Recall=\frac{\sum_{i=1}^{C}Recall_i}{C}
\]

\[
Macro\ F1=\frac{\sum_{i=1}^{C}F1_i}{C}
\]

Where C is the total number of classes.

### Solved Example

Suppose three classes have the following F1-Scores:

| Class | F1-Score |
|---|---:|
| A | 90% |
| B | 80% |
| C | 70% |

\[
Macro\ F1=\frac{90+80+70}{3}
\]

\[
Macro\ F1=\frac{240}{3}=80\%
\]

### Characteristics

1. Gives equal importance to every class.
2. Does not consider the number of observations in each class.
3. Highlights poor performance on minority classes.
4. Useful when all classes are equally important.

### Limitation

A small class and a large class contribute equally, even if their sample counts are very different.

## 18.3 Micro Averaging

**Definition:** Micro Averaging combines the total True Positives, False Positives and False Negatives across all classes before calculating the evaluation metric.

Every individual observation contributes equally.

### Formula

\[
Micro\ Precision=\frac{\sum TP_i}{\sum TP_i+\sum FP_i}
\]

\[
Micro\ Recall=\frac{\sum TP_i}{\sum TP_i+\sum FN_i}
\]

\[
Micro\ F1=2\times\frac{Micro\ Precision\times Micro\ Recall}{Micro\ Precision+Micro\ Recall}
\]

### Characteristics

1. Combines prediction results across all classes.
2. Gives equal importance to individual observations.
3. Larger classes naturally contribute more observations.
4. Useful for measuring overall classification performance.

### Important Property

In standard single-label multiclass classification:

\[
Micro\ Precision=Micro\ Recall=Micro\ F1=Accuracy
\]

This equality assumes each observation has exactly one actual class and exactly one predicted class.

## 18.4 Weighted Averaging

**Definition:** Weighted Averaging calculates a metric for each class and then takes the average using the number of actual observations in each class as its weight.

Each class contributes according to its support.

**Support** means the number of actual observations belonging to a class.

### Formula

\[
Weighted\ Metric=\frac{\sum_{i=1}^{C}(Metric_i\times Support_i)}{\sum_{i=1}^{C}Support_i}
\]

### Solved Example

| Class | F1-Score | Support |
|---|---:|---:|
| A | 90% | 50 |
| B | 80% | 30 |
| C | 70% | 20 |

Total support:

\[
50+30+20=100
\]

Weighted F1:

\[
=\frac{(90\times50)+(80\times30)+(70\times20)}{100}
\]

\[
=\frac{4500+2400+1400}{100}
\]

\[
=83\%
\]

### Characteristics

1. Considers the number of observations in each class.
2. Larger classes have greater influence.
3. Useful when class distributions are unequal.
4. Represents performance while considering class support.

### Limitation

Poor performance on minority classes may be hidden because larger classes contribute more to the final score.

## 18.5 Comparison of Averaging Methods

| Comparison | Macro | Micro | Weighted |
|---|---|---|---|
| Calculation | Average of class-wise metrics. | Combines total TP, FP and FN. | Average weighted by class support. |
| Class Importance | Equal for every class. | Equal for every observation. | Based on class size. |
| Imbalanced Data | Highlights minority classes. | Influenced by total observations. | Influenced by larger classes. |
| Main Use | Equal class importance. | Overall performance. | Performance reflecting class distribution. |
| Limitation | Ignores class size. | Can hide minority-class weaknesses. | Minority classes may have less influence. |

## 18.6 When to Use Each Method?

| Situation | Suitable Averaging |
|---|---|
| All classes are equally important. | Macro |
| Overall performance across observations is required. | Micro |
| Class frequencies should influence the result. | Weighted |
| Minority-class performance must be visible. | Macro and per-class metrics |
| Dataset is highly imbalanced. | Compare Macro, Weighted and per-class metrics |

---

# 19. Classification Algorithms

Classification algorithms learn patterns from labelled training data and use those patterns to predict class labels for new observations.

The important algorithms covered in this syllabus are:

1. K-Nearest Neighbors (KNN).
2. Linear Support Vector Machine (SVM).
3. Soft Margin SVM.
4. SVM Kernel Functions.

---

# 20. K-Nearest Neighbors (KNN)

## 20.1 Definition

**K-Nearest Neighbors (KNN)** is a supervised Machine Learning algorithm used for both classification and regression.

In classification, it assigns a new observation to the class most frequently represented among its K nearest training observations.

KNN is called a **lazy learning algorithm** because it does not construct an explicit predictive model during training. It stores the training data and performs distance calculations when a prediction is required.

## 20.2 Why is KNN Called Lazy Learning?

In many algorithms, training involves learning model parameters.

KNN follows a different approach:

- It stores the training observations.
- It does not learn a complex decision function during training.
- When new data arrives, it calculates distances to stored observations.
- It uses the nearest observations to make a prediction.

Therefore, most of its computational work happens during prediction rather than training.

## 20.3 Working Principle of KNN

1. **Choose K:** Select the number of nearest neighbours to consider.
2. **Calculate Distance:** Calculate the distance between the new observation and all training observations.
3. **Find Nearest Neighbours:** Sort observations based on their distance.
4. **Select K Neighbours:** Choose the K closest observations.
5. **Majority Voting:** Count the class labels among the selected neighbours.
6. **Predict Class:** Assign the class with the highest number of votes.

## 20.4 Mathematical Formula: Euclidean Distance

Euclidean Distance is a commonly used distance measure in KNN.

For two points:

\[
A=(x_1,y_1),\quad B=(x_2,y_2)
\]

The Euclidean distance is:

\[
d(A,B)=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

For n-dimensional observations:

\[
d(X,Y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

Where:

- X and Y = Two observations.
- n = Number of features.
- xᵢ and yᵢ = Values of the corresponding features.

A smaller distance indicates that two observations are closer in feature space.

## 20.5 Step-by-Step Example

Suppose a fruit classification model uses two features:

- Weight.
- Size.

It must predict whether a new fruit belongs to the Apple or Orange class.

Let K = 3.

The three nearest training observations are:

| Neighbour | Fruit Class |
|---|---|
| Neighbour 1 | Apple |
| Neighbour 2 | Apple |
| Neighbour 3 | Orange |

### Voting

| Class | Votes |
|---|---:|
| Apple | 2 |
| Orange | 1 |

Apple receives the majority of votes.

**Final Prediction = Apple**

## 20.6 Choosing the Value of K

The value of K determines how many neighbours participate in the classification decision.

| K Value | Behaviour |
|---|---|
| K = 1 | Uses only the closest observation. |
| Small K | Creates more flexible decision boundaries. |
| Moderate K | Considers a larger local neighbourhood. |
| Large K | Produces smoother decision boundaries. |
| Very Large K | May favour the majority class. |

### Effect of Small K

When K is very small:

- The model depends heavily on nearby observations.
- Noise and outliers can affect predictions.
- Decision boundaries may become irregular.
- Overfitting may occur.

### Effect of Large K

When K is very large:

- More observations influence the prediction.
- Local patterns may be ignored.
- The model may favour majority classes.
- Underfitting may occur.

### How to Select K?

K is commonly selected using validation data or cross-validation.

The best K depends on the dataset and should not be chosen using a fixed universal rule.

## 20.7 Distance Measures in KNN

### 1. Euclidean Distance

Measures the straight-line distance between two points.

\[
d(X,Y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

### 2. Manhattan Distance

Calculates the sum of absolute differences between corresponding features.

\[
d(X,Y)=\sum_{i=1}^{n}|x_i-y_i|
\]

### 3. Minkowski Distance

A generalised distance measure that includes Euclidean and Manhattan distances as special cases.

\[
d(X,Y)=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{1/p}
\]

### 4. Hamming Distance

Counts the number of positions at which two categorical or binary vectors differ.

Example:

`A = 10110`

`B = 10011`

Hamming Distance = 2.

## 20.8 Importance of Feature Scaling in KNN

KNN depends on distance calculations. Therefore, features with large numerical ranges can dominate the distance.

### Example

Consider two features:

- Age: 18 to 60.
- Salary: ₹10,000 to ₹1,00,000.

Salary has a much larger numerical range than age.

Without scaling, salary differences may dominate the distance calculation even if age is equally important.

### Common Scaling Techniques

**Standardisation:**

\[
z=\frac{x-\mu}{\sigma}
\]

Where:

- x = Original value.
- μ = Mean.
- σ = Standard deviation.

**Min-Max Normalisation:**

\[
x'=\frac{x-x_{min}}{x_{max}-x_{min}}
\]

Both techniques help place numerical features on comparable scales.

## 20.9 Python Implementation of KNN

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Standardise features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create KNN model
knn = KNeighborsClassifier(n_neighbors=5)

# Train model
knn.fit(X_train, y_train)

# Make predictions
y_pred = knn.predict(X_test)

# Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))
```

### Code Explanation

1. Load the Iris dataset.
2. Separate input features and target labels.
3. Divide the data into training and testing sets.
4. Standardise features using the training data.
5. Create a KNN classifier with K = 5.
6. Train the model using `fit()`.
7. Predict test labels using `predict()`.
8. Calculate accuracy and display the confusion matrix and classification report.

**Important:** The scaler is fitted only on the training data. The same transformation is then applied to the test data to avoid data leakage.

## 20.10 Advantages of KNN

1. Simple to understand and implement.
2. No complex training process.
3. Supports multiclass classification.
4. Can model nonlinear decision boundaries.
5. No strong assumption about the data distribution.
6. Can be used for classification and regression.

## 20.11 Limitations of KNN

1. Prediction can be slow for large datasets.
2. Requires storing training observations.
3. Sensitive to feature scaling.
4. Sensitive to irrelevant features and noise.
5. Performance may decrease in high-dimensional data.
6. Choosing the correct K value is important.
7. Majority voting may favour the majority class in imbalanced datasets.

## 20.12 Applications of KNN

- Image classification.
- Handwriting recognition.
- Pattern recognition.
- Recommendation systems.
- Medical data classification.
- Similarity-based search.
- Customer behaviour analysis.

---

# 21. Support Vector Machine (SVM)

## 21.1 Definition

**Support Vector Machine (SVM)** is a supervised Machine Learning algorithm used mainly for classification.

It identifies a decision boundary, called a hyperplane, that separates different classes.

SVM attempts to select a hyperplane with the maximum possible margin between the nearest observations of different classes.

## 21.2 Main Objective of SVM

The main objective of SVM is to find an optimal separating hyperplane.

Instead of selecting any possible separating boundary, SVM focuses on maximising the margin between classes.

A larger margin can improve the model's ability to generalise to unseen observations, although actual performance also depends on data quality and model settings.

## 21.3 Important Terminologies

| Term | Meaning |
|---|---|
| Hyperplane | Decision boundary separating classes. |
| Margin | Distance between the hyperplane and the nearest observations. |
| Support Vectors | Training observations closest to the decision boundary. |
| Kernel | Function used to calculate relationships in a transformed feature space. |
| Slack Variables | Variables that allow margin violations in Soft Margin SVM. |
| Regularisation | Controls the trade-off between margin size and training errors. |

## 21.4 Working Principle of SVM

1. Represent training observations in feature space.
2. Identify possible separating hyperplanes.
3. Find the support vectors closest to the boundary.
4. Calculate the margin.
5. Select the hyperplane with the maximum margin under the chosen constraints.
6. Use the trained decision function to classify new observations.

## 21.5 Mathematical Representation

A linear SVM decision boundary is represented as:

\[
w^Tx+b=0
\]

Where:

- w = Weight vector.
- x = Input feature vector.
- b = Bias.
- The equation represents the separating hyperplane.

The decision function is:

\[
f(x)=w^Tx+b
\]

For class labels -1 and +1:

\[
\hat{y}=sign(f(x))
\]

The sign determines which side of the hyperplane contains the observation.

## 21.6 Hyperplane in Different Dimensions

| Feature Space | Decision Boundary |
|---|---|
| One-dimensional | A point |
| Two-dimensional | A line |
| Three-dimensional | A plane |
| Higher-dimensional | A hyperplane |

## 21.7 Margin in SVM

The margin is the distance between the separating hyperplane and the closest observations from both classes.

For a canonical linear SVM, the margin width is:

\[
Margin=\frac{2}{||w||}
\]

Where ||w|| is the Euclidean norm of the weight vector.

SVM attempts to maximise the margin, subject to the selected training constraints.

## 21.8 Support Vectors

Support vectors are the training observations closest to the decision boundary.

They are important because they determine the position and orientation of the maximum-margin hyperplane.

### Important Points

1. Support vectors lie on or within the margin boundaries.
2. They influence the learned decision boundary.
3. Observations farther away generally have less direct influence.
4. Changing important support vectors can change the decision boundary.

## 21.9 Advantages of SVM

- Effective in high-dimensional feature spaces.
- Uses a maximum-margin learning principle.
- Can model linear and nonlinear boundaries.
- Can work well with relatively small and medium-sized datasets.
- Kernel functions provide flexibility.

## 21.10 Limitations of SVM

- Requires parameter tuning.
- Can be computationally expensive for large datasets.
- Sensitive to feature scaling.
- Results can be difficult to interpret with nonlinear kernels.
- Performance depends on kernel and regularisation choices.

---

# 22. Linear Support Vector Machine (Linear SVM)

## 22.1 Definition

**Linear SVM** is a Support Vector Machine classifier that uses a straight decision boundary in two dimensions or a hyperplane in higher dimensions to separate classes.

It is suitable when the classes can be separated reasonably well using a linear boundary.

## 22.2 Working Principle

1. Represent the observations using input features.
2. Identify a separating hyperplane.
3. Find the nearest observations from each class.
4. Calculate the margin.
5. Select the maximum-margin hyperplane.
6. Use the learned hyperplane to classify new observations.

## 22.3 Mathematical Objective

For linearly separable data, a Hard Margin SVM solves:

\[
\min_{w,b}\frac{1}{2}||w||^2
\]

Subject to:

\[
y_i(w^Tx_i+b)\geq1
\]

Where:

- xᵢ = Training observation.
- yᵢ = Class label, usually -1 or +1.
- w = Weight vector.
- b = Bias.

The objective minimises the squared magnitude of the weight vector, which is equivalent to maximising the margin.

## 22.4 Characteristics

1. Uses a linear decision boundary.
2. Maximises the separation margin.
3. Can perform well in high-dimensional spaces.
4. Uses support vectors to determine the boundary.
5. Suitable for approximately linearly separable data.
6. Does not directly model complex nonlinear patterns in the original feature space.

## 22.5 Advantages

- Effective for high-dimensional datasets.
- Can be computationally efficient compared with nonlinear kernels.
- Performs well when class separation is approximately linear.
- Uses a clear maximum-margin objective.

## 22.6 Limitations

- Cannot directly model complex nonlinear boundaries.
- Sensitive to feature scaling.
- Performance depends on parameter selection.
- May be affected by overlapping classes and outliers.

---

# 23. Soft Margin SVM

## 23.1 Definition

**Soft Margin SVM** is an extension of SVM that allows some observations to violate the margin or even be incorrectly classified.

It is useful when real-world datasets contain noise, overlapping classes or outliers.

Unlike Hard Margin SVM, Soft Margin SVM does not require every training observation to be perfectly separated.

## 23.2 Need for Soft Margin SVM

Real-world datasets are often not perfectly linearly separable because:

1. Different classes may overlap.
2. Data may contain noise.
3. Outliers may be present.
4. Some observations may be incorrectly labelled.
5. Perfect separation may cause overfitting.

Soft Margin SVM balances margin maximisation with the cost of classification errors.

## 23.3 Slack Variables

Soft Margin SVM introduces **slack variables (ξᵢ)** to allow margin violations.

A slack variable measures how much an observation violates the required margin constraint.

### Mathematical Objective

\[
\min_{w,b,\xi}\frac{1}{2}||w||^2+C\sum_{i=1}^{n}\xi_i
\]

Subject to:

\[
y_i(w^Tx_i+b)\geq1-\xi_i
\]

\[
\xi_i\geq0
\]

Where:

- w = Weight vector.
- b = Bias.
- ξᵢ = Slack variable for observation i.
- C = Regularisation parameter.
- n = Number of training observations.

## 23.4 Meaning of Slack Variables

| Slack Variable | Meaning |
|---|---|
| ξᵢ = 0 | Observation satisfies the margin constraint. |
| 0 < ξᵢ < 1 | Observation is inside the margin but correctly classified. |
| ξᵢ = 1 | Observation is on the decision boundary. |
| ξᵢ > 1 | Observation is incorrectly classified. |

## 23.5 Role of C Parameter

The C parameter controls the trade-off between maximising the margin and penalising margin violations.

### Large C

- Penalises violations more strongly.
- Tries to classify training observations more correctly.
- May produce a narrower margin.
- Can increase overfitting risk.

### Small C

- Allows more margin violations.
- Places greater emphasis on a wider margin.
- Can produce a smoother decision boundary.
- May increase underfitting risk if chosen too small.

## 23.6 Hard Margin vs Soft Margin SVM

| Hard Margin SVM | Soft Margin SVM |
|---|---|
| Requires perfect separation. | Allows margin violations. |
| Does not use slack variables. | Uses slack variables. |
| Sensitive to outliers. | More tolerant of noisy data. |
| Suitable for linearly separable data. | Suitable for overlapping real-world data. |
| Strict separation constraints. | Balances margin and classification errors. |

## 23.7 Python Implementation of Linear SVM

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Standardise features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create Linear SVM model
model = LinearSVC(C=1.0, random_state=42)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

### Code Explanation

1. Load the Iris dataset.
2. Separate features and class labels.
3. Divide the dataset into training and testing sets.
4. Standardise the numerical features.
5. Create a Linear SVM classifier.
6. Train the classifier.
7. Predict the class labels of test observations.
8. Evaluate the model using accuracy and a classification report.

**Note:** `LinearSVC` uses a linear SVM formulation with regularisation. Its implementation is not identical to every other SVM implementation.

---

# 24. Kernel Functions in SVM

## 24.1 Introduction

A **Kernel Function** allows SVM to model nonlinear decision boundaries by calculating relationships between observations in an implicitly transformed feature space.

When data cannot be separated using a straight line in the original feature space, a suitable nonlinear kernel can help SVM identify a more suitable boundary.

This technique is based on the **Kernel Trick**.

## 24.2 Need for Kernel Functions

Consider a dataset containing two classes arranged in circular patterns:

- Class A is concentrated near the centre.
- Class B surrounds Class A.

A straight line cannot effectively separate these two classes.

A nonlinear kernel can represent the relationships in a transformed feature space, allowing SVM to find a separating hyperplane there.

When viewed in the original feature space, this can produce a curved decision boundary.

## 24.3 What is the Kernel Trick?

The Kernel Trick calculates the inner product between transformed observations without explicitly constructing all transformed features.

A kernel function is represented as:

\[
K(x_i,x_j)=\phi(x_i)^T\phi(x_j)
\]

Where:

- xᵢ and xⱼ = Original input observations.
- φ = Feature transformation.
- K = Kernel function.

The transformation may map data into a higher-dimensional feature space.

This allows SVM to model complex patterns more efficiently than explicitly calculating every transformed feature.

## 24.4 Common Kernel Functions

1. Linear Kernel.
2. Radial Basis Function (RBF / Gaussian) Kernel.
3. Polynomial Kernel.
4. Sigmoid Kernel.

---

# 25. Radial Basis Function (RBF / Gaussian) Kernel

## 25.1 Definition

The **Radial Basis Function (RBF) Kernel**, also called the Gaussian Kernel, is a nonlinear kernel used in SVM to model complex relationships between data points.

It measures similarity based on the distance between two observations.

Nearby observations have higher similarity, while distant observations have lower similarity.

## 25.2 Mathematical Formula

\[
K(x_i,x_j)=\exp(-\gamma||x_i-x_j||^2)
\]

Where:

- xᵢ and xⱼ = Two input observations.
- ||xᵢ - xⱼ||² = Squared Euclidean distance.
- γ = Kernel coefficient.
- exp = Exponential function.

## 25.3 Role of Gamma (γ)

Gamma controls how far the influence of an individual training observation extends.

### High Gamma

- Each observation has a smaller region of influence.
- The model focuses more on nearby observations.
- Decision boundaries can become more complex.
- Overfitting risk may increase.

### Low Gamma

- Each observation has a wider region of influence.
- The model produces smoother decision boundaries.
- Very low values may fail to capture important patterns.

## 25.4 Characteristics

1. Supports nonlinear classification.
2. Measures similarity using distance.
3. Commonly used for complex decision boundaries.
4. Can model circular and curved class patterns.
5. Requires parameter tuning.

## 25.5 Advantages

- Flexible nonlinear classification.
- Works well for many complex datasets.
- Does not require manually creating nonlinear features.
- Can model complicated decision boundaries.

## 25.6 Limitations

- Requires gamma and C parameter tuning.
- Can be computationally expensive for large datasets.
- Sensitive to feature scaling.
- Very high gamma may cause overfitting.

---

# 26. Polynomial Kernel

## 26.1 Definition

The **Polynomial Kernel** allows SVM to model nonlinear relationships by considering polynomial combinations of input features.

It can represent interactions between features and produce curved decision boundaries.

## 26.2 Mathematical Formula

\[
K(x_i,x_j)=(\gamma x_i^Tx_j+r)^d
\]

Where:

- xᵢ and xⱼ = Input observations.
- γ = Kernel coefficient.
- r = Independent constant.
- d = Polynomial degree.

## 26.3 Role of Polynomial Degree

The degree determines the complexity of the polynomial relationship.

| Degree | Effect |
|---|---|
| d = 1 | Linear relationship. |
| d = 2 | Quadratic relationships. |
| d = 3 | Cubic relationships. |
| Higher degree | Can represent more complex polynomial patterns. |

### Example

A degree-2 polynomial can represent quadratic relationships involving squared terms and feature interactions.

For example:

\[
(x_1+x_2)^2=x_1^2+2x_1x_2+x_2^2
\]

This illustrates how polynomial feature combinations can capture relationships that a simple linear model cannot directly represent.

## 26.4 Characteristics

1. Models nonlinear relationships.
2. Captures interactions between features.
3. Supports curved decision boundaries.
4. Complexity increases with polynomial degree.
5. Requires selection of suitable parameters.

## 26.5 Advantages

- Models polynomial relationships.
- Can capture feature interactions.
- Useful when data follows polynomial-like patterns.

## 26.6 Limitations

- High-degree kernels may overfit.
- Requires parameter tuning.
- Can be computationally expensive.
- Performance depends on degree and other kernel parameters.

---

# 27. Sigmoid Kernel

## 27.1 Definition

The **Sigmoid Kernel** is a nonlinear kernel function that uses the hyperbolic tangent function to calculate similarity between observations.

It is mathematically related to the activation function used in certain neural network models.

## 27.2 Mathematical Formula

\[
K(x_i,x_j)=\tanh(\gamma x_i^Tx_j+r)
\]

Where:

- xᵢ and xⱼ = Input observations.
- γ = Kernel coefficient.
- r = Constant term.
- tanh = Hyperbolic tangent function.

## 27.3 Characteristics

1. Uses the hyperbolic tangent function.
2. Can model nonlinear relationships.
3. Produces similarity values in a bounded range.
4. Has a mathematical connection with neural network activation functions.
5. Its usefulness depends on suitable parameter selection.

## 27.4 Advantages

- Supports nonlinear decision boundaries.
- Provides an alternative to RBF and Polynomial kernels.
- Can model certain neural-network-like relationships.

## 27.5 Limitations

- May not satisfy the mathematical conditions of a valid positive-semidefinite kernel for every parameter choice.
- Sensitive to parameter selection.
- Less commonly used than RBF kernels in many practical SVM applications.
- May perform poorly for unsuitable datasets.

---

# 28. Comparison of SVM Kernel Functions

| Kernel | Formula | Main Characteristic | Suitable Situation |
|---|---|---|---|
| Linear | \(K(x_i,x_j)=x_i^Tx_j\) | Linear separation | Approximately linearly separable data |
| RBF / Gaussian | \(e^{-\gamma||x_i-x_j||^2}\) | Distance-based nonlinear similarity | Complex nonlinear patterns |
| Polynomial | \((\gamma x_i^Tx_j+r)^d\) | Polynomial feature relationships | Polynomial-like patterns |
| Sigmoid | \(\tanh(\gamma x_i^Tx_j+r)\) | Hyperbolic tangent relationship | Certain neural-network-like patterns |

## 28.1 Linear vs Nonlinear SVM

| Linear SVM | Nonlinear SVM |
|---|---|
| Uses a linear decision boundary in the original feature space. | Can produce curved boundaries in the original feature space. |
| Uses a linear decision function. | Uses nonlinear kernels such as RBF and Polynomial. |
| Suitable for approximately linearly separable data. | Suitable for complex patterns. |
| Often computationally simpler. | May require more computation and parameter tuning. |
| Easier to interpret. | Can be harder to interpret. |

---

# 29. KNN vs SVM

| Comparison | KNN | SVM |
|---|---|---|
| Full Form | K-Nearest Neighbors | Support Vector Machine |
| Learning Type | Supervised | Supervised |
| Main Principle | Classifies using nearest neighbours. | Finds a maximum-margin decision boundary. |
| Training | Lazy learning; stores training data. | Learns model parameters during training. |
| Prediction | Uses distance and voting. | Uses a learned decision function. |
| Decision Boundary | Can be nonlinear. | Linear or nonlinear using kernels. |
| Feature Scaling | Important. | Generally important. |
| Large Datasets | Prediction may be expensive. | Training may be expensive depending on the kernel and implementation. |
| Parameters | K and distance metric. | C, kernel and kernel-specific parameters. |
| Applications | Pattern recognition and similarity classification. | Text classification, image recognition and pattern classification. |

---

# 30. Important Formula Sheet

| Concept | Formula |
|---|---|
| Linear Decision Function | \(f(X)=w^TX+b\) |
| Linear Decision Boundary | \(w^TX+b=0\) |
| Accuracy | \(\frac{TP+TN}{TP+TN+FP+FN}\) |
| Precision | \(\frac{TP}{TP+FP}\) |
| Recall | \(\frac{TP}{TP+FN}\) |
| F1-Score | \(2\times\frac{Precision\times Recall}{Precision+Recall}\) |
| OvO Classifiers | \(\frac{C(C-1)}{2}\) |
| OvA Classifiers | \(C\) |
| Macro Metric | \(\frac{\sum Metric_i}{C}\) |
| Weighted Metric | \(\frac{\sum(Metric_i\times Support_i)}{\sum Support_i}\) |
| Euclidean Distance | \(\sqrt{\sum(x_i-y_i)^2}\) |
| Manhattan Distance | \(\sum|x_i-y_i|\) |
| SVM Margin | \(\frac{2}{||w||}\) |
| RBF Kernel | \(\exp(-\gamma||x_i-x_j||^2)\) |
| Polynomial Kernel | \((\gamma x_i^Tx_j+r)^d\) |
| Sigmoid Kernel | \(\tanh(\gamma x_i^Tx_j+r)\) |

---

# 31. Overall Summary

| Topic | Main Concept |
|---|---|
| Classification | Predicts categorical class labels. |
| Binary Classification | Predicts one of two classes. |
| Multiclass Classification | Predicts one of three or more classes. |
| Balanced Classification | Classes have approximately equal samples. |
| Imbalanced Classification | Classes have unequal samples. |
| Linear Classification | Uses a linear decision function. |
| Decision Boundary | Separates predicted classes. |
| Confusion Matrix | Compares actual and predicted labels. |
| Accuracy | Measures overall correctness. |
| Precision | Measures correctness of positive predictions. |
| Recall | Measures identification of actual positives. |
| F1-Score | Balances precision and recall. |
| OvO | Trains a classifier for every pair of classes. |
| OvA | Trains one classifier for each class against the rest. |
| Multiclass Confusion Matrix | Evaluates predictions across multiple classes. |
| Per-Class Precision | Measures precision separately for each class. |
| Per-Class Recall | Measures recall separately for each class. |
| Macro Averaging | Gives equal importance to every class. |
| Micro Averaging | Combines results across all classes. |
| Weighted Averaging | Weights class metrics by class support. |
| KNN | Classifies using the nearest observations. |
| Linear SVM | Uses a maximum-margin linear boundary. |
| Soft Margin SVM | Allows margin violations. |
| RBF Kernel | Models nonlinear patterns using distance-based similarity. |
| Polynomial Kernel | Models polynomial relationships. |
| Sigmoid Kernel | Uses the hyperbolic tangent function. |

## 31.1 Important Points to Remember

1. Classification is a supervised learning technique.
2. Binary classification contains exactly two classes.
3. Multiclass classification contains three or more mutually exclusive classes.
4. Multilabel classification allows multiple labels for one observation.
5. Imbalanced datasets may produce misleading accuracy.
6. Oversampling and undersampling are techniques for handling class imbalance.
7. A linear classifier uses a linear decision function.
8. A decision boundary separates different classes.
9. A confusion matrix compares actual and predicted values.
10. Precision focuses on false positives.
11. Recall focuses on false negatives.
12. F1-Score combines precision and recall.
13. OvO creates C(C-1)/2 classifiers.
14. OvA creates C classifiers.
15. A multiclass confusion matrix has C rows and C columns.
16. Macro averaging gives equal importance to classes.
17. Micro averaging combines total prediction counts.
18. Weighted averaging considers class support.
19. KNN predicts using the majority class among its nearest neighbours.
20. Feature scaling is important in KNN because it uses distance calculations.
21. SVM finds a maximum-margin decision boundary.
22. Support vectors influence the SVM decision boundary.
23. Soft Margin SVM allows some margin violations.
24. The C parameter controls the trade-off between margin size and training errors.
25. Kernel functions help SVM model nonlinear relationships.
26. RBF, Polynomial and Sigmoid are common nonlinear kernels.

## 31.2 Quick Revision: Important Differences

| Concepts | Main Difference |
|---|---|
| Classification vs Regression | Categorical output vs Continuous numerical output |
| Binary vs Multiclass | Two classes vs Three or more classes |
| Balanced vs Imbalanced | Approximately equal class samples vs Unequal class samples |
| Precision vs Recall | Correctness of predicted positives vs Identification of actual positives |
| OvO vs OvA | Every pair of classes vs One class against all others |
| Macro vs Micro | Equal class importance vs Equal observation importance |
| Micro vs Weighted | Combined prediction counts vs Class-support-weighted average |
| KNN vs SVM | Neighbour-based voting vs Maximum-margin classification |
| Hard Margin vs Soft Margin | Perfect separation required vs Margin violations allowed |
| Linear vs Nonlinear SVM | Linear boundary vs Nonlinear boundary using kernels |
| RBF vs Polynomial Kernel | Distance-based similarity vs Polynomial feature relationships |
