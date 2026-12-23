
# Introduction to Classification in Machine Learning

## 1. Introduction to Classification

Classification is a supervised Machine Learning technique used to predict the category or class label of a given input based on previously learned data.

In classification, the model is trained using a labelled dataset containing input features and their corresponding class labels. After training, it predicts the class of new, unseen data.

Unlike regression, which predicts continuous numerical values, classification predicts discrete categories.

**Examples:**
- Email classification: Spam or Not Spam.
- Student performance: Pass or Fail.
- Banking: Fraudulent or Genuine.
- Image recognition: Cat, Dog or Bird.
- Customer analysis: Low, Medium or High Risk.

### 1.1 Basic Terminology in Classification

- **Class:** A category or group into which data is classified.
- **Label:** The actual category assigned to a training example.
- **Feature:** An input variable used by the classification model.
- **Training Dataset:** Labelled data used to train the model.
- **Testing Dataset:** Data used to evaluate the trained model.
- **Classifier:** A Machine Learning algorithm that learns patterns and predicts class labels.
- **Prediction:** The class assigned by the trained model to new data.

### 1.2 Working of Classification

Classification generally follows these steps:

1. **Data Collection:** Collect a dataset containing input features and class labels.
2. **Data Preprocessing:** Handle missing values, duplicate records and inconsistent data.
3. **Feature Selection:** Select relevant input features for classification.
4. **Data Splitting:** Divide the dataset into training and testing sets.
5. **Model Training:** Train a classification algorithm using labelled training data.
6. **Prediction:** Use the trained model to predict class labels for new data.
7. **Model Evaluation:** Measure performance using suitable classification metrics.

**Example: Email Spam Classification**

| Email Content Features | Actual Class |
|---|---|
| Contains suspicious links | Spam |
| Contains promotional offers | Spam |
| Contains normal work-related messages | Not Spam |
| Contains personal communication | Not Spam |

The model learns patterns from these examples and uses them to classify new emails.

---

## 2. Need for Classification

Classification is required when the objective is to assign data to predefined categories or classes. It helps organizations and applications make automated decisions based on patterns learned from historical data.

### 2.1 Importance of Classification

1. **Automated Decision Making:** Classification automates decisions such as approving or rejecting applications.
2. **Pattern Recognition:** It identifies patterns in data and assigns appropriate categories.
3. **Fraud Detection:** It helps identify suspicious financial transactions.
4. **Medical Assistance:** It can classify medical images or test-related data into predefined categories to support medical analysis.
5. **Email Filtering:** It separates spam emails from legitimate emails.
6. **Customer Segmentation:** It helps classify customers into groups based on their characteristics.
7. **Image Recognition:** It identifies objects and categories in images.
8. **Risk Prediction:** It helps classify applications or transactions into different risk categories.

### 2.2 Real-World Applications of Classification

| Application | Classification Categories |
|---|---|
| Email Filtering | Spam / Not Spam |
| Medical Analysis | Disease / No Disease |
| Banking | Fraudulent / Genuine |
| Education | Pass / Fail |
| Image Recognition | Cat / Dog / Bird |
| Customer Analysis | Low / Medium / High Risk |
| Sentiment Analysis | Positive / Negative / Neutral |
| Weather Prediction | Rainy / Sunny / Cloudy |

### 2.3 Classification vs Regression

Both classification and regression are supervised Machine Learning techniques, but they solve different types of prediction problems.

| Feature | Classification | Regression |
|---|---|---|
| Purpose | Predicts categories | Predicts numerical values |
| Output | Discrete class labels | Continuous values |
| Example | Spam or Not Spam | House price prediction |
| Algorithms | Logistic Regression, Decision Tree, SVM | Linear Regression, Ridge, Lasso |
| Evaluation | Accuracy, Precision, Recall, F1-score | MSE, MAE, RMSE, R-squared |

**Key Difference:** Classification predicts which category an observation belongs to, whereas regression predicts a numerical quantity.

---

## 3. Types of Classification

Classification problems are commonly divided into two main types based on the number of possible output classes:

1. Binary Classification
2. Multiclass Classification

### 3.1 Binary Classification

Binary Classification is a type of classification problem in which the model predicts one of exactly two possible classes.

Each input belongs to one of two mutually exclusive categories.

**Examples:**
- Spam or Not Spam
- Pass or Fail
- Fraudulent or Genuine
- Disease or No Disease
- Approved or Rejected

**Working:**

1. Collect labelled data containing two possible classes.
2. Preprocess the dataset and select relevant features.
3. Train a classification model using the labelled data.
4. The model learns patterns that distinguish the two classes.
5. Predict one of the two classes for new input data.
6. Evaluate the model using suitable classification metrics.

**Example:**

A bank wants to identify whether a transaction is fraudulent.

| Transaction ID | Amount | Location Change | Class |
|---|---:|---|---|
| T101 | 500 | No | Genuine |
| T102 | 50000 | Yes | Fraud |
| T103 | 1200 | No | Genuine |
| T104 | 75000 | Yes | Fraud |

The trained model learns from these examples and predicts whether a new transaction is fraudulent or genuine.

**Common Binary Classification Algorithms:**
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Naive Bayes

**Advantages:**
- Simple to understand and implement.
- Suitable for yes/no decision problems.
- Can be evaluated using several performance metrics.

**Limitations:**
- Limited to two output classes in its basic form.
- Imbalanced datasets may produce misleading accuracy.
- Incorrect predictions can have serious consequences in high-risk applications.

### 3.2 Multiclass Classification

Multiclass Classification is a type of classification problem in which the model predicts one class from three or more possible classes.

Each input is assigned to one of the available categories.

**Examples:**
- Classifying fruits as Apple, Banana or Orange.
- Identifying handwritten digits from 0 to 9.
- Classifying news articles as Sports, Politics, Business or Technology.
- Identifying animals as Cat, Dog, Bird or Horse.

**Working:**

1. Collect a labelled dataset containing three or more classes.
2. Preprocess the data and select relevant features.
3. Train a classification algorithm using all available classes.
4. The model learns the patterns associated with each class.
5. Predict the most suitable class for new input data.
6. Evaluate the model using multiclass evaluation metrics.

**Example: Fruit Classification**

| Fruit Features | Predicted Class |
|---|---|
| Red colour, round shape | Apple |
| Yellow colour, elongated shape | Banana |
| Orange colour, round shape | Orange |
| Green colour, round shape | Apple |

The model learns the relationship between fruit features and their corresponding categories.

**Common Multiclass Classification Algorithms:**
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Support Vector Machine (SVM) with suitable multiclass handling
- Logistic Regression with multinomial classification

**Advantages:**
- Handles problems involving multiple categories.
- Useful for image, text and object classification.
- Supports automated categorization of complex data.

**Limitations:**
- More complex than binary classification.
- Requires sufficient training examples for each class.
- Some algorithms require additional strategies to handle multiple classes.

---

## 4. Binary vs Multiclass Classification

Binary and Multiclass Classification are two important types of supervised classification. The main difference is the number of possible output categories.

### 4.1 Comparison

| Feature | Binary Classification | Multiclass Classification |
|---|---|---|
| Number of classes | Exactly 2 | 3 or more |
| Output | One of two categories | One of multiple categories |
| Complexity | Generally simpler | Generally more complex |
| Example | Pass / Fail | Grade A / B / C / D |
| Decision | Between two classes | Among multiple classes |
| Evaluation | Binary confusion matrix and metrics | Multiclass confusion matrix and metrics |
| Algorithms | Logistic Regression, SVM, Naive Bayes | Decision Tree, Random Forest, Multinomial Logistic Regression |

### 4.2 Example Comparison

**Binary Classification:**

A system predicts whether a student passes or fails.

Possible outputs:
- Pass
- Fail

**Multiclass Classification:**

A system predicts the grade obtained by a student.

Possible outputs:
- Grade A
- Grade B
- Grade C
- Grade D

### 4.3 Key Difference

Binary Classification is suitable when a problem has only two possible output categories. Multiclass Classification is suitable when a problem involves three or more possible categories.

Both techniques learn from labelled data and predict the most appropriate class for unseen observations.

---

## 5. Balanced and Imbalanced Classification Problems

Classification datasets can also be categorized based on how the observations are distributed among different classes.

The distribution of classes is important because it can affect how well a classification model learns and predicts.

### 5.1 Balanced Classification Problem

A Balanced Classification Problem occurs when the number of observations in each class is approximately equal.

In a balanced dataset, all classes have a similar number of training examples.

**Example:**

Consider a dataset containing 1,000 customer records.

| Class | Number of Records | Percentage |
|---|---:|---:|
| Purchased | 500 | 50% |
| Not Purchased | 500 | 50% |
| Total | 1,000 | 100% |

Both classes contain the same number of observations. Therefore, the dataset is balanced.

**Characteristics:**
- Classes have approximately equal representation.
- The model receives sufficient examples from each class.
- Accuracy can be a useful evaluation metric, along with other metrics.
- Training is generally less affected by class distribution.

**Advantages:**
- Reduces the risk of ignoring a minority class during training.
- Makes class-wise performance comparisons easier.
- Provides relatively equal representation of different categories.

**Limitations:**
- A balanced dataset does not guarantee high model accuracy.
- Other problems, such as noisy data and irrelevant features, can still affect performance.

### 5.2 Imbalanced Classification Problem

An Imbalanced Classification Problem occurs when one class contains significantly more observations than another class.

The class with more observations is called the majority class, while the class with fewer observations is called the minority class.

**Example:**

Consider a banking dataset containing 1,000 transactions.

| Class | Number of Records | Percentage |
|---|---:|---:|
| Genuine Transactions | 950 | 95% |
| Fraudulent Transactions | 50 | 5% |
| Total | 1,000 | 100% |

In this dataset, genuine transactions form the majority class, while fraudulent transactions form the minority class.

**Characteristics:**
- One class has significantly more observations than another.
- The model may become biased toward the majority class.
- Minority-class predictions may be poor.
- Accuracy alone may give a misleading picture of performance.

**Example of the Accuracy Problem:**

Suppose a fraud detection model predicts every transaction as genuine.

For a dataset containing 950 genuine and 50 fraudulent transactions:

\[
Accuracy = \frac{950}{1000}\times100 = 95\%
\]

Although the model achieves 95% accuracy, it fails to identify every fraudulent transaction.

This shows why accuracy alone is not sufficient for evaluating imbalanced classification problems.

### 5.3 Techniques to Handle Imbalanced Classification

Several techniques can be used to improve classification performance when classes are imbalanced.

**1. Oversampling**

Oversampling increases the number of minority-class examples in the training dataset.

It can be performed by duplicating existing minority-class observations or generating synthetic observations.

**Example:**

Increasing the number of fraudulent transaction records from 50 to 500.

**Advantages:**
- Improves minority-class representation.
- Helps the model learn patterns from the minority class.

**Limitations:**
- Simple duplication may cause overfitting.
- Synthetic data must be generated carefully.

**2. Undersampling**

Undersampling reduces the number of majority-class observations to make the class distribution more balanced.

**Example:**

Reducing genuine transaction records from 950 to 500 while keeping 50 fraudulent records.

**Advantages:**
- Reduces dataset size.
- Can decrease training time.
- Improves the relative representation of minority classes.

**Limitations:**
- Useful information may be lost.
- Removing too many majority-class examples can reduce model performance.

**3. SMOTE (Synthetic Minority Over-sampling Technique)**

SMOTE is an oversampling technique that generates synthetic minority-class examples using existing minority-class observations and their nearest neighbours.

Instead of simply copying existing examples, it creates new synthetic observations.

**Working:**
1. Select a minority-class observation.
2. Identify its nearest minority-class neighbours.
3. Select one of the neighbours.
4. Generate a new observation between the selected points.
5. Repeat until the desired class distribution is achieved.

**Advantages:**
- Creates new synthetic observations.
- Reduces dependence on simple duplication.
- Can improve minority-class learning.

**Limitations:**
- May generate overlapping or unrealistic observations.
- Can increase noise when minority classes are not well separated.

**4. Class Weighting**

Class weighting assigns higher importance or penalty to errors involving minority-class observations during model training.

This encourages the model to pay more attention to underrepresented classes.

**Advantages:**
- Does not require generating additional observations.
- Can improve minority-class prediction.
- Supported by many classification algorithms.

**Limitations:**
- Requires suitable selection of class weights.
- Excessive weighting can increase false positives.

### 5.4 Balanced vs Imbalanced Classification

| Feature | Balanced Classification | Imbalanced Classification |
|---|---|---|
| Class distribution | Approximately equal | Unequal |
| Data representation | Similar number of examples per class | Majority and minority classes |
| Model behaviour | Less affected by class frequency | May favour majority class |
| Accuracy | Often useful | Can be misleading |
| Common techniques | Standard training | Oversampling, undersampling, SMOTE, class weighting |
| Example | 500 positive and 500 negative | 950 genuine and 50 fraudulent |

### 5.5 Evaluation Metrics for Imbalanced Classification

For imbalanced datasets, evaluation should consider how well the model identifies each class rather than relying only on overall accuracy.

Important metrics include:

- **Precision:** Measures how many observations predicted as positive are actually positive.
- **Recall:** Measures how many actual positive observations are correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Shows correct and incorrect predictions for each class.
- **Balanced Accuracy:** Calculates the average recall across classes, giving each class equal importance.

These metrics help identify whether a model is performing well on both majority and minority classes.

---

## 6. Summary

Classification is a supervised Machine Learning technique used to predict discrete categories or class labels. It is widely used in applications such as spam detection, fraud identification, image recognition and medical data analysis.

The two main types of classification are Binary Classification and Multiclass Classification. Binary Classification predicts one of two possible classes, whereas Multiclass Classification predicts one of three or more classes.

Classification datasets can also be balanced or imbalanced depending on the distribution of observations among classes. Imbalanced datasets require special handling techniques such as oversampling, undersampling, SMOTE and class weighting.


7. Binary Classification

Binary Classification is a type of supervised learning in which a machine learning model classifies input data into one of two possible classes or categories.

The two classes are generally represented using labels such as:

0 and 1

Yes and No

True and False

Positive and Negative

A binary classification model learns patterns from labelled training data and uses those patterns to predict the class of new, unseen data.

7.1 Examples of Binary Classification

Binary classification is used in many real-world applications:

Application

Class 0

Class 1

Email filtering

Not Spam

Spam

Medical diagnosis

Healthy

Disease

Banking

Genuine Transaction

Fraudulent Transaction

Customer prediction

Will Not Leave

Will Leave

Loan approval

Rejected

Approved

Image recognition

No Cat

Cat

For example, an email classification system analyses the content and characteristics of an incoming email and predicts whether it belongs to the Spam or Not Spam category.

7.2 Working of Binary Classification

A binary classification model generally works through the following steps:

Data Collection: Collect labelled data containing input features and their corresponding class labels.

Data Preprocessing: Handle missing values, remove inconsistencies, encode categorical variables, and scale features when required.

Feature Selection: Identify useful features that help distinguish between the two classes.

Model Training: Train the classification algorithm using labelled training data.

Prediction: Use the trained model to predict the class of new input data.

Evaluation: Measure model performance using metrics such as accuracy, precision, recall, and F1-score.

Example:

Consider a model that predicts whether a student will pass or fail based on study hours.

Study Hours

Result

1

Fail

2

Fail

4

Pass

5

Pass

6

Pass

The model learns the relationship between study hours and the result. For a new student who studies for 4.5 hours, it predicts either Pass or Fail based on the learned patterns.

8. Linear Classification Model

A Linear Classification Model is a supervised machine learning model that uses a linear equation to separate data points belonging to different classes.

It creates a linear decision boundary to distinguish between two or more categories.

In binary classification, the model calculates a weighted combination of input features and uses it to determine the predicted class.

8.1 Mathematical Representation

The general linear classification function is:

z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b

Where:

x₁, x₂, ..., xₙ: Input features.

w₁, w₂, ..., wₙ: Weights assigned to the input features.

b: Bias or intercept.

z: Linear score calculated by the model.

The model uses this score to determine the predicted class.

For binary classification, a threshold-based decision rule can be written as:

If z ≥ 0, predict Class 1.

If z < 0, predict Class 0.

The exact threshold depends on the model and its decision function.

8.2 Sigmoid Function in Logistic Regression

Logistic Regression is a commonly used linear classification algorithm for binary classification.

It applies the sigmoid function to convert the linear score into a probability between 0 and 1.

Sigmoid Function:

P(Y = 1 | X) = 1 / (1 + e⁻ᶻ)

Where:

P(Y = 1 | X): Probability that the input belongs to Class 1.

e: Mathematical constant approximately equal to 2.718.

z: Linear combination of input features.

The predicted probability is compared with a classification threshold, commonly 0.5.

If probability ≥ 0.5, predict Class 1.

If probability < 0.5, predict Class 0.

Example:

Suppose a model predicts the probability that an email is spam as 0.85.

Since 0.85 is greater than 0.5, the model classifies the email as Spam.

If the predicted probability is 0.20, the email is classified as Not Spam.

The threshold can be adjusted depending on the application and the cost of different types of prediction errors.

8.3 Characteristics of Linear Classification Models

Linear Relationship: Uses a linear combination of input features to make predictions.

Decision Boundary: Separates different classes using a line, plane, or hyperplane.

Feature Weights: Assigns weights to input features based on their contribution to the prediction.

Computational Efficiency: Linear models are generally faster to train and predict with than many complex models.

Interpretability: Models such as Logistic Regression provide coefficients that help understand feature influence.

Binary Prediction: Commonly used to distinguish between two classes.

8.4 Advantages of Linear Classification

Easy to understand and implement.

Computationally efficient.

Works well when classes are approximately linearly separable.

Suitable for high-dimensional datasets.

Logistic Regression provides probability estimates.

Useful as a baseline model for classification problems.

8.5 Limitations of Linear Classification

May not perform well when the relationship between features and classes is highly nonlinear.

Performance can be affected by irrelevant or highly correlated features.

Complex patterns may require feature transformations or nonlinear models.

The quality of predictions depends on the training data and feature selection.

9. Decision Boundary

A Decision Boundary is a line, curve, or surface that separates different classes in a classification problem.

It represents the region where a classification model changes its prediction from one class to another.

In binary classification, the decision boundary separates Class 0 from Class 1.

9.1 Mathematical Representation of Decision Boundary

For a linear classification model, the decision boundary is represented by:

w₁x₁ + w₂x₂ + b = 0

Where:

x₁ and x₂ are input features.

w₁ and w₂ are feature weights.

b is the bias or intercept.

The equation represents the points where the model is exactly at its classification boundary.

For two input features, the decision boundary is a straight line.

For three input features, it becomes a plane.

For higher-dimensional data, it is called a hyperplane.

9.2 Types of Decision Boundaries

1. Linear Decision Boundary

A linear decision boundary separates classes using a straight line in two-dimensional space or a hyperplane in higher-dimensional space.

Example: Separating students into Pass and Fail categories based on study hours and attendance when the classes can be separated approximately by a straight line.

2. Nonlinear Decision Boundary

A nonlinear decision boundary separates classes using a curved or more complex boundary.

It is useful when the data cannot be separated effectively using a straight line.

Examples of algorithms that can create nonlinear decision boundaries include:

Decision Trees

Kernel Support Vector Machines

Neural Networks

9.3 Working of a Decision Boundary

The model receives input features from the dataset.

It calculates a score or probability for each input.

The model compares the score with its decision threshold.

Inputs on one side of the boundary are assigned to Class 0.

Inputs on the other side are assigned to Class 1.

Points exactly on the boundary represent the model's classification threshold.

9.4 Example of a Decision Boundary

Consider a dataset containing students' study hours and attendance percentages.

The model uses these two features to classify students as Pass or Fail.

Students located on one side of the boundary may be classified as Pass.

Students located on the other side may be classified as Fail.

A new student's study hours and attendance are evaluated to determine which side of the boundary they belong to.

9.5 Importance of Decision Boundaries

Helps understand how a classification model separates different classes.

Provides a visual representation of classification behaviour.

Helps identify overlapping regions between classes.

Makes it easier to compare different classification algorithms.

Helps understand how changes in model parameters affect predictions.

10. Performance Evaluation in Classification

Performance Evaluation is the process of measuring how effectively a classification model predicts the correct class labels.

After training a model, it is important to evaluate its predictions using appropriate performance metrics.

A model may achieve high accuracy but still perform poorly on a particular class. Therefore, multiple evaluation metrics are used to understand its performance more effectively.

The major performance evaluation techniques include:

Confusion Matrix

Accuracy

Precision

Recall

F1-Score

11. Confusion Matrix

A Confusion Matrix is a table used to evaluate the performance of a classification model by comparing actual class labels with predicted class labels.

It shows the number of correct and incorrect predictions made by the model.

For binary classification, the confusion matrix contains four important values:

True Positive (TP)

True Negative (TN)

False Positive (FP)

False Negative (FN)

11.1 Structure of Confusion Matrix

Actual / Predicted

Predicted Positive

Predicted Negative

Actual Positive

True Positive (TP)

False Negative (FN)

Actual Negative

False Positive (FP)

True Negative (TN)

11.2 Components of Confusion Matrix

1. True Positive (TP)

True Positive represents the number of positive cases correctly predicted as positive.

Example: An email that is actually Spam and is correctly classified as Spam.

2. True Negative (TN)

True Negative represents the number of negative cases correctly predicted as negative.

Example: An email that is actually Not Spam and is correctly classified as Not Spam.

3. False Positive (FP)

False Positive represents the number of negative cases incorrectly predicted as positive.

It is also called a Type I Error.

Example: A genuine email is incorrectly classified as Spam.

4. False Negative (FN)

False Negative represents the number of positive cases incorrectly predicted as negative.

It is also called a Type II Error.

Example: A Spam email is incorrectly classified as Not Spam.

11.3 Example of Confusion Matrix

Consider a binary classification model used to detect fraudulent transactions.

Suppose the model evaluates 100 transactions and produces the following results:

Actual / Predicted

Fraud

Not Fraud

Actual Fraud

40 (TP)

10 (FN)

Actual Not Fraud

5 (FP)

45 (TN)

From the confusion matrix:

True Positive = 40

True Negative = 45

False Positive = 5

False Negative = 10

Total Predictions = 100

Correct predictions = TP + TN

= 40 + 45 = 85

Incorrect predictions = FP + FN

= 5 + 10 = 15

11.4 Importance of Confusion Matrix

Shows correct and incorrect predictions separately.

Helps identify the types of classification errors.

Provides the basic values required to calculate other evaluation metrics.

Helps compare classification models.

Useful for evaluating imbalanced datasets.

Helps determine whether a model produces too many false positives or false negatives.

12. Accuracy

Accuracy is a classification evaluation metric that measures the proportion of correctly predicted observations out of the total number of observations.

It indicates how often a classification model makes correct predictions.

12.1 Formula of Accuracy

Accuracy = (TP + TN) / (TP + TN + FP + FN)

Where:

TP = True Positive

TN = True Negative

FP = False Positive

FN = False Negative

To express accuracy as a percentage:

Accuracy (%) = [(TP + TN) / Total Predictions] × 100

12.2 Example of Accuracy Calculation

Using the previous confusion matrix:

TP = 40

TN = 45

FP = 5

FN = 10

Accuracy = (TP + TN) / (TP + TN + FP + FN)

Accuracy = (40 + 45) / (40 + 45 + 5 + 10)

Accuracy = 85 / 100

Accuracy = 0.85 × 100

Accuracy = 85%

This means the model correctly classified 85% of the total transactions.

12.3 Advantages of Accuracy

Easy to understand and calculate.

Provides an overall measure of model performance.

Useful when classes are reasonably balanced.

Helps compare different classification models.

12.4 Limitations of Accuracy

Can be misleading for imbalanced datasets.

Does not separately measure false positives and false negatives.

Does not indicate how well the model identifies a particular class.

A model may achieve high accuracy by predicting only the majority class.

Example:

Suppose a dataset contains 950 genuine transactions and only 50 fraudulent transactions.

A model that predicts every transaction as genuine will achieve 95% accuracy, even though it fails to detect every fraudulent transaction.

Therefore, accuracy should not be used alone when evaluating imbalanced classification problems.

13. Precision

Precision measures the proportion of correctly predicted positive observations among all observations predicted as positive.

It answers the question:

Out of all the cases predicted as positive, how many were actually positive?

Precision is especially important when False Positives are costly.

13.1 Formula of Precision

Precision = TP / (TP + FP)

Where:

TP = True Positive

FP = False Positive

13.2 Example of Precision Calculation

Using the previous confusion matrix:

TP = 40

FP = 5

Precision = TP / (TP + FP)

Precision = 40 / (40 + 5)

Precision = 40 / 45

Precision = 0.8889 × 100

Precision = 88.89%

This means that out of all transactions predicted as fraudulent, approximately 88.89% were actually fraudulent.

13.3 Importance of Precision

Precision is important in situations where false positive predictions should be minimized.

Examples:

Email filtering: Avoid classifying genuine emails as Spam.

Fraud detection: Avoid incorrectly flagging genuine transactions.

Medical testing: Reduce unnecessary follow-up procedures caused by false alarms.

13.4 Advantages of Precision

Measures the reliability of positive predictions.

Useful when false positives are expensive.

Helps evaluate the quality of positive classifications.

More informative than accuracy in some imbalanced datasets.

13.5 Limitations of Precision

Does not consider False Negatives.

High precision does not necessarily mean that the model identifies most positive cases.

Should often be considered together with Recall.

14. Recall

Recall measures the proportion of actual positive observations that are correctly identified by the classification model.

It answers the question:

Out of all the actual positive cases, how many did the model correctly identify?

Recall is also known as Sensitivity or True Positive Rate.

Recall is especially important when missing a positive case is costly.

14.1 Formula of Recall

Recall = TP / (TP + FN)

Where:

TP = True Positive

FN = False Negative

14.2 Example of Recall Calculation

Using the previous confusion matrix:

TP = 40

FN = 10

Recall = TP / (TP + FN)

Recall = 40 / (40 + 10)

Recall = 40 / 50

Recall = 0.80 × 100

Recall = 80%

This means the model correctly identifies 80% of all actual fraudulent transactions.

14.3 Importance of Recall

Recall is important when False Negatives must be minimized.

Examples:

Medical diagnosis: Identify as many actual disease cases as possible.

Fraud detection: Detect as many fraudulent transactions as possible.

Cybersecurity: Identify as many genuine security threats as possible.

Defect detection: Detect as many defective products as possible.

14.4 Advantages of Recall

Measures the model's ability to identify positive cases.

Useful when missing a positive case has serious consequences.

Important for imbalanced datasets.

Helps evaluate detection-based classification systems.

14.5 Limitations of Recall

Does not consider False Positives.

A model can achieve high recall by predicting many observations as positive.

High recall may result in more false alarms.

Should be considered together with Precision.

15. F1-Score

F1-Score is an evaluation metric that combines Precision and Recall into a single value.

It is calculated using the harmonic mean of Precision and Recall.

F1-Score is particularly useful when a balance between false positives and false negatives is required.

15.1 Formula of F1-Score

F1-Score = 2 × (Precision × Recall) / (Precision + Recall)

Where:

Precision measures the correctness of positive predictions.

Recall measures the ability to identify actual positive cases.

An equivalent formula using confusion matrix values is:

F1-Score = 2TP / (2TP + FP + FN)

15.2 Example of F1-Score Calculation

Using the previous confusion matrix:

TP = 40

FP = 5

FN = 10

Precision = 88.89% = 0.8889

Recall = 80% = 0.80

F1-Score = 2 × (Precision × Recall) / (Precision + Recall)

F1-Score = 2 × (0.8889 × 0.80) / (0.8889 + 0.80)

F1-Score ≈ 0.8421

F1-Score ≈ 84.21%

This indicates the model achieves a combined Precision and Recall score of approximately 84.21%.

15.3 Why is the Harmonic Mean Used?

The harmonic mean is used because it penalizes situations where Precision and Recall are significantly different.

For example:

Precision = 90%

Recall = 30%

Although Precision is high, Recall is very low. The F1-Score reflects this imbalance and produces a lower combined score.

Therefore, a high F1-Score generally requires both Precision and Recall to be reasonably high.

15.4 Advantages of F1-Score

Combines Precision and Recall into one metric.

Useful for imbalanced classification problems.

Penalizes large differences between Precision and Recall.

Helps evaluate models where both false positives and false negatives matter.

15.5 Limitations of F1-Score

Does not directly consider True Negatives.

May not be suitable when false positives and false negatives have very different costs.

Does not provide a complete picture of model performance by itself.

The standard F1-Score treats Precision and Recall equally.

16. Comparison of Classification Evaluation Metrics

Different evaluation metrics measure different aspects of a classification model. Selecting the correct metric depends on the application and the cost of prediction errors.

Metric

Formula

Measures

Accuracy

(TP + TN) / (TP + TN + FP + FN)

Overall correctness

Precision

TP / (TP + FP)

Correctness of positive predictions

Recall

TP / (TP + FN)

Identification of actual positive cases

F1-Score

2 × (Precision × Recall) / (Precision + Recall)

Balance between Precision and Recall

16.1 Precision vs Recall

Precision

Recall

Focuses on predicted positive cases.

Focuses on actual positive cases.

Uses TP and FP.

Uses TP and FN.

Helps reduce False Positives.

Helps reduce False Negatives.

Important when false alarms are costly.

Important when missing positive cases is costly.

Example: Spam detection.

Example: Disease detection.

16.2 When to Use Each Metric?

Accuracy: Use when the dataset is reasonably balanced and both classes are important.

Precision: Use when False Positives should be minimized.

Recall: Use when False Negatives should be minimized.

F1-Score: Use when both Precision and Recall are important and a balance is required.

17. Python Implementation of Binary Classification and Performance Evaluation

Python provides libraries such as Scikit-learn to train classification models and evaluate their performance.

The following example uses Logistic Regression to classify the Iris dataset into two classes and evaluates the model using a confusion matrix, Accuracy, Precision, Recall, and F1-Score.

17.1 Required Libraries

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)

17.2 Load and Prepare the Dataset

# Load Iris dataset
iris = load_iris()

# Select only two classes for binary classification
X = iris.data[iris.target != 2, :2]
y = iris.target[iris.target != 2]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

Explanation:

load_iris() loads the Iris flower dataset.

iris.data contains the input features.

iris.target contains the class labels.

iris.target != 2 selects only two classes, making the problem a binary classification task.

:2 selects the first two input features.

train_test_split() divides the dataset into training and testing data.

test_size=0.2 reserves 20% of the data for testing.

random_state=42 makes the split reproducible.

stratify=y maintains the class proportions in both sets.

17.3 Train the Logistic Regression Model

# Create Logistic Regression model
model = LogisticRegression()

# Train the model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

Explanation:

LogisticRegression() creates the classification model.

fit() trains the model using the training dataset.

predict() generates predicted class labels for the testing dataset.

y_pred stores the predicted results.

17.4 Calculate Confusion Matrix

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

Explanation:

confusion_matrix() compares actual and predicted class labels.

It calculates True Positives, True Negatives, False Positives, and False Negatives.

The resulting matrix helps identify correct and incorrect predictions.

17.5 Calculate Performance Metrics

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)

Explanation:

accuracy_score() calculates overall prediction accuracy.

precision_score() calculates the correctness of positive predictions.

recall_score() calculates how many actual positive cases were identified.

f1_score() calculates the harmonic mean of Precision and Recall.

Scikit-learn uses label 1 as the positive class by default for these binary metrics.

17.6 Visualize the Confusion Matrix

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names[:2]
)

display.plot(cmap="Blues")
plt.title("Binary Classification Confusion Matrix")
plt.show()

Explanation:

ConfusionMatrixDisplay() creates a visual representation of the confusion matrix.

display_labels assigns meaningful class names.

plot() displays the matrix.

plt.show() displays the final visualization.

17.7 Expected Output

The program displays:

A confusion matrix comparing actual and predicted classes.

Accuracy of the Logistic Regression model.

Precision of positive predictions.

Recall of actual positive cases.

F1-Score representing the balance between Precision and Recall.

A graphical confusion matrix.

Note: Exact metric values may vary if the dataset, feature selection, model settings, or train-test split changes.

18. Summary

Binary Classification divides data into two possible classes.

Linear Classification uses a weighted combination of input features to separate classes.

Logistic Regression uses the sigmoid function to estimate class probabilities.

A Decision Boundary separates different classes in the feature space.

A Confusion Matrix compares actual and predicted class labels.

Accuracy measures the overall proportion of correct predictions.

Precision measures the correctness of positive predictions.

Recall measures the ability to identify actual positive cases.

F1-Score combines Precision and Recall using their harmonic mean.

Multiple evaluation metrics should be considered to understand classification performance effectively.


19. Multiclass Classification

Multiclass Classification is a type of supervised machine learning in which a model classifies input data into more than two mutually exclusive classes or categories.

Unlike binary classification, which predicts between two classes, multiclass classification handles three or more possible classes.

The model learns patterns from labelled training data and uses those patterns to predict the correct category for new, unseen data.

19.1 Examples of Multiclass Classification

Multiclass classification is used in various real-world applications.

Application

Possible Classes

Fruit Recognition

Apple, Banana, Orange, Mango

Animal Classification

Cat, Dog, Horse, Elephant

Handwritten Digit Recognition

0, 1, 2, 3, 4, 5, 6, 7, 8, 9

Weather Prediction

Sunny, Rainy, Cloudy, Snowy

Medical Diagnosis

Flu, Diabetes, Malaria, Pneumonia

News Classification

Sports, Politics, Technology, Business

Example:

Consider an image classification system that identifies different types of fruits.

The input image is processed by a trained machine learning model. Based on the features learned during training, the model predicts whether the image represents an Apple, Banana, Orange, or Mango.

19.2 Working of Multiclass Classification

Multiclass classification generally follows these steps:

Data Collection: Collect labelled data containing multiple classes.

Data Preprocessing: Handle missing values, remove inconsistencies, encode categorical variables, and scale features when required.

Feature Extraction: Identify useful characteristics that help distinguish between different classes.

Model Training: Train the classification algorithm using labelled training data.

Class Prediction: The trained model calculates scores or probabilities for the possible classes.

Final Classification: Select the class with the highest predicted score or probability.

Performance Evaluation: Evaluate predictions using a multiclass confusion matrix and metrics such as Precision, Recall, and F1-Score.

19.3 Mathematical Representation

For a classification problem containing K classes, a model may calculate a probability for each class.

The predicted class is generally selected using:

Predicted Class = argmax P(Y = k | X)

Where:

K represents the total number of classes.

P(Y = k | X) represents the predicted probability that input X belongs to class k.

argmax selects the class having the highest probability.

Example:

Suppose a model predicts the following probabilities for a fruit image:

Class

Predicted Probability

Apple

0.10

Banana

0.75

Orange

0.10

Mango

0.05

The highest probability is 0.75, which belongs to Banana.

Therefore, the predicted class is Banana.

19.4 Characteristics of Multiclass Classification

Handles three or more classes.

Uses labelled training data.

Predicts one class from multiple possible categories in standard single-label classification.

Can use algorithms such as Decision Trees, Random Forest, K-Nearest Neighbors, and Logistic Regression.

May use strategies such as One-vs-All and One-vs-One.

Requires suitable evaluation methods to measure performance across all classes.

20. One-vs-All and One-vs-One Classification Techniques

One-vs-All and One-vs-One are two important strategies used to solve multiclass classification problems, especially when an algorithm is naturally designed for binary classification.

Both techniques convert a multiclass problem into multiple binary classification problems.

20.1 One-vs-All (OvA)

One-vs-All, also known as One-vs-Rest (OvR), is a multiclass classification strategy in which one binary classifier is trained for each class.

Each classifier separates one particular class from all the remaining classes.

For a dataset containing K classes, the One-vs-All strategy requires K binary classifiers.

Working of One-vs-All:

Identify all the classes in the dataset.

Select one class as the positive class.

Combine all the remaining classes into a single negative class.

Train a binary classifier to distinguish the selected class from all others.

Repeat the process for every class.

During prediction, obtain a score or probability from each classifier.

Select the class with the highest score.

Example:

Consider a fruit classification problem containing three classes:

Apple

Banana

Orange

The One-vs-All strategy creates three binary classifiers.

Classifier

Positive Class

Negative Class

Classifier 1

Apple

Banana + Orange

Classifier 2

Banana

Apple + Orange

Classifier 3

Orange

Apple + Banana

Each classifier learns to recognize one particular fruit against all other fruits.

Prediction Example:

Suppose the classifiers produce these scores for a new fruit image:

Classifier

Score

Apple

0.20

Banana

0.75

Orange

0.35

The highest score is 0.75, corresponding to Banana.

Therefore, the model predicts the fruit as Banana.

Number of Classifiers:

For K classes:

Number of classifiers = K

For example:

3 classes = 3 classifiers

5 classes = 5 classifiers

10 classes = 10 classifiers

Advantages of One-vs-All:

Simple and easy to implement.

Requires fewer classifiers compared with One-vs-One.

Suitable for datasets containing many classes.

Each classifier focuses on identifying one particular class.

Can work with many binary classification algorithms.

Limitations of One-vs-All:

Each classifier must distinguish one class from all remaining classes.

Class imbalance may occur when one class contains fewer observations than all other classes combined.

Scores from different classifiers may not always be directly comparable.

Some classifiers may produce conflicting predictions.

20.2 One-vs-One (OvO)

One-vs-One is a multiclass classification strategy in which a separate binary classifier is trained for every possible pair of classes.

Each classifier learns to distinguish between two classes only.

For K classes, the One-vs-One strategy requires:

Number of Classifiers = K(K - 1) / 2

Working of One-vs-One:

Identify all the classes in the dataset.

Select every possible pair of classes.

Train a separate binary classifier for each pair.

Each classifier learns to distinguish between its selected two classes.

During prediction, all classifiers evaluate the new input.

Each classifier votes for one of its two classes.

The class receiving the highest number of votes is selected as the final prediction.

Example:

Consider the same fruit classification problem containing three classes:

Apple

Banana

Orange

The One-vs-One strategy creates three binary classifiers.

Classifier

Classes Compared

Classifier 1

Apple vs Banana

Classifier 2

Apple vs Orange

Classifier 3

Banana vs Orange

Prediction Example:

Suppose a new fruit image is evaluated by all three classifiers.

Classifier

Predicted Class

Apple vs Banana

Banana

Apple vs Orange

Apple

Banana vs Orange

Banana

The votes are:

Apple = 1 vote

Banana = 2 votes

Orange = 0 votes

Banana receives the highest number of votes.

Therefore, the final prediction is Banana.

Number of Classifiers:

For K classes:

Number of classifiers = K(K - 1) / 2

For example:

3 classes = 3 classifiers

4 classes = 6 classifiers

5 classes = 10 classifiers

10 classes = 45 classifiers

Advantages of One-vs-One:

Each classifier focuses on only two classes.

Useful when individual classes are easier to separate in pairs.

Each classifier may require training data from only its two selected classes.

Commonly used with Support Vector Machines.

Limitations of One-vs-One:

Requires a large number of classifiers as the number of classes increases.

Training and storing many classifiers can increase computational cost.

Prediction requires evaluating multiple classifiers.

Voting ties may require a tie-breaking strategy.

20.3 Difference Between One-vs-All and One-vs-One

One-vs-All (OvA)

One-vs-One (OvO)

Trains one classifier for each class.

Trains one classifier for every pair of classes.

Each classifier separates one class from all others.

Each classifier separates two specific classes.

Requires K classifiers.

Requires K(K - 1) / 2 classifiers.

Uses the highest classifier score for prediction.

Usually uses majority voting.

Each classifier may face class imbalance.

Each classifier uses data from two classes.

Generally requires fewer classifiers.

Requires more classifiers as classes increase.

Suitable when fewer classifiers are preferred.

Useful with algorithms such as SVM that support pairwise classification.

21. Multiclass Confusion Matrix

A Multiclass Confusion Matrix is a table used to evaluate the performance of a classification model containing more than two classes.

It compares actual class labels with predicted class labels and shows the number of correct and incorrect predictions for each class.

Unlike a binary confusion matrix, which contains four main values, a multiclass confusion matrix contains one row and one column for every class.

21.1 Structure of Multiclass Confusion Matrix

Consider a classification problem containing three classes:

Cat

Dog

Horse

The confusion matrix can be represented as:

Actual / Predicted

Cat

Dog

Horse

Cat

40

5

5

Dog

3

42

5

Horse

2

3

45

Explanation:

Rows represent actual class labels.

Columns represent predicted class labels.

Diagonal values represent correct predictions.

Off-diagonal values represent incorrect predictions.

For example:

40 Cats were correctly predicted as Cats.

5 Cats were incorrectly predicted as Dogs.

5 Cats were incorrectly predicted as Horses.

42 Dogs were correctly predicted as Dogs.

45 Horses were correctly predicted as Horses.

21.2 Components of Multiclass Confusion Matrix

In multiclass classification, each class can be evaluated separately by considering it as the positive class and combining all remaining classes into the negative class.

For a particular class:

1. True Positive (TP)

The number of observations belonging to a class that are correctly predicted as that class.

Example: A Cat image correctly classified as Cat.

2. False Positive (FP)

The number of observations from other classes that are incorrectly predicted as the selected class.

Example: A Dog image incorrectly classified as Cat.

3. False Negative (FN)

The number of observations belonging to the selected class that are incorrectly predicted as another class.

Example: A Cat image incorrectly classified as Dog.

4. True Negative (TN)

The number of observations that do not belong to the selected class and are correctly predicted as belonging to other classes.

Example: A Dog or Horse image correctly classified as Dog or Horse instead of Cat.

21.3 Example of Multiclass Confusion Matrix Calculation

Using the previous matrix:

Actual / Predicted

Cat

Dog

Horse

Cat

40

5

5

Dog

3

42

5

Horse

2

3

45

Total observations:

50 + 50 + 50 = 150

Correct predictions:

40 + 42 + 45 = 127

Incorrect predictions:

150 - 127 = 23

Overall Accuracy:

Accuracy = Correct Predictions / Total Predictions

Accuracy = 127 / 150

Accuracy = 84.67%

21.4 Importance of Multiclass Confusion Matrix

Shows the performance of every class separately.

Identifies which classes are frequently confused.

Helps calculate per-class Precision and Recall.

Helps identify weak-performing classes.

Provides a detailed understanding of classification errors.

Supports the evaluation of imbalanced multiclass datasets.

22. Per-Class Precision and Per-Class Recall

In multiclass classification, a model may perform differently for different classes.

For example, a model may correctly identify most Cats but incorrectly classify many Dogs as Horses.

Therefore, evaluating only overall accuracy may hide poor performance on individual classes.

Per-Class Precision and Per-Class Recall measure the performance of a model separately for each class.

22.1 Per-Class Precision

Per-Class Precision measures how many observations predicted as a particular class actually belong to that class.

To calculate Precision for a particular class, that class is treated as positive and all other classes are treated as negative.

Formula:

Precision for Class i = TPᵢ / (TPᵢ + FPᵢ)

Where:

TPᵢ = True Positives for Class i.

FPᵢ = False Positives for Class i.

Example: Precision for Cat

Using the multiclass confusion matrix:

Actual / Predicted

Cat

Dog

Horse

Cat

40

5

5

Dog

3

42

5

Horse

2

3

45

For Cat:

TP = 40

FP = 3 + 2 = 5

Precision = 40 / (40 + 5)

Precision = 40 / 45

Precision for Cat = 88.89%

This means that approximately 88.89% of all observations predicted as Cat were actually Cats.

22.2 Per-Class Recall

Per-Class Recall measures how many actual observations belonging to a particular class are correctly identified by the model.

Formula:

Recall for Class i = TPᵢ / (TPᵢ + FNᵢ)

Where:

TPᵢ = True Positives for Class i.

FNᵢ = False Negatives for Class i.

Example: Recall for Cat

From the confusion matrix:

TP = 40

FN = 5 + 5 = 10

Recall = 40 / (40 + 10)

Recall = 40 / 50

Recall for Cat = 80%

This means that the model correctly identifies 80% of all actual Cat observations.

22.3 Per-Class Precision and Recall for All Classes

Using the same confusion matrix:

Class

TP

FP

FN

Precision

Recall

Cat

40

5

10

88.89%

80%

Dog

42

8

8

84%

84%

Horse

45

10

5

81.82%

90%

Interpretation:

Cat has high Precision but comparatively lower Recall.

Dog has equal Precision and Recall.

Horse has the highest Recall among the three classes.

Horse has lower Precision because some observations from other classes are incorrectly predicted as Horse.

This comparison helps identify which classes the model predicts reliably and which classes it fails to identify.

22.4 Importance of Per-Class Evaluation

Helps identify weak-performing classes.

Provides a detailed evaluation of every category.

Useful when different classes have different levels of importance.

Helps detect performance problems hidden by overall accuracy.

Supports model improvement and feature selection.

23. Macro, Micro and Weighted Averaging Methods

In multiclass classification, Precision, Recall, and F1-Score can be calculated separately for each class.

However, it is often useful to combine these individual scores into a single overall metric.

Macro, Micro, and Weighted Averaging are three methods used to calculate overall classification performance across multiple classes.

They differ in how they combine the individual class scores.

23.1 Macro Averaging

Macro Averaging calculates the evaluation metric independently for every class and then takes the simple arithmetic mean of all class scores.

Every class receives equal importance, regardless of the number of observations it contains.

Formula:

Macro Precision = (P₁ + P₂ + ... + Pₖ) / K

Macro Recall = (R₁ + R₂ + ... + Rₖ) / K

Macro F1-Score = (F1₁ + F1₂ + ... + F1ₖ) / K

Where:

Pᵢ = Precision of class i.

Rᵢ = Recall of class i.

F1ᵢ = F1-Score of class i.

K = Total number of classes.

Example:

Suppose a classification model produces the following Precision values:

Class

Precision

Cat

90%

Dog

80%

Horse

70%

Macro Precision:

= (90 + 80 + 70) / 3

= 240 / 3

Macro Precision = 80%

Each class contributes equally to the final score.

Advantages of Macro Averaging:

Gives equal importance to every class.

Helps evaluate performance on minority classes.

Useful for imbalanced datasets when every class matters.

Makes it easier to identify poor performance in smaller classes.

Limitations of Macro Averaging:

Does not consider the number of observations in each class.

Performance on a small class has the same weight as performance on a large class.

Can be affected significantly by poor performance on a class with very few observations.

23.2 Micro Averaging

Micro Averaging combines the contributions of all classes by adding their individual True Positives, False Positives, and False Negatives before calculating the final metric.

It considers every individual prediction equally.

Formula:

Micro Precision = ΣTPᵢ / (ΣTPᵢ + ΣFPᵢ)

Micro Recall = ΣTPᵢ / (ΣTPᵢ + ΣFNᵢ)

Micro F1-Score = 2 × (Micro Precision × Micro Recall) / (Micro Precision + Micro Recall)

Where:

ΣTPᵢ = Total True Positives across all classes.

ΣFPᵢ = Total False Positives across all classes.

ΣFNᵢ = Total False Negatives across all classes.

Example:

Consider the following values from the multiclass confusion matrix:

Class

TP

FP

FN

Cat

40

5

10

Dog

42

8

8

Horse

45

10

5

Total

127

23

23

Micro Precision:

= 127 / (127 + 23)

= 127 / 150

Micro Precision = 84.67%

Micro Recall:

= 127 / (127 + 23)

= 127 / 150

Micro Recall = 84.67%

Micro F1-Score:

= 2 × (0.8467 × 0.8467) / (0.8467 + 0.8467)

Micro F1-Score = 84.67%

In standard single-label multiclass classification, Micro Precision, Micro Recall, Micro F1-Score, and overall Accuracy are equal.

Advantages of Micro Averaging:

Considers all individual predictions.

Useful when overall classification performance is important.

Combines the contributions of all classes.

Provides a single overall score.

Limitations of Micro Averaging:

Large classes can have greater influence because they contribute more observations.

Poor performance on minority classes may be hidden.

May not be suitable when every class must receive equal importance.

23.3 Weighted Averaging

Weighted Averaging calculates the evaluation metric separately for each class and then combines the scores using the number of actual observations in each class as weights.

Classes containing more observations contribute more to the final score.

Formula:

Weighted Precision = Σ(Supportᵢ × Pᵢ) / ΣSupportᵢ

Weighted Recall = Σ(Supportᵢ × Rᵢ) / ΣSupportᵢ

Weighted F1-Score = Σ(Supportᵢ × F1ᵢ) / ΣSupportᵢ

Where:

Supportᵢ = Number of actual observations belonging to class i.

Pᵢ = Precision of class i.

Rᵢ = Recall of class i.

F1ᵢ = F1-Score of class i.

Example:

Suppose a classification model produces the following Precision values:

Class

Precision

Support

Cat

90%

50

Dog

80%

30

Horse

70%

20

Weighted Precision:

= [(90 × 50) + (80 × 30) + (70 × 20)] / (50 + 30 + 20)

= (4500 + 2400 + 1400) / 100

= 8300 / 100

Weighted Precision = 83%

The Cat class contributes more because it contains the highest number of observations.

Advantages of Weighted Averaging:

Considers the distribution of observations across classes.

Gives more importance to classes with greater support.

Useful when the dataset contains different numbers of observations per class.

Provides an overall score that reflects the class distribution.

Limitations of Weighted Averaging:

Minority classes may have less influence on the final score.

Poor performance on smaller classes may be hidden.

Does not give equal importance to all classes.

23.4 Difference Between Macro, Micro and Weighted Averaging

Macro Averaging

Micro Averaging

Weighted Averaging

Calculates the metric separately for each class and takes the simple average.

Combines TP, FP, and FN across all classes before calculating the metric.

Calculates class-wise metrics and averages them using class support.

Gives equal importance to every class.

Gives equal importance to individual observations.

Gives more importance to classes with more observations.

Does not consider class size.

Considers total prediction counts.

Considers the number of actual observations in each class.

Useful when minority classes are important.

Useful for measuring overall performance.

Useful when class distribution should influence the final score.

Highlights performance across all classes equally.

May be dominated by frequently occurring classes.

Reflects the dataset's class distribution.

23.5 Comparison Using an Imbalanced Dataset

Consider a dataset containing:

Cat = 900 observations

Dog = 80 observations

Horse = 20 observations

Suppose the model performs very well on Cat but poorly on Dog and Horse.

The three averaging methods may produce different results:

Macro Averaging: Gives equal importance to Cat, Dog, and Horse. Poor performance on Dog and Horse reduces the overall score.

Micro Averaging: Combines all predictions. The large Cat class may have a greater influence on the final score.

Weighted Averaging: Gives more weight to Cat because it contains most of the observations.

Therefore, the selection of an averaging method depends on whether the goal is to measure equal class performance, overall prediction performance, or performance according to class distribution.

24. Python Implementation of Multiclass Classification Evaluation

Python's Scikit-learn library provides built-in functions for calculating multiclass confusion matrices, per-class Precision and Recall, and Macro, Micro, and Weighted averaging scores.

The following example uses the Iris dataset, which contains three flower classes.

24.1 Required Libraries

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

Explanation:

numpy is used for numerical operations.

matplotlib.pyplot is used to display graphs.

load_iris() loads the Iris dataset.

train_test_split() divides the dataset into training and testing sets.

LogisticRegression() creates a classification model.

confusion_matrix() generates the multiclass confusion matrix.

accuracy_score() calculates overall accuracy.

precision_score() calculates Precision.

recall_score() calculates Recall.

f1_score() calculates the F1-Score.

classification_report() displays detailed class-wise evaluation metrics.

24.2 Load and Prepare the Dataset

# Load Iris dataset
iris = load_iris()

# Input features
X = iris.data

# Target classes
y = iris.target

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

Explanation:

iris.data contains four input features of Iris flowers.

iris.target contains three target classes.

The dataset is divided into 80% training data and 20% testing data.

stratify=y maintains the class distribution in both sets.

24.3 Train the Multiclass Classification Model

# Create Logistic Regression model
model = LogisticRegression(max_iter=200)

# Train the model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

Explanation:

LogisticRegression() creates a classification model.

max_iter=200 allows sufficient iterations for model convergence.

fit() trains the model using the training dataset.

predict() predicts the flower class for each testing observation.

24.4 Generate Multiclass Confusion Matrix

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Multiclass Confusion Matrix:")
print(cm)

Explanation:

confusion_matrix() compares actual and predicted class labels.

Rows represent actual classes.

Columns represent predicted classes.

Diagonal values indicate correct predictions.

Other values indicate incorrect predictions.

24.5 Calculate Accuracy

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

Explanation:

accuracy_score() calculates the proportion of correctly classified observations out of the total testing observations.

24.6 Calculate Per-Class Precision and Recall

# Calculate per-class precision
precision = precision_score(
    y_test,
    y_pred,
    average=None,
    zero_division=0
)

# Calculate per-class recall
recall = recall_score(
    y_test,
    y_pred,
    average=None,
    zero_division=0
)

print("Per-Class Precision:", precision)
print("Per-Class Recall:", recall)

Explanation:

average=None returns separate scores for every class.

Each position in the output corresponds to a class label.

zero_division=0 returns zero if a metric has a zero denominator instead of producing an undefined result.

24.7 Calculate Macro, Micro and Weighted Averaging

# Macro Averaging
macro_precision = precision_score(
    y_test, y_pred, average="macro"
)

macro_recall = recall_score(
    y_test, y_pred, average="macro"
)

macro_f1 = f1_score(
    y_test, y_pred, average="macro"
)

# Micro Averaging
micro_precision = precision_score(
    y_test, y_pred, average="micro"
)

micro_recall = recall_score(
    y_test, y_pred, average="micro"
)

micro_f1 = f1_score(
    y_test, y_pred, average="micro"
)

# Weighted Averaging
weighted_precision = precision_score(
    y_test, y_pred, average="weighted"
)

weighted_recall = recall_score(
    y_test, y_pred, average="weighted"
)

weighted_f1 = f1_score(
    y_test, y_pred, average="weighted"
)

print("Macro Precision:", macro_precision)
print("Macro Recall:", macro_recall)
print("Macro F1-Score:", macro_f1)

print("Micro Precision:", micro_precision)
print("Micro Recall:", micro_recall)
print("Micro F1-Score:", micro_f1)

print("Weighted Precision:", weighted_precision)
print("Weighted Recall:", weighted_recall)
print("Weighted F1-Score:", weighted_f1)

Explanation:

average="macro" calculates the simple average across all classes.

average="micro" calculates the metric using combined class-wise prediction counts.

average="weighted" calculates the average using the support of each class.

The results help compare model performance under different averaging methods.

24.8 Generate Classification Report

# Display detailed classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names,
    zero_division=0
)

print("Classification Report:")
print(report)

Explanation:

The classification report displays:

Precision for each class.

Recall for each class.

F1-Score for each class.

Support for each class.

Overall accuracy.

Macro average.

Weighted average.

Support represents the number of actual observations belonging to a particular class in the testing dataset.

24.9 Visualize Multiclass Confusion Matrix

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

display.plot(cmap="Blues")

plt.title("Multiclass Confusion Matrix")
plt.show()

Explanation:

ConfusionMatrixDisplay() creates a visual representation of the confusion matrix.

display_labels displays the names of the Iris flower classes.

plot() generates the confusion matrix visualization.

plt.show() displays the graph.

24.10 Expected Output

The program displays:

A multiclass confusion matrix for the three Iris flower classes.

Overall classification accuracy.

Individual Precision and Recall scores for each class.

Macro Precision, Recall, and F1-Score.

Micro Precision, Recall, and F1-Score.

Weighted Precision, Recall, and F1-Score.

A detailed classification report.

A graphical representation of the confusion matrix.

Note: Exact values depend on the dataset split, selected features, and model configuration.

25. Summary

Multiclass Classification predicts one class from three or more possible categories.

One-vs-All trains one binary classifier for each class.

One-vs-One trains a binary classifier for every possible pair of classes.

A Multiclass Confusion Matrix compares actual and predicted labels across all classes.

Per-Class Precision measures the correctness of predictions for an individual class.

Per-Class Recall measures how effectively the model identifies actual observations of an individual class.

Macro Averaging gives equal importance to every class.

Micro Averaging combines the prediction counts across all classes.

Weighted Averaging considers the number of actual observations in each class.

Scikit-learn provides built-in functions to calculate and visualize these evaluation metrics.


26. Classification Algorithms

Classification Algorithms are supervised machine learning algorithms used to assign input data to predefined categories or classes.

These algorithms learn patterns from labelled training data and use the learned patterns to predict the class of new, unseen observations.

Different classification algorithms use different approaches to separate data into classes.

Some commonly used classification algorithms include:

K-Nearest Neighbors (KNN)

Support Vector Machine (SVM)

Decision Tree

Random Forest

Logistic Regression

Naive Bayes

In this section, we study K-Nearest Neighbors and Support Vector Machine in detail.

27. K-Nearest Neighbors (KNN)

K-Nearest Neighbors (KNN) is a supervised machine learning algorithm used for classification and regression.

It is a non-parametric, instance-based learning algorithm that predicts the class of a new data point by examining the K closest training data points.

KNN does not build an explicit mathematical model during training. Instead, it stores the training data and uses it when a new prediction is required.

It is also called a Lazy Learning Algorithm because most of the computation takes place during prediction rather than during training.

27.1 Basic Concept of KNN

The basic idea of KNN is that data points located close to each other are likely to belong to the same class.

For example, consider a dataset containing two categories of fruits:

Apples

Oranges

Suppose a new fruit is introduced into the dataset. The KNN algorithm examines the nearest existing fruits and identifies their categories.

If most of the nearest fruits are Apples, the new fruit is classified as an Apple.

If most are Oranges, it is classified as an Orange.

The value of K determines how many neighboring data points are considered.

<LearningViz type_id="KNN_NEIGHBOR_VOTING" initial_values={{k:5}}/>

27.2 Working of KNN Algorithm

The KNN algorithm works through the following steps:

Step 1: Select the Value of K

Choose the number of nearest neighbors to consider when classifying a new data point.

For example, if K = 5, the algorithm examines the five closest training observations.

Step 2: Calculate Distance

Calculate the distance between the new data point and every observation in the training dataset.

Euclidean Distance is commonly used for numerical features.

Step 3: Find the Nearest Neighbors

Arrange the calculated distances in ascending order and select the K observations having the smallest distances.

Step 4: Perform Majority Voting

Count the class labels among the selected neighbors.

The class with the highest number of votes is selected as the predicted class.

Step 5: Assign the Predicted Class

Assign the new data point to the class receiving the majority of votes.

27.3 Distance Measures in KNN

KNN uses distance measures to determine how close two data points are.

Some commonly used distance measures are:

1. Euclidean Distance

Euclidean Distance is the straight-line distance between two points in a feature space.

For two points:

A = (x₁, y₁)

B = (x₂, y₂)

The formula is:

[
d(A,B)=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
]

For n-dimensional data:

[
d(A,B)=\sqrt{\sum_{i=1}^{n}(A_i-B_i)^2}
]

Example:

Consider two points:

A = (2, 3)

B = (5, 7)

Euclidean Distance:

[
d=\sqrt{(5-2)^2+(7-3)^2}
]

[
d=\sqrt{9+16}
]

[
d=\sqrt{25}=5
]

Therefore, the distance between the two points is 5.

2. Manhattan Distance

Manhattan Distance calculates the sum of the absolute differences between corresponding feature values.

Formula:

[
d(A,B)=\sum_{i=1}^{n}|A_i-B_i|
]

For the same points:

A = (2, 3)

B = (5, 7)

[
d=|5-2|+|7-3|
]

[
d=3+4=7
]

Therefore, Manhattan Distance is 7.

27.4 Selection of K Value

The value of K plays an important role in the performance of the KNN algorithm.

Small K values make the model sensitive to noise and individual data points.

Large K values may include distant observations and reduce the influence of local patterns.

Example:

Suppose a new data point has five nearest neighbors:

Neighbor

Class

1

Apple

2

Apple

3

Orange

4

Apple

5

Orange

If K = 5:

Apple = 3 votes

Orange = 2 votes

The predicted class is Apple.

27.5 Effect of Different K Values

Small K Value:

When K is small, the model considers only a few nearby observations.

Advantages:

Can identify local patterns.

May provide flexible decision boundaries.

Limitations:

Highly sensitive to noise.

May overfit the training data.

Large K Value:

When K is large, the model considers more neighboring observations.

Advantages:

Reduces the influence of individual noisy observations.

Produces smoother decision boundaries.

Limitations:

May ignore local patterns.

May underfit the data.

Can favour the majority class.

An appropriate K value is usually selected through validation techniques such as cross-validation.

For binary classification, an odd K is often chosen to reduce the possibility of a voting tie. However, ties can still occur in multiclass classification.

27.6 Feature Scaling in KNN

Feature scaling is an important preprocessing step in KNN because the algorithm depends on distance calculations.

If one feature has a much larger numerical range than another, it may dominate the distance calculation.

Example:

Consider two features:

Age: 18 to 60

Annual Income: ₹100,000 to ₹1,000,000

Income has a much larger numerical range than age. Therefore, it may contribute more heavily to the distance calculation.

To avoid this problem, techniques such as Standardization and Normalization are used.

Standardization:

[
z=\frac{x-\mu}{\sigma}
]

Where:

x = Original feature value.

μ = Mean of the feature.

σ = Standard deviation.

Standardization transforms features so that they have approximately zero mean and unit standard deviation.

27.7 Advantages of KNN

Simple and easy to understand.

Easy to implement.

Does not require a complex training process.

Supports both classification and regression.

Can model nonlinear decision boundaries.

Naturally handles multiclass classification.

27.8 Limitations of KNN

Prediction can be slow for large datasets.

Requires storing the training data.

Sensitive to irrelevant features.

Affected by the choice of K.

Sensitive to feature scaling.

Performance may decrease in high-dimensional datasets because distance measurements become less informative.

28. Support Vector Machine (SVM)

Support Vector Machine (SVM) is a supervised machine learning algorithm used for classification and regression.

It is mainly known for classification tasks and works by finding an optimal decision boundary that separates different classes.

The decision boundary selected by SVM is called a Hyperplane.

SVM attempts to find a hyperplane that maximizes the margin between the nearest data points belonging to different classes.

28.1 Basic Concept of SVM

Consider a dataset containing two classes:

Class +1

Class -1

There may be several possible lines that separate these two classes.

SVM selects the separating line or hyperplane that creates the maximum possible margin between the two classes.

A larger margin generally helps the model generalize better to unseen data.

28.2 Important Terms in SVM

1. Hyperplane

A Hyperplane is a decision boundary used to separate different classes.

For two-dimensional data, it is a straight line.

For three-dimensional data, it is a plane.

For higher-dimensional data, it is called a hyperplane.

2. Support Vectors

Support Vectors are the data points located closest to the decision boundary.

These points play an important role in determining the position and orientation of the optimal hyperplane.

3. Margin

Margin is the distance between the decision boundary and the nearest data points from each class.

SVM attempts to maximize this margin.

4. Decision Boundary

The Decision Boundary is the separating hyperplane that divides the feature space into different class regions.

5. Optimal Hyperplane

The Optimal Hyperplane is the separating boundary that provides the maximum margin between the classes while satisfying the selected constraints.

28.3 Mathematical Representation of SVM

The linear decision boundary of SVM is represented as:

[
w^Tx+b=0
]

Where:

w = Weight vector.

x = Input feature vector.

b = Bias or intercept.

For a training observation, the classification rule is:

[
f(x)=w^Tx+b
]

The predicted class is determined by the sign of the function:

If f(x) is positive, predict Class +1.

If f(x) is negative, predict Class -1.

For correctly classified observations with a unit margin convention:

[
y_i(w^Tx_i+b)\geq 1
]

Where yᵢ is the class label represented by either +1 or -1.

28.4 Working of SVM

Collect labelled training data.

Identify the input features and class labels.

Find possible separating hyperplanes.

Identify the support vectors closest to the separating boundary.

Calculate the margin between the classes.

Select the hyperplane that maximizes the margin.

Use the trained model to classify new observations.

28.5 Advantages of SVM

Effective in high-dimensional feature spaces.

Works well when classes are clearly separated.

Uses support vectors to determine the decision boundary.

Supports linear and nonlinear classification.

Kernel functions allow handling complex data patterns.

Can perform well when the number of features is large compared with the number of observations.

28.6 Limitations of SVM

Training can be computationally expensive for large datasets.

Selection of kernel and parameters can be difficult.

Sensitive to feature scaling.

Less interpretable than simple linear models.

Performance may decrease when classes overlap significantly or contain substantial noise.

29. Linear Support Vector Machine (Linear SVM)

Linear Support Vector Machine is a type of SVM that uses a linear hyperplane to separate different classes.

It is suitable when the data can be separated reasonably well using a straight line in two-dimensional space or a hyperplane in higher-dimensional space.

Linear SVM attempts to maximize the margin between the two classes.

29.1 Mathematical Representation of Linear SVM

The linear decision boundary is:

[
w^Tx+b=0
]

The two margin boundaries in the standard hard-margin formulation are:

[
w^Tx+b=+1
]

[
w^Tx+b=-1
]

The margin width is:

[
\text{Margin}=\frac{2}{|w|}
]

Where ||w|| represents the Euclidean norm of the weight vector.

To maximize the margin, the hard-margin SVM minimizes:

[
\min_{w,b}\frac{1}{2}|w|^2
]

Subject to:

[
y_i(w^Tx_i+b)\geq 1
]

This formulation assumes that the training data is linearly separable.

29.2 Working of Linear SVM

Take the labelled training dataset.

Identify the possible separating hyperplanes.

Find the support vectors closest to the separating hyperplane.

Calculate the margin between the two classes.

Select the hyperplane with the maximum margin.

Classify new observations according to which side of the hyperplane they fall on.

29.3 Example of Linear SVM

Consider a dataset containing two categories of students:

Pass

Fail

The input features are:

Study Hours

Attendance Percentage

The model learns a linear decision boundary that separates the two categories.

When a new student's data is provided, the model checks which side of the learned hyperplane the student belongs to and predicts Pass or Fail.

29.4 Advantages of Linear SVM

Effective for linearly separable data.

Suitable for high-dimensional datasets.

Uses a maximum-margin decision boundary.

Can be computationally efficient with suitable linear SVM solvers.

Often performs well in text classification and document categorization.

29.5 Limitations of Linear SVM

Cannot naturally represent highly nonlinear class boundaries.

Standard hard-margin SVM cannot handle overlapping or non-separable training data.

Requires feature scaling when features have different ranges.

Sensitive to noisy observations and outliers in the hard-margin setting.

30. Soft Margin SVM

Soft Margin SVM is an extension of the Support Vector Machine algorithm that allows some training observations to violate the margin or even be incorrectly classified.

Unlike Hard Margin SVM, which requires every training observation to be correctly classified with a specified margin, Soft Margin SVM provides flexibility when the data contains noise or overlapping classes.

It introduces Slack Variables to allow controlled violations of the margin constraints.

30.1 Need for Soft Margin SVM

In real-world datasets, classes are not always perfectly separable.

Some observations may:

Contain noise.

Overlap with other classes.

Be incorrectly labelled.

Act as outliers.

Fall inside the margin region.

Hard Margin SVM may fail to find a feasible solution when such data is not linearly separable.

Soft Margin SVM handles these situations by allowing certain violations while attempting to maintain a large margin.

30.2 Slack Variables

Slack Variables are additional variables introduced into SVM to measure how much a training observation violates the margin constraint.

They are represented by:

[
\xi_i\geq 0
]

The modified constraint becomes:

[
y_i(w^Tx_i+b)\geq 1-\xi_i
]

Where:

ξᵢ = Slack variable for observation i.

ξᵢ = 0 means the observation satisfies the standard margin constraint.

0 < ξᵢ ≤ 1 generally means the observation lies inside the margin but is still correctly classified.

ξᵢ > 1 generally indicates that the observation is misclassified.

30.3 Mathematical Representation of Soft Margin SVM

The optimization objective is:

[
\min_{w,b,\xi}\left[
\frac{1}{2}|w|^2+C\sum_{i=1}^{n}\xi_i
\right]
]

Subject to:

[
y_i(w^Tx_i+b)\geq 1-\xi_i
]

[
\xi_i\geq 0
]

Where:

w = Weight vector.

b = Bias.

ξᵢ = Slack variable.

C = Regularization parameter.

n = Number of training observations.

The objective balances two goals:

Maximizing the margin by minimizing the weight norm.

Penalizing margin violations through the slack variables.

30.4 Role of C Parameter in Soft Margin SVM

The parameter C controls the trade-off between maximizing the margin and penalizing classification errors.

High C Value:

Applies a stronger penalty to margin violations.

Tries to classify training observations more strictly.

Generally produces a narrower margin.

Can become more sensitive to noise and overfitting.

Low C Value:

Allows more margin violations.

Gives greater importance to maintaining a wider margin.

Provides stronger regularization.

May produce a simpler model, but excessive regularization can cause underfitting.

30.5 Example of Soft Margin SVM

Consider a dataset containing two classes of students:

Pass

Fail

Some students may have similar study hours and attendance percentages even though they belong to different result categories.

Therefore, a perfectly separating straight line may not exist.

Soft Margin SVM allows a limited number of observations to fall inside the margin or be misclassified.

This helps the model find a more flexible decision boundary.

30.6 Advantages of Soft Margin SVM

Handles overlapping classes.

Allows controlled classification errors.

More practical for real-world datasets.

Reduces the effect of some noisy observations.

Provides a balance between margin size and training errors.

30.7 Limitations of Soft Margin SVM

Requires proper selection of the C parameter.

A very high C may lead to overfitting.

A very low C may lead to underfitting.

May still struggle with highly nonlinear data unless suitable kernels are used.

Feature scaling is generally important.

30.8 Difference Between Hard Margin and Soft Margin SVM

Hard Margin SVM

Soft Margin SVM

Requires perfect separation of training observations.

Allows some margin violations and misclassifications.

Does not use slack variables.

Uses slack variables.

Suitable for perfectly linearly separable data.

Suitable for overlapping or noisy data.

Highly sensitive to outliers.

More flexible in the presence of outliers.

Does not use the C regularization trade-off.

Uses the C parameter to control violations.

May not have a feasible solution for overlapping data.

Can handle non-separable training data through controlled violations.

31. Kernel Functions in SVM

Kernel Functions are mathematical functions used in Support Vector Machines to handle nonlinear classification problems.

When data cannot be separated using a straight line or linear hyperplane in its original feature space, kernel functions allow SVM to model more complex decision boundaries.

They work by calculating relationships between observations as if the data had been transformed into a higher-dimensional feature space.

This concept is known as the Kernel Trick.

31.1 Need for Kernel Functions

Consider a dataset in which one class is surrounded by another class.

A straight line may not be able to separate the two classes effectively.

A nonlinear boundary may be required to classify the observations correctly.

Kernel functions help SVM handle such nonlinear relationships without explicitly calculating every transformed feature.

Example:

Suppose a dataset contains:

Class A points located near the centre.

Class B points located around the outer region.

A straight-line boundary cannot separate these classes effectively.

An RBF kernel can help create a curved decision boundary that separates the two classes.

31.2 Kernel Trick

The Kernel Trick is a mathematical technique that allows SVM to calculate similarities between data points in a higher-dimensional feature space without explicitly performing the complete transformation.

A kernel function is represented as:

[
K(x_i,x_j)=\phi(x_i)^T\phi(x_j)
]

Where:

K = Kernel function.

xᵢ and xⱼ = Input data points.

φ = Transformation into a higher-dimensional feature space.

The result measures the inner product between transformed observations.

The kernel function calculates this relationship directly from the original input features.

31.3 Types of Kernel Functions in SVM

Commonly used SVM kernel functions include:

Linear Kernel

Radial Basis Function (RBF/Gaussian) Kernel

Polynomial Kernel

Sigmoid Kernel

The following sections explain the three nonlinear kernels in detail.

32. Radial Basis Function (RBF/Gaussian) Kernel

The Radial Basis Function (RBF) Kernel, also known as the Gaussian Kernel, is a popular kernel function used in Support Vector Machines.

It is used to handle nonlinear classification problems by measuring the similarity between two data points based on their distance.

Points that are closer to each other generally have higher similarity values, while points farther apart have lower similarity values.

32.1 Mathematical Formula

[
K(x_i,x_j)=\exp(-\gamma|x_i-x_j|^2)
]

Where:

K(xᵢ, xⱼ) = Similarity between two observations.

xᵢ and xⱼ = Input data points.

γ (gamma) = Kernel coefficient.

||xᵢ - xⱼ||² = Squared Euclidean distance.

exp = Exponential function.

32.2 Working of RBF Kernel

Take the input data points.

Calculate the squared distance between pairs of observations.

Apply the Gaussian kernel function.

Convert the distance into a similarity value.

Use the kernel similarities to construct a nonlinear decision boundary.

Classify new observations based on the learned boundary.

32.3 Role of Gamma Parameter

Gamma controls the influence of individual training observations.

High Gamma:

Each observation has a smaller region of influence.

The decision boundary becomes more complex.

The model may become sensitive to individual observations.

The risk of overfitting increases.

Low Gamma:

Each observation has a larger region of influence.

The decision boundary becomes smoother.

The model considers broader patterns.

Very low gamma may cause underfitting.

32.4 Example of RBF Kernel

Consider a dataset containing two classes:

Class A: Data points near the centre.

Class B: Data points surrounding the centre.

A linear SVM may not separate these classes using a straight line.

The RBF kernel calculates similarities between observations and helps SVM construct a curved decision boundary.

Therefore, the model can separate the central class from the surrounding class more effectively.

32.5 Advantages of RBF Kernel

Handles complex nonlinear relationships.

Suitable for many practical classification problems.

Can model flexible decision boundaries.

Does not require manually creating complex polynomial features.

Works well with properly scaled numerical data.

32.6 Limitations of RBF Kernel

Requires suitable selection of gamma and C.

Can be computationally expensive for large datasets.

May overfit when gamma is too high.

Less interpretable than a linear kernel.

Feature scaling is generally necessary.

33. Polynomial Kernel

The Polynomial Kernel is a kernel function used in SVM to model nonlinear relationships between input features.

It calculates similarities between data points using polynomial combinations of their features.

It allows SVM to create curved and more complex decision boundaries.

33.1 Mathematical Formula

[
K(x_i,x_j)=(\gamma x_i^Tx_j+r)^d
]

Where:

K(xᵢ, xⱼ) = Polynomial kernel value.

xᵢ and xⱼ = Input feature vectors.

γ = Kernel coefficient.

xᵢᵀxⱼ = Dot product between the input vectors.

r = Independent term or coefficient.

d = Degree of the polynomial.

33.2 Working of Polynomial Kernel

Take the input data points.

Calculate the dot product between the feature vectors.

Multiply the dot product by gamma.

Add the independent term r.

Raise the result to the selected polynomial degree.

Use the resulting kernel values to construct the decision boundary.

33.3 Role of Polynomial Degree

The degree parameter controls the complexity of the polynomial relationship.

Low Degree:

Produces simpler polynomial relationships.

Usually creates less complex decision boundaries.

May not capture complex patterns.

High Degree:

Allows more complex feature relationships.

Can produce more flexible decision boundaries.

May increase computational complexity and overfitting risk.

33.4 Example of Polynomial Kernel

Consider a dataset in which two classes cannot be separated effectively by a straight line.

A polynomial kernel of degree 2 or 3 can help SVM capture nonlinear relationships between features.

For example, a quadratic relationship may be required to distinguish between two classes.

The polynomial kernel allows the model to consider interactions and higher-order combinations of the original features.

33.5 Advantages of Polynomial Kernel

Handles nonlinear relationships.

Captures interactions between features.

Provides control over complexity through the degree parameter.

Useful when the data follows polynomial-like patterns.

33.6 Limitations of Polynomial Kernel

Selecting the correct polynomial degree can be difficult.

High-degree kernels may lead to overfitting.

Computational cost may increase with complexity.

Can be sensitive to feature scaling and parameter selection.

34. Sigmoid Kernel

The Sigmoid Kernel is a kernel function used in SVM that resembles the activation function used in neural networks.

It calculates similarity between two input vectors using the hyperbolic tangent function.

The Sigmoid Kernel can model nonlinear relationships between data points.

34.1 Mathematical Formula

[
K(x_i,x_j)=\tanh(\gamma x_i^Tx_j+r)
]

Where:

K(xᵢ, xⱼ) = Kernel value.

xᵢ and xⱼ = Input feature vectors.

γ = Kernel coefficient.

xᵢᵀxⱼ = Dot product between input vectors.

r = Independent term or coefficient.

tanh = Hyperbolic tangent function.

34.2 Working of Sigmoid Kernel

Take the input feature vectors.

Calculate the dot product between the observations.

Multiply the dot product by gamma.

Add the independent term r.

Apply the hyperbolic tangent function.

Use the calculated kernel values for classification.

34.3 Example of Sigmoid Kernel

Consider a dataset containing two classes with a nonlinear relationship.

The Sigmoid Kernel calculates similarity using a hyperbolic tangent function.

It can help construct a nonlinear decision boundary when its parameters produce a valid kernel for the SVM optimization problem.

34.4 Advantages of Sigmoid Kernel

Can model nonlinear relationships.

Has a mathematical form similar to neural network activation functions.

Provides an alternative to RBF and Polynomial kernels.

Can be useful for particular datasets and parameter settings.

34.5 Limitations of Sigmoid Kernel

Not suitable for every dataset.

Requires careful selection of gamma and coefficient r.

Not positive semidefinite for all parameter settings, so it may not always define a valid SVM kernel.

Often less commonly used than RBF and Linear kernels.

35. Comparison of SVM Kernel Functions

Different kernel functions are suitable for different types of data and classification problems.

Kernel

Formula

Main Characteristics

Linear

K(x, y) = xᵀy

Uses a linear decision boundary.

RBF / Gaussian

K(x, y) = exp(-γ



x-y



²)

Models flexible nonlinear relationships.

Polynomial

K(x, y) = (γxᵀy + r)ᵈ

Models polynomial relationships and feature interactions.

Sigmoid

K(x, y) = tanh(γxᵀy + r)

Uses a hyperbolic tangent similarity function.

35.1 Linear Kernel vs RBF Kernel

Linear Kernel

RBF Kernel

Uses a linear decision boundary.

Can create nonlinear decision boundaries.

Suitable for approximately linearly separable data.

Suitable for complex nonlinear data.

Generally simpler and easier to interpret.

More flexible but less interpretable.

Usually has fewer kernel parameters to tune.

Requires tuning C and gamma.

Often efficient for high-dimensional sparse data.

May require more computation for large datasets.

35.2 RBF Kernel vs Polynomial Kernel

RBF Kernel

Polynomial Kernel

Based on squared Euclidean distance.

Based on dot products and polynomial powers.

Models flexible nonlinear patterns.

Models polynomial relationships.

Controlled mainly by gamma and C.

Controlled by degree, gamma, coefficient r, and C.

Does not require choosing a polynomial degree.

Requires selection of polynomial degree.

Often a useful general-purpose nonlinear kernel.

Useful when polynomial feature interactions are appropriate.

35.3 When to Use Different Kernel Functions?

Linear Kernel: Use when data is approximately linearly separable or when working with high-dimensional sparse features.

RBF Kernel: Use when the relationship between features and classes is nonlinear and the correct boundary is not known in advance.

Polynomial Kernel: Use when feature interactions and polynomial relationships are expected.

Sigmoid Kernel: Consider when its mathematical behaviour is appropriate for the data and its parameters satisfy the requirements of the SVM implementation.

36. Python Implementation of KNN and SVM

Scikit-learn provides built-in algorithms for implementing KNN and SVM classification models.

The following example uses the Iris dataset to train and compare KNN, Linear SVM, Soft Margin SVM, and different kernel-based SVM models.

36.1 Required Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

36.2 Load and Prepare the Dataset

# Load Iris dataset
iris = load_iris()

# Input features
X = iris.data

# Target classes
y = iris.target

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

Explanation:

load_iris() loads the Iris dataset.

X contains four input features of the flowers.

y contains three target classes.

train_test_split() divides the data into training and testing sets.

stratify=y maintains class proportions in both sets.

36.3 Implement K-Nearest Neighbors

# Create KNN model
knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

# Train model
knn.fit(X_train, y_train)

# Predict test data
knn_pred = knn.predict(X_test)

# Calculate accuracy
knn_accuracy = accuracy_score(y_test, knn_pred)

print("KNN Accuracy:", knn_accuracy)

Explanation:

StandardScaler() standardizes the input features.

KNeighborsClassifier(n_neighbors=5) creates a KNN model with five neighbors.

fit() trains the model using the training dataset.

predict() predicts the classes of testing observations.

accuracy_score() calculates the model's accuracy.

36.4 Implement Linear SVM

# Create Linear SVM model
linear_svm = make_pipeline(
    StandardScaler(),
    LinearSVC(C=1.0, max_iter=10000, random_state=42)
)

# Train model
linear_svm.fit(X_train, y_train)

# Predict test data
linear_pred = linear_svm.predict(X_test)

# Calculate accuracy
linear_accuracy = accuracy_score(y_test, linear_pred)

print("Linear SVM Accuracy:", linear_accuracy)

Explanation:

LinearSVC() creates a linear Support Vector Machine classifier.

C=1.0 controls the regularization strength.

A finite C allows margin violations, making this a soft-margin linear SVM.

max_iter=10000 sets the maximum number of optimization iterations.

The pipeline standardizes features before training.

36.5 Implement Soft Margin SVM

# Create Soft Margin SVM model
soft_svm = make_pipeline(
    StandardScaler(),
    SVC(kernel="linear", C=1.0)
)

# Train model
soft_svm.fit(X_train, y_train)

# Predict test data
soft_pred = soft_svm.predict(X_test)

# Calculate accuracy
soft_accuracy = accuracy_score(y_test, soft_pred)

print("Soft Margin SVM Accuracy:", soft_accuracy)

Explanation:

SVC(kernel="linear") creates an SVM using a linear kernel.

C=1.0 controls the penalty for margin violations.

The model allows controlled violations rather than requiring perfect separation.

fit() trains the classifier.

predict() generates class predictions.

36.6 Implement RBF Kernel SVM

# Create RBF Kernel SVM
rbf_svm = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0, gamma="scale")
)

# Train model
rbf_svm.fit(X_train, y_train)

# Predict test data
rbf_pred = rbf_svm.predict(X_test)

# Calculate accuracy
rbf_accuracy = accuracy_score(y_test, rbf_pred)

print("RBF SVM Accuracy:", rbf_accuracy)

Explanation:

kernel="rbf" selects the Gaussian kernel.

C=1.0 controls the regularization strength.

gamma="scale" automatically calculates a suitable gamma value from the training data.

The model can learn nonlinear decision boundaries.

36.7 Implement Polynomial Kernel SVM

# Create Polynomial Kernel SVM
poly_svm = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="poly",
        degree=3,
        C=1.0,
        gamma="scale"
    )
)

# Train model
poly_svm.fit(X_train, y_train)

# Predict test data
poly_pred = poly_svm.predict(X_test)

# Calculate accuracy
poly_accuracy = accuracy_score(y_test, poly_pred)

print("Polynomial SVM Accuracy:", poly_accuracy)

Explanation:

kernel="poly" selects the Polynomial Kernel.

degree=3 specifies a third-degree polynomial.

C=1.0 controls regularization.

gamma="scale" automatically determines the kernel coefficient.

36.8 Implement Sigmoid Kernel SVM

# Create Sigmoid Kernel SVM
sigmoid_svm = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="sigmoid",
        C=1.0,
        gamma="scale",
        coef0=0.0
    )
)

# Train model
sigmoid_svm.fit(X_train, y_train)

# Predict test data
sigmoid_pred = sigmoid_svm.predict(X_test)

# Calculate accuracy
sigmoid_accuracy = accuracy_score(y_test, sigmoid_pred)

print("Sigmoid SVM Accuracy:", sigmoid_accuracy)

Explanation:

kernel="sigmoid" selects the Sigmoid Kernel.

gamma="scale" automatically calculates the kernel coefficient.

coef0=0.0 specifies the independent kernel coefficient.

The model learns classification patterns using the sigmoid similarity function.

36.9 Compare Model Performance

# Store model accuracies
results = {
    "KNN": knn_accuracy,
    "Linear SVM": linear_accuracy,
    "Soft Margin SVM": soft_accuracy,
    "RBF SVM": rbf_accuracy,
    "Polynomial SVM": poly_accuracy,
    "Sigmoid SVM": sigmoid_accuracy
}

# Display results
for model_name, accuracy in results.items():
    print(model_name, ":", accuracy)

Explanation:

The dictionary stores the accuracy of each classification model.

The loop displays the performance of all models.

The comparison helps identify which algorithm performs better on the selected testing dataset.

36.10 Generate Classification Report

# Display classification report for RBF SVM
print(
    classification_report(
        y_test,
        rbf_pred,
        target_names=iris.target_names
    )
)

Explanation:

The classification report provides:

Precision for each class.

Recall for each class.

F1-Score for each class.

Support for each class.

Macro average.

Weighted average.

36.11 Display Confusion Matrix

# Generate confusion matrix
cm = confusion_matrix(y_test, rbf_pred)

print("Confusion Matrix:")
print(cm)

Explanation:

The confusion matrix compares actual and predicted class labels and helps identify the types of classification errors made by the RBF SVM model.

36.12 Expected Output

The program displays:

KNN model accuracy.

Linear SVM accuracy.

Soft Margin SVM accuracy.

RBF Kernel SVM accuracy.

Polynomial Kernel SVM accuracy.

Sigmoid Kernel SVM accuracy.

A comparison of all model accuracies.

A detailed classification report.

A confusion matrix.

Note: Exact results depend on the dataset split, model parameters, and software version. Different algorithms may perform differently on the same dataset.

37. Summary

Classification algorithms predict predefined categories using labelled training data.

K-Nearest Neighbors classifies a new observation using the majority class among its nearest neighbors.

KNN uses distance measures such as Euclidean and Manhattan Distance.

Support Vector Machine separates classes using an optimal decision boundary called a hyperplane.

Support vectors are the observations closest to the decision boundary.

Linear SVM uses a linear hyperplane to separate classes.

Soft Margin SVM allows controlled margin violations using slack variables.

The C parameter controls the trade-off between margin size and classification errors.

Kernel functions help SVM model nonlinear relationships.

RBF Kernel measures similarity using squared Euclidean distance.

Polynomial Kernel models polynomial relationships between features.

Sigmoid Kernel uses the hyperbolic tangent function.

Scikit-learn provides implementations of KNN and different SVM models.

