# 1. Introduction to Machine Learning

## 1.1 What is Machine Learning?

**Machine Learning (ML)** is a branch of Artificial Intelligence (AI) that enables computers to learn patterns from data and use them to make predictions or decisions without being explicitly programmed for every situation.

Instead of manually writing rules, we provide examples to an algorithm. It learns patterns from those examples and applies them to new data.

The term Machine Learning was popularised by **Arthur Samuel in 1959**.

### Example: Spam Email Detection

A spam detection system learns from emails labelled as Spam or Not Spam.

| Email | Classification |
|---|---|
| Congratulations! You won a lottery. | Spam |
| Your bank statement is ready. | Not Spam |
| Claim your free gift now! | Spam |
| Your meeting is scheduled for tomorrow. | Not Spam |

After training, the model learns patterns and predicts whether a new email is spam or legitimate.

## 1.2 Formal Definition

According to **Tom Mitchell (1997)**, a computer program learns from experience (E) with respect to a task (T) and performance measure (P) if its performance at task T, measured by P, improves with experience E.

| Component | Meaning | Example |
|---|---|---|
| Task (T) | What the system must perform | Classifying emails |
| Experience (E) | Data used for learning | Previously labelled emails |
| Performance (P) | How success is measured | Classification accuracy |

## 1.3 Basic Machine Learning Terminology

| Term | Definition | Example |
|---|---|---|
| Dataset | Collection of data used for training and testing. | House records |
| Feature | Input variable used by the model. | Area, location, bedrooms |
| Label / Target | Output the model learns to predict. | House price |
| Algorithm | Learning procedure used to identify patterns. | Linear Regression |
| Model | Learned representation of patterns in data. | Trained price predictor |
| Training | Process of learning from training data. | Learning price patterns |
| Testing | Evaluating a model using unseen data. | Predicting new house prices |

## 1.4 Types of Machine Learning

| Type | Learning Method | Example |
|---|---|---|
| Supervised Learning | Learns from labelled data. | Spam detection |
| Unsupervised Learning | Finds patterns in unlabelled data. | Customer segmentation |
| Semi-Supervised Learning | Uses labelled and unlabelled data. | Medical image analysis |
| Reinforcement Learning | Learns through rewards and penalties. | Robot navigation |

---

# 2. Scope of Machine Learning

## 2.1 Introduction

The **Scope of Machine Learning** refers to the different fields, industries, and applications where ML techniques are used to solve real-world problems.

Machine Learning analyses large amounts of data, identifies patterns, automates tasks, and supports intelligent decision-making.

## 2.2 Major Applications

### 1. Healthcare and Medical Diagnosis

- Disease prediction and early detection.
- Medical image analysis.
- Patient risk assessment.
- Drug discovery.
- Health monitoring.

**Example:** Analysing X-ray images to identify patterns associated with diseases.

### 2. Finance and Banking

- Fraud detection.
- Credit risk assessment.
- Loan approval support.
- Financial trend analysis.
- Customer behaviour analysis.

**Example:** Identifying unusual banking transactions.

### 3. Education

- Student performance prediction.
- Personalised learning.
- Automated assessment.
- Course recommendations.
- Intelligent tutoring systems.

**Example:** Recommending courses based on student performance.

### 4. Agriculture

- Crop disease detection.
- Crop yield prediction.
- Soil quality analysis.
- Smart irrigation.
- Pest detection.

**Example:** Identifying plant diseases using leaf images.

### 5. Transportation

- Traffic prediction.
- Route optimisation.
- Driver behaviour monitoring.
- Vehicle maintenance prediction.
- Autonomous vehicle research.

**Example:** Estimating traffic conditions to suggest efficient routes.

### 6. Cybersecurity

- Malware detection.
- Phishing and spam detection.
- Network intrusion detection.
- Fraudulent login detection.
- Anomaly detection.

**Example:** Identifying unusual network traffic.

### 7. Manufacturing

- Predictive maintenance.
- Automated quality inspection.
- Defect detection.
- Production optimisation.
- Equipment failure prediction.

**Example:** Predicting machine failures using sensor data.

### 8. E-Commerce and Retail

- Product recommendations.
- Customer segmentation.
- Demand forecasting.
- Dynamic pricing.
- Inventory management.

**Example:** Recommending products based on browsing and purchasing history.

### 9. Entertainment and Media

- Movie and music recommendations.
- Audience analysis.
- Video suggestions.
- Content classification.
- Speech recognition.

**Example:** Recommending movies based on viewing history.

### 10. Natural Language Processing

- Chatbots.
- Language translation.
- Sentiment analysis.
- Text summarisation.
- Speech recognition.
- Email classification.

**Example:** Chatbots understanding user questions and generating responses.

## 2.3 Benefits of Machine Learning

1. Automates repetitive tasks.
2. Improves prediction and decision-making.
3. Identifies hidden patterns in data.
4. Supports real-time analysis.
5. Improves operational efficiency.
6. Helps reduce costs.

## 2.4 Challenges of Machine Learning

1. Requires suitable and sufficient data.
2. Poor-quality data affects performance.
3. Complex models may require powerful hardware.
4. Privacy and security must be considered.
5. Models require monitoring and maintenance.
6. Incorrect predictions can affect decisions.

---

# 3. AI vs ML vs Data Science

## 3.1 Introduction

Artificial Intelligence, Machine Learning, and Data Science are related fields used to develop intelligent systems and analyse data. However, their objectives and approaches are different.

## 3.2 Difference Between AI, ML and Data Science

| Comparison | Artificial Intelligence (AI) | Machine Learning (ML) | Data Science (DS) |
|---|---|---|---|
| Definition | Creates systems capable of intelligent behaviour. | Enables systems to learn patterns from data. | Extracts useful insights from data. |
| Main Goal | Intelligent actions and automation. | Learning and prediction. | Data analysis and decision-making. |
| Focus | Reasoning and problem-solving. | Pattern recognition and prediction. | Data collection, processing and interpretation. |
| Approach | Rules, algorithms, ML and reasoning. | Training algorithms using data. | Statistics, programming and ML. |
| Techniques | Robotics, expert systems, NLP. | Regression, classification, clustering. | Statistical analysis, data mining and visualisation. |
| Output | Intelligent systems and actions. | Predictions and trained models. | Reports, insights and predictions. |
| Example | Intelligent robot. | Spam detection model. | Customer purchase analysis. |

## 3.3 Relationship Between AI, ML and Data Science

| Concept | Relationship |
|---|---|
| AI and ML | Machine Learning is a subset of Artificial Intelligence. |
| ML and Data Science | ML is one of the techniques used in Data Science. |
| AI and Data Science | Data Science can use AI techniques to analyse data. |

**Important Points:**

- AI focuses on creating intelligent systems.
- ML focuses on learning patterns from data.
- Data Science focuses on extracting useful information from data.

---

# 4. Traditional Programming vs Machine Learning Paradigm

## 4.1 Introduction

Traditional Programming uses manually written rules and instructions, whereas Machine Learning learns patterns from data to make predictions.

## 4.2 Difference Between Traditional Programming and Machine Learning

| Comparison | Traditional Programming | Machine Learning |
|---|---|---|
| Definition | Uses manually written instructions. | Learns patterns from data. |
| Input | Data and program rules. | Training data and learning algorithm. |
| Working Principle | Follows predefined conditions. | Learns relationships from examples. |
| Rule Creation | Programmer creates rules. | Algorithm learns patterns. |
| Learning Ability | Does not automatically learn from examples. | Can improve through retraining. |
| Adaptability | Requires code modification. | Can adapt through updated training. |
| Best Suited For | Clearly defined problems. | Complex pattern-recognition problems. |
| Examples | Calculator, billing system. | Spam detection, face recognition. |

## 4.3 Traditional Programming Paradigm

Traditional Programming is a method in which programmers manually define the rules required to solve a problem.

**Working Formula:**

`Input Data + Program Rules = Output`

### Working Steps

1. Programmer writes the instructions.
2. Input data is provided.
3. Computer executes predefined rules.
4. Program produces the output.

### Example: Even or Odd Detection

```python
number = 10

if number % 2 == 0:
    print("Even Number")
else:
    print("Odd Number")
```

**Output:**

```text
Even Number
```

The programmer defines the condition, and the computer follows it.

## 4.4 Machine Learning Paradigm

Machine Learning allows computers to learn patterns from training data instead of relying entirely on manually written rules.

**Working Formula:**

`Training Data + Learning Algorithm = Trained Model`

`New Input + Trained Model = Prediction`

### Working Steps

1. Collect relevant data.
2. Preprocess the dataset.
3. Select an algorithm.
4. Train the model.
5. Evaluate its performance.
6. Provide new input.
7. Generate predictions.

### Example: Spam Detection

1. Collect labelled emails.
2. Train the algorithm using Spam and Not Spam examples.
3. The model learns patterns.
4. Provide a new email.
5. The model predicts its category.

## 4.5 When to Use Each Approach?

| Problem | Suitable Approach |
|---|---|
| Mathematical calculations | Traditional Programming |
| Salary calculation using fixed rules | Traditional Programming |
| Spam detection | Machine Learning |
| Face recognition | Machine Learning |
| Electricity bill generation | Traditional Programming |
| House price prediction | Machine Learning |
| Fraud detection | Machine Learning |
| Number sorting | Traditional Programming |

## 4.6 Conclusion

Traditional Programming is suitable for problems with clearly defined rules. Machine Learning is more useful when patterns are complex and difficult to define manually.

---

# 5. Real-World Engineering Applications of Machine Learning

## 5.1 Introduction

Machine Learning helps engineers analyse data, automate processes, improve efficiency, predict failures, and develop intelligent systems.

## 5.2 Applications in Different Engineering Fields

### 1. Computer Engineering

- Cybersecurity and malware detection.
- Software defect prediction.
- Face and object recognition.
- Chatbots and NLP.
- Recommendation systems.

**Example:** Detecting suspicious network traffic using an ML model.

### 2. Mechanical Engineering

- Predictive maintenance.
- Fault detection in motors.
- Manufacturing quality inspection.
- Industrial robotics.
- Equipment failure prediction.

**Example:** Analysing vibration and temperature data to predict machine failure.

### 3. Electrical Engineering

- Electricity demand forecasting.
- Power consumption prediction.
- Electrical fault detection.
- Smart grid management.
- Solar and wind energy forecasting.

**Example:** Predicting future electricity demand using historical consumption.

### 4. Civil Engineering

- Structural health monitoring.
- Construction cost estimation.
- Traffic prediction.
- Road damage detection.
- Material strength prediction.

**Example:** Analysing bridge sensor data to identify unusual structural behaviour.

### 5. Electronics and Communication Engineering

- Signal classification.
- Speech recognition.
- Wireless network optimisation.
- Smart sensors.
- IoT applications.

**Example:** Optimising communication networks using traffic analysis.

### 6. Biomedical Engineering

- Medical image classification.
- ECG signal analysis.
- Patient health monitoring.
- Disease prediction.
- Smart medical devices.

**Example:** Analysing ECG signals to identify abnormal heart activity.

## 5.3 Important Engineering Applications

| Application | Description | Example |
|---|---|---|
| Predictive Maintenance | Predicts equipment failures. | Motor failure prediction |
| Fault Detection | Identifies abnormal system behaviour. | Electrical circuit faults |
| Quality Control | Identifies product defects. | Camera-based inspection |
| Robotics | Supports intelligent robot behaviour. | Industrial robots |
| Energy Optimisation | Improves energy usage. | Smart energy systems |
| Computer Vision | Analyses images and videos. | Object recognition |
| Traffic Prediction | Estimates traffic conditions. | Traffic management |
| Cybersecurity | Detects cyber threats. | Intrusion detection |

## 5.4 Benefits

- Automation of engineering tasks.
- Improved efficiency and accuracy.
- Reduced operational costs.
- Predictive maintenance.
- Real-time monitoring.
- Better decision-making.

## 5.5 Challenges

- Data quality and availability.
- Computational requirements.
- Privacy and security.
- Model reliability.
- Integration with existing systems.
- Continuous monitoring and maintenance.

---

# 6. Types of Machine Learning

## 6.1 Introduction

Machine Learning is divided into four major types based on how an algorithm learns from data.

1. Supervised Learning
2. Unsupervised Learning
3. Semi-Supervised Learning
4. Reinforcement Learning

## 6.2 Comparison of Learning Types

| Type | Training Data | Learning Method | Main Objective |
|---|---|---|---|
| Supervised | Labelled data | Learns from input-output examples. | Predict outputs. |
| Unsupervised | Unlabelled data | Discovers hidden patterns. | Find groups and relationships. |
| Semi-Supervised | Labelled and unlabelled data | Combines both data types. | Learn with limited labels. |
| Reinforcement | Environment interaction | Learns through rewards and penalties. | Maximise rewards. |

## 6.3 Supervised Learning

**Definition:** Supervised Learning is a type of ML in which the model is trained using labelled data containing input features and their correct outputs.

The model learns the relationship between inputs and outputs and predicts results for new data.

**Working Formula:**

`Input Data + Correct Labels → Algorithm → Trained Model`

### Working Steps

1. Collect labelled data.
2. Separate input features and target labels.
3. Select a suitable algorithm.
4. Train the model.
5. Evaluate the model.
6. Predict outputs for new data.

### Example: House Price Prediction

| Area (sq. ft.) | Bedrooms | Price |
|---:|---:|---:|
| 800 | 2 | ₹30,00,000 |
| 1000 | 2 | ₹40,00,000 |
| 1200 | 3 | ₹50,00,000 |
| 1500 | 3 | ₹65,00,000 |

The model learns from the labelled examples to estimate the price of a new house.

### Types of Supervised Learning

**A. Classification**

Classification predicts discrete categories or class labels.

Examples:

- Spam or Not Spam.
- Fraudulent or Legitimate.
- Pass or Fail.
- Disease or No Disease.

Common algorithms:

- Logistic Regression.
- Decision Tree.
- Random Forest.
- K-Nearest Neighbours.
- Support Vector Machine.
- Naive Bayes.

**B. Regression**

Regression predicts continuous numerical values.

Examples:

- House prices.
- Temperature.
- Sales.
- Salary.
- Electricity demand.

Common algorithms:

- Linear Regression.
- Polynomial Regression.
- Decision Tree Regression.
- Random Forest Regression.
- Support Vector Regression.

### Advantages

1. Uses known examples for learning.
2. Performance can be evaluated using actual labels.
3. Supports classification and regression.
4. Useful for many real-world applications.

### Limitations

1. Requires labelled data.
2. Data labelling can be expensive.
3. Incorrect labels affect performance.
4. May suffer from overfitting.

## 6.4 Unsupervised Learning

**Definition:** Unsupervised Learning trains a model using unlabelled data. The algorithm independently discovers patterns, similarities, and relationships.

**Working Formula:**

`Unlabelled Data → Algorithm → Hidden Patterns`

### Example: Customer Segmentation

A shopping company groups customers based on spending and purchasing behaviour without predefined customer labels.

### Types of Unsupervised Learning

**A. Clustering**

Groups similar data points together.

Examples:

- Customer segmentation.
- Document grouping.
- Image segmentation.

Algorithms:

- K-Means.
- Hierarchical Clustering.
- DBSCAN.
- Gaussian Mixture Models.

**B. Association**

Discovers relationships between frequently occurring items.

Example: Customers who buy bread may also frequently buy butter.

Algorithms:

- Apriori.
- FP-Growth.
- Eclat.

**C. Dimensionality Reduction**

Reduces the number of features while preserving useful information.

Algorithms:

- PCA.
- t-SNE.
- UMAP.

### Advantages

1. Does not require labelled data.
2. Discovers hidden patterns.
3. Useful for exploring datasets.
4. Helps identify groups and relationships.

### Limitations

1. Results may be difficult to interpret.
2. No predefined labels for straightforward accuracy measurement.
3. Selecting the correct number of clusters can be difficult.
4. Results depend on algorithm and data quality.

## 6.5 Semi-Supervised Learning

**Definition:** Semi-Supervised Learning uses a small amount of labelled data together with a large amount of unlabelled data.

It is useful when labelling data is expensive or time-consuming.

**Working Formula:**

`Small Labelled Dataset + Large Unlabelled Dataset → Model`

### Working Steps

1. Collect a small labelled dataset.
2. Collect a larger unlabelled dataset.
3. Learn initial patterns from labelled examples.
4. Use unlabelled data to improve learning.
5. Train the model using both datasets.
6. Predict outputs for new data.

### Example: Medical Image Classification

A hospital has thousands of X-ray images, but only a small number have been labelled by medical experts. Semi-supervised learning uses both labelled and unlabelled images during training.

### Applications

- Medical image classification.
- Speech recognition.
- Text classification.
- Image recognition.
- Document categorisation.

### Advantages

1. Requires fewer labelled examples.
2. Uses available unlabelled data.
3. Reduces manual labelling effort.
4. Useful when expert annotation is expensive.

### Limitations

1. Incorrect assumptions about unlabelled data can affect predictions.
2. Poor-quality labels reduce performance.
3. Training can be more complex.
4. Unlabelled data may not match the target task.

## 6.6 Reinforcement Learning

**Definition:** Reinforcement Learning is a type of ML in which an agent learns by interacting with an environment and receiving rewards or penalties for its actions.

The goal is to learn a strategy that maximises cumulative rewards.

### Important Components

| Component | Meaning | Example |
|---|---|---|
| Agent | Learner or decision-maker. | Robot |
| Environment | Surroundings in which the agent operates. | Maze |
| State | Current situation. | Robot's position |
| Action | Decision taken. | Move left |
| Reward | Feedback received. | Points for reaching destination |
| Policy | Strategy for selecting actions. | Choosing a route |

### Working Steps

1. Agent observes the environment.
2. Agent selects an action.
3. Environment responds.
4. Agent receives a reward or penalty.
5. Agent updates its learning.
6. Process repeats to improve the strategy.

**Working Formula:**

`Agent → Action → Environment → Reward / Penalty → Learning`

### Example: Robot Navigation

A robot learns to move through a maze.

- Agent: Robot.
- Environment: Maze.
- State: Current position.
- Action: Move left, right, forward or backward.
- Reward: Reaching the destination.
- Penalty: Hitting obstacles.

### Types of Feedback

- **Positive Reinforcement:** Rewards desirable actions.
- **Negative Reinforcement:** Encourages actions that remove or avoid an undesirable condition.

Negative reinforcement is different from punishment.

### Common Algorithms

- Q-Learning.
- Deep Q-Network (DQN).
- SARSA.
- Policy Gradient.
- Actor-Critic.

### Applications

- Robotics.
- Game playing.
- Autonomous vehicle research.
- Traffic signal control.
- Industrial optimisation.
- Resource allocation.

### Advantages

1. Learns through interaction.
2. Does not require a correct label for every situation.
3. Supports sequential decision-making.
4. Adapts through experience.

### Limitations

1. Requires many interactions.
2. Training can be expensive.
3. Reward design is challenging.
4. Unsafe exploration can be problematic.

## 6.7 Comparison of All Four Learning Types

| Comparison | Supervised | Unsupervised | Semi-Supervised | Reinforcement |
|---|---|---|---|---|
| Data | Labelled | Unlabelled | Both | Interaction |
| Learning | Correct examples | Hidden patterns | Limited labels | Trial and error |
| Feedback | Actual labels | No labels | Partial labels | Rewards |
| Main Tasks | Classification, regression | Clustering, association | Prediction | Decision-making |
| Example | Spam detection | Customer grouping | Medical images | Robot navigation |

---

# 7. Models of Machine Learning

## 7.1 Introduction

A **Machine Learning Model** is a mathematical or computational representation of patterns learned from data. It uses these patterns to make predictions, classify information, identify groups, or support decisions.

Important model categories include:

1. Geometric Models.
2. Probabilistic Models.
3. Logical Models.
4. Grouping Models.
5. Grading Models.
6. Parametric Models.
7. Non-Parametric Models.

## 7.2 Geometric Models

**Definition:** Geometric Models represent data as points in a feature space and use distances, directions, boundaries, and angles to identify patterns.

### Working

1. Represent data points using their features.
2. Calculate distances or geometrical relationships.
3. Identify similarities or decision boundaries.
4. Use these relationships for prediction or classification.

**Example:** KNN identifies nearby data points to classify a new observation.

**Common Models:**

- K-Nearest Neighbours.
- Support Vector Machine.
- Perceptron.

**Applications:** Face recognition, pattern classification and image analysis.

**Advantages:** Useful for similarity-based learning and classification.

**Limitations:** Can be sensitive to feature scaling and high-dimensional data.

## 7.3 Probabilistic Models

**Definition:** Probabilistic Models use probability theory to represent uncertainty and estimate the likelihood of different outcomes.

### Bayes' Theorem

\[
P(A|B)=\frac{P(B|A)\times P(A)}{P(B)}
\]

Where:

- P(A|B): Probability of A given B.
- P(B|A): Probability of B given A.
- P(A): Prior probability of A.
- P(B): Probability of B.

**Example:** A spam classifier estimates the probability that an email belongs to the Spam category.

**Common Models:**

- Naive Bayes.
- Bayesian Networks.
- Gaussian Mixture Models.
- Hidden Markov Models.

**Applications:** Spam detection, medical diagnosis support, weather forecasting and fraud detection.

**Advantages:** Handles uncertainty and provides probability-based predictions.

**Limitations:** Some models depend on assumptions about probability distributions.

## 7.4 Logical Models

**Definition:** Logical Models represent knowledge using rules, conditions, and decision structures.

### Example

```python
marks = 75
attendance = 80

if marks >= 40 and attendance >= 75:
    print("Pass")
else:
    print("Fail")
```

**Output:**

```text
Pass
```

**Common Models:**

- Decision Trees.
- Rule-Based Learning.
- Rule Induction.
- Inductive Logic Programming.

**Applications:** Medical decision support, fault diagnosis and eligibility classification.

**Advantages:** Easy to understand and explain.

**Limitations:** Complex rules may be difficult to manage.

## 7.5 Grouping Models

**Definition:** Grouping Models organise data into clusters based on similarities between observations.

### Example: Customer Segmentation

A shopping company groups customers according to spending patterns.

- Low-spending customers.
- Medium-spending customers.
- High-spending customers.

**Common Models:**

- K-Means.
- Hierarchical Clustering.
- DBSCAN.
- Gaussian Mixture Models.

**Applications:** Customer segmentation, document grouping and image segmentation.

**Advantages:** Finds hidden groups without predefined labels.

**Limitations:** Selecting the correct number of groups can be difficult.

## 7.6 Grading Models

**Definition:** Grading Models assign scores, grades, or rankings to observations based on their characteristics or predicted performance.

Here, grading refers to scoring and ranking models.

### Example

| Student | Marks | Grade |
|---|---:|---|
| A | 90 | A |
| B | 78 | B |
| C | 65 | C |
| D | 45 | D |

**Common Techniques:**

- Linear Scoring Models.
- Learning to Rank.
- Regression-Based Scoring.
- Weighted Scoring Systems.

**Applications:** Student evaluation, credit scoring, product ranking and search ranking.

**Advantages:** Supports comparison and prioritisation.

**Limitations:** Incorrect scoring criteria can produce unfair results.

## 7.7 Parametric Models

**Definition:** Parametric Models assume a specific mathematical structure and represent the learned relationship using a fixed number of parameters.

The number of parameters does not normally increase with the amount of training data.

### Example: Linear Regression

\[
Y=b_0+b_1X
\]

The model learns two parameters: intercept and slope.

**Examples:**

- Linear Regression.
- Logistic Regression.
- Naive Bayes.

**Advantages:**

1. Generally faster to train.
2. Requires fewer parameters.
3. Often easier to interpret.
4. Can work well with limited data when assumptions are suitable.

**Limitations:**

1. Depends on model assumptions.
2. May not capture complex patterns.
3. Incorrect assumptions can reduce accuracy.

## 7.8 Non-Parametric Models

**Definition:** Non-Parametric Models do not assume a fixed mathematical form with a predetermined number of parameters. Their complexity can grow with the training data.

### Example: K-Nearest Neighbours

KNN predicts an output by examining nearby training observations.

**Examples:**

- K-Nearest Neighbours.
- Decision Trees.
- DBSCAN.
- Kernel Regression.

**Advantages:**

1. Flexible model structure.
2. Can capture complex relationships.
3. Makes fewer assumptions about the data distribution.

**Limitations:**

1. May require more data.
2. Can require more computational resources.
3. May overfit if model complexity is not controlled.

## 7.9 Parametric vs Non-Parametric Models

| Parametric Models | Non-Parametric Models |
|---|---|
| Use a fixed mathematical structure. | Use a flexible structure. |
| Have a fixed number of parameters. | Complexity can grow with data. |
| Make stronger assumptions. | Make fewer assumptions about functional form. |
| Often faster to train. | May require more computation. |
| Example: Linear Regression. | Example: KNN. |

---

# 8. Introduction to Feature Engineering

## 8.1 Definition

**Feature Engineering** is the process of selecting, creating, modifying, and transforming input variables to improve the performance of Machine Learning models.

It converts raw data into useful features that help algorithms identify meaningful patterns.

## 8.2 Why is Feature Engineering Important?

1. Improves model performance.
2. Removes irrelevant information.
3. Makes raw data suitable for algorithms.
4. Reduces unnecessary complexity.
5. Helps models identify meaningful patterns.
6. Supports better predictions.

## 8.3 Feature Engineering Process

1. Understand the problem.
2. Explore the dataset.
3. Identify useful features.
4. Handle missing values.
5. Encode categorical variables.
6. Scale numerical variables where needed.
7. Create or select features.
8. Evaluate the transformed dataset.

## 8.4 Types of Features

| Feature Type | Description | Example |
|---|---|---|
| Numerical | Measurable quantities. | Age, salary |
| Categorical | Represents categories. | City, product type |
| Ordinal | Categories with meaningful order. | Low, Medium, High |
| Binary | Has two possible values. | Yes/No |
| Text | Contains textual information. | Reviews, emails |
| Date and Time | Represents date or time. | Day, month, year |

## 8.5 Feature Engineering Techniques

| Technique | Purpose | Example |
|---|---|---|
| Missing Value Imputation | Replaces missing values. | Median age |
| One-Hot Encoding | Converts categories into binary columns. | City categories |
| Label Encoding | Assigns numerical labels. | Low = 0, High = 1 |
| Normalisation | Scales values into a range. | Values between 0 and 1 |
| Standardisation | Converts values to zero mean and unit variance. | Scaling age and salary |
| Log Transformation | Reduces positive skewness. | Income transformation |
| Feature Selection | Selects important features. | Removing irrelevant columns |
| Feature Creation | Creates new features. | Age from date of birth |
| Dimensionality Reduction | Reduces feature count. | PCA and LDA |

## 8.6 Advantages

- Improves prediction performance.
- Removes redundant information.
- Reduces computational complexity.
- Improves data quality.
- Helps identify useful patterns.

## 8.7 Challenges

- Requires domain knowledge.
- Can be time-consuming.
- Incorrect transformations may remove useful information.
- Too many features can increase complexity.
- Must be performed carefully to avoid data leakage.

---

# 9. Feature Transformation

## 9.1 Definition

**Feature Transformation** converts existing features into a different mathematical representation or scale to make them more suitable for Machine Learning algorithms.

It can change the scale, distribution, encoding, or dimensionality of data.

## 9.2 Why is Feature Transformation Required?

1. Features may have different numerical ranges.
2. Some algorithms are sensitive to feature scales.
3. Data may have skewed distributions.
4. Categorical variables may require numerical encoding.
5. High-dimensional data can increase computational complexity.

## 9.3 Common Feature Transformation Techniques

| Technique | Purpose | Example |
|---|---|---|
| Normalisation | Scales values into a fixed range. | Min-Max Scaling |
| Standardisation | Converts data to zero mean and unit variance. | Z-score |
| Log Transformation | Reduces skewness. | Income values |
| Encoding | Converts categories into numerical form. | One-Hot Encoding |
| Polynomial Transformation | Creates higher-order features. | x² |
| Power Transformation | Changes data distribution. | Box-Cox |
| Dimensionality Reduction | Reduces feature count. | PCA, LDA |

### Normalisation Formula

\[
X'=\frac{X-X_{\min}}{X_{\max}-X_{\min}}
\]

### Standardisation Formula

\[
Z=\frac{X-\mu}{\sigma}
\]

Where:

- X = Original value.
- μ = Mean.
- σ = Standard deviation.
- Z = Standardised value.

---

# 10. Dimensionality Reduction

## 10.1 Definition

**Dimensionality Reduction** is the process of reducing the number of input features while preserving as much useful information as possible.

A dataset containing a large number of features is called high-dimensional data.

### Example

A dataset containing 100 features may be transformed into 10 important components, reducing its dimensionality.

## 10.2 Need for Dimensionality Reduction

1. Reduces computational complexity.
2. Improves data visualisation.
3. Removes redundant information.
4. Can reduce noise.
5. Improves model efficiency.
6. May help reduce overfitting.
7. Makes high-dimensional data easier to analyse.

## 10.3 Types of Dimensionality Reduction

### A. Feature Selection

Feature Selection selects a subset of the original features without creating new features.

**Example:**

Original features:

`Age, Salary, Location, House Area, Customer ID, Purchase Amount`

Selected features:

`Age, Salary, House Area, Purchase Amount`

Common methods:

- Filter Methods.
- Wrapper Methods.
- Embedded Methods.
- Correlation-Based Selection.

### B. Feature Extraction

Feature Extraction transforms original features into a smaller set of new features or components.

**Example:**

Original features:

`Feature 1, Feature 2, Feature 3, Feature 4`

Transformed features:

`Component 1, Component 2`

Common techniques:

- PCA.
- LDA.
- Autoencoders.
- Independent Component Analysis.

## 10.4 Feature Selection vs Feature Extraction

| Feature Selection | Feature Extraction |
|---|---|
| Selects original features. | Creates new features. |
| Retains selected variables. | Transforms original variables. |
| Usually easier to interpret. | New components may be difficult to interpret. |
| Removes irrelevant features. | Reduces dimensions through transformation. |
| Example: Filter Methods. | Example: PCA and LDA. |

---

# 11. Principal Component Analysis (PCA)

## 11.1 Definition

**Principal Component Analysis (PCA)** is an unsupervised linear dimensionality reduction technique that transforms correlated numerical features into a smaller set of uncorrelated variables called principal components.

The first principal component captures the maximum possible variance. Each subsequent component captures the maximum remaining variance while being orthogonal to the previous components.

## 11.2 Objectives of PCA

1. Reduce the number of features.
2. Preserve maximum possible variance.
3. Reduce redundancy.
4. Simplify complex datasets.
5. Improve visualisation.
6. Reduce computational complexity.

## 11.3 Important Terminologies

| Term | Meaning |
|---|---|
| Feature | Original input variable. |
| Variance | Measures how much a feature varies. |
| Covariance | Measures how two variables change together. |
| Principal Component | New feature formed from original features. |
| Eigenvector | Represents a principal component direction. |
| Eigenvalue | Represents variance captured along an eigenvector. |
| Explained Variance | Amount of total variance captured by a component. |

## 11.4 Working Principle of PCA

### Step 1: Collect the Dataset

Obtain a numerical dataset containing multiple features.

### Step 2: Standardise the Data

Standardisation prevents features with large measurement scales from dominating the analysis.

\[
Z=\frac{X-\mu}{\sigma}
\]

### Step 3: Calculate the Covariance Matrix

For standardised data with n observations:

\[
Cov(X)=\frac{X^TX}{n-1}
\]

### Step 4: Calculate Eigenvalues and Eigenvectors

- Eigenvalues indicate the variance captured by components.
- Eigenvectors indicate component directions.

### Step 5: Sort the Components

Arrange eigenvalues in descending order.

The largest eigenvalue corresponds to the first principal component.

### Step 6: Select Components

Select the required number of components based on explained variance.

### Step 7: Transform the Data

\[
Transformed\ Data=Standardised\ Data\times Selected\ Eigenvectors
\]

The resulting dataset has fewer dimensions.

## 11.5 Explained Variance Ratio

Explained Variance Ratio indicates the proportion of total variance represented by a principal component.

\[
EVR_i=\frac{\lambda_i}{\sum_j\lambda_j}
\]

Where:

- λᵢ = Eigenvalue of component i.
- Sum of eigenvalues = Total variance.

### Example

| Component | Explained Variance |
|---|---:|
| PC1 | 60% |
| PC2 | 25% |
| PC3 | 10% |
| PC4 | 5% |

If PC1 and PC2 are selected:

`Total Explained Variance = 60% + 25% = 85%`

Therefore, the two components preserve 85% of the original variance.

## 11.6 Python Implementation of PCA

```python
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Display explained variance
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("Total Explained Variance:")
print(sum(pca.explained_variance_ratio_))

# Visualise reduced data
plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - Iris Dataset")

plt.show()
```

### Explanation

1. Load the Iris dataset.
2. Standardise input features.
3. Create a PCA model with two components.
4. Transform the original data.
5. Display explained variance.
6. Visualise the reduced dataset.

## 11.7 Applications of PCA

- Image compression.
- Face recognition.
- Data visualisation.
- Noise reduction.
- Bioinformatics.
- Financial analysis.
- Feature extraction.

## 11.8 Advantages of PCA

1. Reduces dimensionality.
2. Preserves maximum variance for selected linear components.
3. Produces uncorrelated principal components.
4. Improves visualisation.
5. Can reduce computational complexity.

## 11.9 Limitations of PCA

1. Does not use class labels.
2. Components may be difficult to interpret.
3. Captures linear relationships.
4. Can be sensitive to outliers.
5. Some information may be lost.
6. Scaling is important when features have different measurement units.

---

# 12. Linear Discriminant Analysis (LDA)

## 12.1 Definition

**Linear Discriminant Analysis (LDA)** is a supervised dimensionality reduction and classification technique that uses class labels to find a lower-dimensional representation of data.

It aims to maximise separation between different classes while minimising variation within each class.

Unlike PCA, LDA uses class labels during dimensionality reduction.

## 12.2 Objectives of LDA

1. Reduce data dimensionality.
2. Maximise separation between classes.
3. Minimise variation within each class.
4. Improve classification performance.
5. Identify discriminative features.

## 12.3 Important Terminologies

| Term | Meaning |
|---|---|
| Class | Category to which a data point belongs. |
| Mean Vector | Average feature values for a class. |
| Within-Class Scatter | Variation within the same class. |
| Between-Class Scatter | Separation between class means. |
| Discriminant Function | Linear combination of features used for class separation. |
| Discriminant Component | New feature representing a discriminative direction. |

## 12.4 Working Principle of LDA

### Step 1: Collect Labelled Data

Obtain input features and corresponding class labels.

### Step 2: Calculate Class Mean Vectors

Calculate the mean of each feature for every class.

### Step 3: Calculate Within-Class Scatter

Measure variation among observations belonging to the same class.

### Step 4: Calculate Between-Class Scatter

Measure separation between different class means.

### Step 5: Find Discriminant Directions

Identify directions that maximise between-class variation relative to within-class variation.

### Step 6: Select Components

The maximum number of LDA components is:

\[
Maximum\ Components=\min(Number\ of\ Features,C-1)
\]

Where C is the number of classes.

**Example:**

For five features and three classes:

\[
\min(5,3-1)=2
\]

Therefore, a maximum of two discriminant components can be produced.

### Step 7: Transform the Data

Project the original data onto the selected discriminant directions.

## 12.5 Mathematical Objective of LDA

LDA maximises the ratio of between-class scatter to within-class scatter.

\[
J(w)=\frac{w^TS_Bw}{w^TS_Ww}
\]

Where:

- w = Projection direction.
- SB = Between-class scatter matrix.
- SW = Within-class scatter matrix.
- J(w) = Class separation measure.

## 12.6 Python Implementation of LDA

```python
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply LDA
lda = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)

# Display explained variance ratio
print("Explained Variance Ratio:")
print(lda.explained_variance_ratio_)

# Visualise reduced data
plt.figure(figsize=(8, 6))

plt.scatter(
    X_lda[:, 0],
    X_lda[:, 1],
    c=y
)

plt.xlabel("Linear Discriminant 1")
plt.ylabel("Linear Discriminant 2")
plt.title("LDA - Iris Dataset")

plt.show()
```

### Explanation

1. Load the Iris dataset and its class labels.
2. Standardise input features.
3. Create an LDA model with two components.
4. Fit the model using features and labels.
5. Transform the original data.
6. Display explained variance information.
7. Visualise the transformed data.

## 12.7 Applications of LDA

- Face recognition.
- Medical classification.
- Pattern recognition.
- Document classification.
- Customer classification.
- Image recognition.
- Bioinformatics.

## 12.8 Advantages of LDA

1. Uses class labels during feature extraction.
2. Maximises separation between classes.
3. Reduces dimensionality.
4. Can improve classification performance.
5. Provides a linear and relatively interpretable projection.

## 12.9 Limitations of LDA

1. Requires labelled data.
2. Assumes classes can be separated using linear combinations of features.
3. Relies on assumptions about class distributions and covariance.
4. May be affected by outliers and multicollinearity.
5. Cannot produce more than C - 1 components for C classes.

---

# 13. Difference Between PCA and LDA

PCA and LDA are dimensionality reduction techniques with different objectives.

| Comparison | PCA | LDA |
|---|---|---|
| Full Form | Principal Component Analysis | Linear Discriminant Analysis |
| Learning Type | Unsupervised | Supervised |
| Class Labels | Not required | Required |
| Main Objective | Maximises variance. | Maximises class separation. |
| Approach | Finds directions with maximum variance. | Finds directions with maximum discrimination. |
| Focus | Overall data variation. | Separation between classes. |
| Components | Principal Components. | Linear Discriminants. |
| Maximum Components | At most the number of original features. | At most min(features, classes - 1). |
| Main Application | Data compression and visualisation. | Classification and class separation. |

## 13.1 When to Use PCA and LDA?

| Situation | Suitable Technique | Reason |
|---|---|---|
| Dataset has no class labels. | PCA | Does not require labels. |
| Preserve maximum variance. | PCA | Finds high-variance directions. |
| Separate known classes. | LDA | Uses class information. |
| Explore high-dimensional data. | PCA | Supports visualisation. |
| Improve class discrimination. | LDA | Finds discriminative directions. |

### Important Difference

- **PCA:** Focuses on preserving maximum variance, regardless of class labels.
- **LDA:** Focuses on separating known classes using labelled data.

---

# 14. Overall Summary

| Topic | Main Concept | Example |
|---|---|---|
| Geometric Models | Use distances and geometrical relationships. | KNN, SVM |
| Probabilistic Models | Use probability to estimate outcomes. | Naive Bayes |
| Logical Models | Use rules and decision structures. | Decision Tree |
| Grouping Models | Group similar observations. | K-Means |
| Grading Models | Assign scores and rankings. | Learning to Rank |
| Parametric Models | Use a fixed number of parameters. | Linear Regression |
| Non-Parametric Models | Use flexible structures. | KNN |
| Feature Engineering | Creates and improves useful features. | Feature creation |
| Feature Transformation | Changes feature representation or scale. | Standardisation |
| Dimensionality Reduction | Reduces feature count. | PCA, LDA |
| PCA | Preserves maximum variance. | Unsupervised reduction |
| LDA | Maximises class separation. | Supervised reduction |

## 14.1 Important Points to Remember

1. Machine Learning enables computers to learn patterns from data.
2. AI is the broader field that includes Machine Learning.
3. Data Science extracts useful information from data.
4. Supervised Learning uses labelled data.
5. Unsupervised Learning discovers patterns in unlabelled data.
6. Semi-Supervised Learning uses both labelled and unlabelled data.
7. Reinforcement Learning learns through rewards and penalties.
8. Geometric models use distances and decision boundaries.
9. Probabilistic models use probability theory.
10. Logical models use rules and decision structures.
11. Grouping models identify similar observations.
12. Grading models assign scores and rankings.
13. Parametric models use a fixed number of parameters.
14. Non-Parametric models have flexible structures.
15. Feature Engineering improves the quality of input features.
16. Feature Transformation changes feature representation.
17. Dimensionality Reduction reduces the number of features.
18. PCA maximises variance without using class labels.
19. LDA uses class labels to maximise class separation.
20. PCA and LDA are useful for reducing high-dimensional data.
