Introduction to Machine Learning

1. What is Machine Learning?

1.1 Definition

Machine Learning (ML) is a branch of Artificial Intelligence (AI) that enables computers to learn patterns from data and use those patterns to make predictions or decisions without being explicitly programmed with every rule.

Instead of manually writing instructions for every possible situation, we provide data to the machine, and it learns the underlying relationships and patterns.

The term Machine Learning was popularised by Arthur Samuel in 1959.

1.2 Simple Real-World Example

Spam Email Detection

Consider an email spam detection system.

Traditional programming requires manually writing rules to identify spam emails.

In Machine Learning, we provide thousands of emails labelled as Spam or Not Spam.

The ML algorithm analyses these examples and identifies common patterns.

After training, the model can predict whether a new email is spam or legitimate.

Example:

Email Content

Expected Classification

Congratulations! You won a lottery.

Spam

Your bank statement is ready.

Not Spam

Claim your free gift now!

Spam

Your meeting is scheduled for tomorrow.

Not Spam

The model learns from these examples and applies its knowledge to classify previously unseen emails.

1.3 Formal Definition of Machine Learning

According to Tom Mitchell (1997), a computer program is said to learn from experience (E) with respect to some task (T) and performance measure (P) if its performance at task T, as measured by P, improves with experience E.

In simple terms:

A machine learning system improves its ability to perform a task by learning from previous experience and data.

Example: Spam Email Classification

Component

Meaning

Example

Task (T)

What the system needs to perform

Classifying emails

Experience (E)

Data or examples used for learning

Previously labelled emails

Performance (P)

How well the system performs

Percentage of correctly classified emails

1.4 Important Terminologies in Machine Learning

Understanding the following terms is essential before studying Machine Learning algorithms.

1. Dataset

A dataset is a collection of data used to train, validate, and test a Machine Learning model.

Example: A collection of house records containing area, location, number of rooms, and prices.

2. Features (Input Variables)

Features are the measurable properties or characteristics given to a Machine Learning model as input.

Examples:

House area

Number of bedrooms

Location

Age of the building

3. Label (Target Variable)

A label is the output or answer that a supervised Machine Learning model learns to predict.

Example: House price is the target variable when predicting property prices.

4. Model

A model is the mathematical representation of patterns and relationships learned from training data.

It uses the learned patterns to make predictions or decisions on new data.

5. Training

Training is the process in which a Machine Learning algorithm learns patterns and relationships from the training dataset.

6. Testing

Testing is the process of evaluating a trained model using unseen data to measure how well it performs on new examples.

7. Algorithm

An algorithm is the learning procedure used to identify patterns in data and build a Machine Learning model.

Examples:

Linear Regression

Decision Tree

K-Nearest Neighbours (KNN)

Random Forest

Support Vector Machine (SVM)

1.5 Types of Machine Learning

Machine Learning is mainly classified into four major types based on how the system learns from data.

Type

Learning Approach

Examples

Supervised Learning

Learns from labelled data

House price prediction, spam detection

Unsupervised Learning

Finds patterns in unlabelled data

Customer segmentation, clustering

Semi-Supervised Learning

Learns using a small amount of labelled data and a large amount of unlabelled data

Medical image analysis

Reinforcement Learning

Learns through actions, rewards, and penalties

Robotics, game playing

# Scope of Machine Learning

## 2. Scope of Machine Learning

### 2.1 Introduction

The **Scope of Machine Learning** refers to the wide range of applications, opportunities, technologies, and fields where Machine Learning techniques can be used to solve real-world problems.

Machine Learning has become an important technology because it allows computers to analyse large amounts of data, identify hidden patterns, automate complex tasks, and make intelligent predictions.

It is widely used in healthcare, finance, education, agriculture, cybersecurity, transportation, manufacturing, entertainment, and many other industries.

As the amount of digital data increases, the demand for Machine Learning-based solutions is also growing.

### 2.2 Major Areas of Application of Machine Learning

#### 1. Healthcare and Medical Diagnosis

Machine Learning helps healthcare professionals analyse medical data, identify diseases, and support clinical decision-making.

**Applications:**
- Disease prediction and early detection.
- Medical image analysis using X-rays, CT scans, and MRI scans.
- Patient risk assessment.
- Drug discovery and development.
- Personalised treatment recommendations.
- Patient health monitoring.

**Example:** An ML model can analyse medical images to identify patterns associated with diseases and assist doctors in diagnosis.

#### 2. Finance and Banking

Machine Learning is widely used in financial institutions to analyse transactions, identify suspicious activities, and predict financial trends.

**Applications:**
- Credit risk assessment.
- Fraud detection.
- Stock market trend analysis.
- Loan approval support.
- Customer behaviour analysis.
- Algorithmic trading.

**Example:** Banks use ML models to identify unusual transaction patterns that may indicate fraudulent activity.

#### 3. Education and E-Learning

Machine Learning improves the learning experience by analysing student performance and providing personalised educational support.

**Applications:**
- Personalised learning systems.
- Student performance prediction.
- Automated assessment.
- Recommendation of learning materials.
- Identification of students who may need additional support.
- Intelligent tutoring systems.

**Example:** An online learning platform can recommend courses based on a student's previous learning activities and interests.

#### 4. Agriculture

Machine Learning supports modern agriculture by helping farmers make data-driven decisions and improve productivity.

**Applications:**
- Crop disease detection.
- Crop yield prediction.
- Soil quality analysis.
- Weather and rainfall prediction.
- Smart irrigation systems.
- Pest detection.

**Example:** An ML model can analyse images of plant leaves to identify possible crop diseases.

#### 5. Transportation and Autonomous Vehicles

Machine Learning helps transportation systems become safer, more efficient, and intelligent.

**Applications:**
- Traffic prediction.
- Route optimisation.
- Autonomous vehicle research.
- Driver behaviour monitoring.
- Accident risk prediction.
- Predictive vehicle maintenance.

**Example:** Navigation applications use machine learning techniques to estimate traffic conditions and suggest efficient routes.

#### 6. Cybersecurity

Machine Learning plays an important role in identifying cyber threats by analysing network traffic, system activities, and user behaviour.

**Applications:**
- Malware detection.
- Spam and phishing detection.
- Network intrusion detection.
- Suspicious activity identification.
- Fraudulent login detection.
- Anomaly detection.

**Example:** An ML-based intrusion detection system can learn normal network behaviour and identify unusual traffic patterns.

#### 7. Manufacturing and Industrial Automation

Machine Learning helps industries improve production efficiency, reduce operational costs, and maintain product quality.

**Applications:**
- Predictive maintenance.
- Automated quality inspection.
- Defect detection.
- Production optimisation.
- Equipment failure prediction.
- Industrial robotics.

**Example:** ML models can analyse machine sensor data to predict equipment failures before they occur.

#### 8. E-Commerce and Retail

Online shopping platforms use Machine Learning to understand customer behaviour and improve shopping experiences.

**Applications:**
- Product recommendation systems.
- Customer segmentation.
- Demand forecasting.
- Dynamic pricing.
- Customer purchase prediction.
- Inventory management.

**Example:** E-commerce platforms recommend products based on customers' previous searches, purchases, and browsing behaviour.

#### 9. Entertainment and Media

Machine Learning helps entertainment platforms personalise content and understand user preferences.

**Applications:**
- Movie and music recommendations.
- Video content suggestions.
- Audience behaviour analysis.
- Automatic content classification.
- Speech and facial recognition.

**Example:** Streaming platforms recommend movies and shows based on viewing history and user preferences.

#### 10. Natural Language Processing (NLP)

Machine Learning enables computers to understand, process, and generate human language.

**Applications:**
- Chatbots and virtual assistants.
- Language translation.
- Sentiment analysis.
- Text summarisation.
- Speech recognition.
- Email classification.

**Example:** Chatbots use NLP and ML techniques to understand user questions and generate relevant responses.

# AI vs ML vs Data Science and Traditional Programming vs ML Paradigm

## 3. AI vs ML vs Data Science

### 3.1 Introduction

Artificial Intelligence (AI), Machine Learning (ML), and Data Science are closely related fields in computer science. They are widely used to develop intelligent systems, analyse data, automate tasks, and solve real-world problems.

Although these terms are often used together, they have different objectives, approaches, and applications.

### 3.2 Difference Between AI, ML and Data Science

| Comparison | Artificial Intelligence (AI) | Machine Learning (ML) | Data Science (DS) |
|---|---|---|---|
| Definition | A branch of computer science that focuses on creating intelligent machines. | A subset of AI that enables machines to learn patterns from data. | An interdisciplinary field that extracts meaningful insights from data. |
| Main Goal | To make machines perform tasks requiring human intelligence. | To enable machines to learn and improve from experience. | To analyse data and support decision-making. |
| Focus | Intelligence, reasoning, problem-solving and automation. | Learning patterns, prediction and decision-making. | Data collection, processing, analysis and interpretation. |
| Working Approach | Uses rules, algorithms, ML and other intelligent techniques. | Uses algorithms trained on historical data. | Uses statistics, programming, visualisation and ML techniques. |
| Data Requirement | May or may not require large datasets. | Usually requires data for training. | Requires data for analysis and extracting insights. |
| Techniques | Expert systems, robotics, NLP and ML. | Regression, classification, clustering and neural networks. | Statistical analysis, data mining, visualisation and ML. |
| Output | Intelligent actions and automated decisions. | Predictions, classifications and trained models. | Reports, insights, trends and predictive models. |
| Applications | Virtual assistants, robotics and autonomous systems. | Spam detection, recommendation systems and price prediction. | Business analysis, customer analysis and sales forecasting. |
| Tools | Python, TensorFlow, PyTorch and robotics frameworks. | Scikit-learn, TensorFlow and PyTorch. | Python, R, SQL, Pandas and Tableau. |
| Example | A robot that understands and responds to its environment. | An email system that learns to identify spam. | Analysing customer purchase data to identify buying trends. |
| Relationship | Broad field that includes ML as one of its approaches. | Subset of AI and can be used in Data Science. | Uses ML and AI techniques as part of data analysis. |

### 3.3 Relationship Between AI, ML and Data Science

| Concept | Relationship |
|---|---|
| AI and ML | Machine Learning is a subset of Artificial Intelligence. |
| ML and Data Science | ML is one of the techniques used in Data Science to build predictive models. |
| AI and Data Science | Data Science can use AI techniques to analyse data and generate intelligent insights. |

**Important Points:**

- AI focuses on creating intelligent systems.
- ML focuses on enabling systems to learn from data.
- Data Science focuses on extracting meaningful information from data.
- Machine Learning is a part of AI, but Data Science is a broader interdisciplinary field that can use ML techniques.

---

## 4. Traditional Programming vs Machine Learning Paradigm

### 4.1 Introduction

Traditional Programming and Machine Learning are two different approaches to solving computational problems.

In Traditional Programming, developers manually write rules and instructions to produce the required output.

In Machine Learning, developers provide data and a learning algorithm, allowing the system to identify patterns and generate a model that can make predictions.

### 4.2 Difference Between Traditional Programming and Machine Learning

| Comparison | Traditional Programming | Machine Learning |
|---|---|---|
| Definition | A programming approach in which developers manually write rules and instructions to solve problems. | A programming approach in which systems learn patterns from data to make predictions or decisions. |
| Working Principle | Follows explicitly written rules and logic. | Learns patterns and relationships from training data. |
| Input | Data and manually written program rules. | Training data and a learning algorithm. |
| Process | Input Data + Program Rules = Output. | Training Data + Learning Algorithm = Trained Model. |
| Rule Creation | Rules are created by programmers. | Patterns are learned automatically from data. |
| Learning Ability | Does not automatically learn from new examples. | Can improve through retraining with additional data. |
| Data Requirement | Can work without a training dataset. | Requires suitable data for model training. |
| Adaptability | Changes require programmers to modify the code. | Can adapt by updating or retraining the model. |
| Best Suited For | Problems with clearly defined rules and logic. | Problems where patterns are complex or difficult to define manually. |
| Accuracy | Depends on the correctness of manually written rules. | Depends on data quality, model selection and training. |
| Maintenance | Requires manual modification of program logic. | Requires monitoring, evaluation and sometimes retraining. |
| Examples | Calculator, billing system and sorting program. | Spam detection, face recognition and house price prediction. |

### 4.3 Traditional Programming Paradigm

Traditional Programming is a method in which programmers manually define the rules and logic required to solve a particular problem.

The computer takes input data, processes it using predefined instructions, and generates the expected output.

**Working Formula:**

`Input Data + Program Rules = Output`

**Working Process:**

1. The programmer writes the required instructions and conditions.
2. Input data is provided to the program.
3. The computer executes the predefined rules.
4. The program produces the final output.

**Example: Even or Odd Number Detection**

Consider a program that checks whether a given number is even or odd.

**Python Implementation:**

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

**Explanation:**

- The input number is 10.
- The modulo operator (%) calculates the remainder after division by 2.
- If the remainder is 0, the number is even.
- Otherwise, the number is odd.

Here, the programmer explicitly defines the conditions. The computer simply follows the given instructions.

### 4.4 Machine Learning Paradigm

Machine Learning is an approach in which computers learn patterns and relationships from data instead of depending entirely on manually written rules.

The programmer provides training data and a learning algorithm. The algorithm analyses the data, identifies patterns, and creates a trained model.

The trained model can then make predictions on new and unseen data.

**Working Formula:**

`Training Data + Learning Algorithm = Trained Model`

`New Input + Trained Model = Predicted Output`

**Working Process:**

1. Collect relevant training data.
2. Preprocess and prepare the dataset.
3. Select a suitable Machine Learning algorithm.
4. Train the algorithm using the training dataset.
5. Generate a trained Machine Learning model.
6. Provide new input data to the trained model.
7. Obtain the predicted output.

**Example: Spam Email Detection**

Consider an email classification system that identifies whether an email is spam or not spam.

**Working Process:**

1. Collect thousands of emails.
2. Label each email as Spam or Not Spam.
3. Provide the labelled dataset to a Machine Learning algorithm.
4. The algorithm learns patterns from the emails.
5. A trained model is generated.
6. A new email is given to the trained model.
7. The model predicts whether the new email is Spam or Not Spam.

**Example:**

| Input Email | Predicted Output |
|---|---|
| Congratulations! You won a lottery. | Spam |
| Your bank statement is ready. | Not Spam |
| Claim your free gift now! | Spam |

The model learns from previous examples and uses the learned patterns to classify new emails.

### 4.5 Comparison of Working Paradigms

| Traditional Programming | Machine Learning |
|---|---|
| Input Data | Training Data |
| + Program Rules | + Learning Algorithm |
| ↓ | ↓ |
| Processing | Model Training |
| ↓ | ↓ |
| Output | Trained Model |
| Programmer defines rules manually. | Algorithm learns patterns from data. |

**Traditional Programming:**

`Input Data + Program → Output`

**Machine Learning:**

`Input Data + Expected Output → Learning Algorithm → Trained Model`

After training:

`New Input + Trained Model → Prediction`

### 4.6 When to Use Traditional Programming and Machine Learning?

| Situation | Suitable Approach | Reason |
|---|---|---|
| Calculating salary based on fixed rules | Traditional Programming | Rules are clearly defined. |
| Performing mathematical calculations | Traditional Programming | The logic is known in advance. |
| Detecting spam emails | Machine Learning | Spam patterns can be complex. |
| Recognising human faces | Machine Learning | Requires learning visual patterns. |
| Generating electricity bills | Traditional Programming | Follows predefined calculation rules. |
| Predicting house prices | Machine Learning | Depends on multiple data patterns. |
| Detecting fraudulent transactions | Machine Learning | Unusual patterns can be difficult to define manually. |
| Sorting numbers | Traditional Programming | Clear algorithms and rules are available. |
| Predicting customer behaviour | Machine Learning | Requires identifying patterns in historical data. |

### 4.7 Advantages of Traditional Programming

1. Easy to understand and implement for rule-based problems.
2. Provides predictable results when rules are correctly defined.
3. Does not require large training datasets.
4. Easier to debug when the program logic is simple.
5. Suitable for mathematical calculations and fixed business rules.

### 4.8 Advantages of Machine Learning

1. Learns complex patterns from large datasets.
2. Reduces the need to manually define every rule.
3. Supports prediction and classification tasks.
4. Can improve through additional training and better data.
5. Useful for solving problems involving images, speech, text and complex behaviour.

### 4.9 Limitations of Both Approaches

| Traditional Programming | Machine Learning |
|---|---|
| Difficult to manage when rules become extremely complex. | Requires suitable training data. |
| Cannot automatically discover new patterns. | May produce incorrect predictions. |
| Requires manual rule updates. | Can suffer from overfitting and underfitting. |
| Less suitable for complex pattern recognition. | May require significant computational resources. |

### 4.10 Conclusion

Traditional Programming and Machine Learning are two important approaches to problem-solving. Traditional Programming depends on predefined instructions and manually written rules, whereas Machine Learning learns patterns from data and uses them to make predictions. Traditional Programming is suitable for problems with clear logic, while Machine Learning is more useful for complex problems involving pattern recognition, prediction, and data-driven decisions.

---

## 5. Key Points to Remember

1. Artificial Intelligence is the broader field of creating intelligent machines.
2. Machine Learning is a subset of Artificial Intelligence.
3. Data Science focuses on extracting useful insights from data.
4. Traditional Programming uses manually written rules and instructions.
5. Machine Learning learns patterns from training data.
6. Traditional Programming follows the formula: Input + Program = Output.
7. Machine Learning follows the formula: Training Data + Learning Algorithm = Trained Model.
8. ML models use learned patterns to predict outputs for new data.
9. Traditional Programming is suitable for rule-based problems.
10. Machine Learning is suitable for complex prediction and pattern-recognition problems.

# Real-World Engineering Applications and Types of Machine Learning

## 5. Real-World Engineering Applications of Machine Learning

### 5.1 Introduction

Machine Learning is widely used in engineering to solve complex problems, automate processes, improve efficiency, reduce human effort, and make intelligent decisions using data.

Engineering systems generate large amounts of data through sensors, machines, cameras, networks, and industrial equipment. Machine Learning algorithms analyse this data to identify patterns, predict future conditions, detect abnormalities, and optimise system performance.

Machine Learning is applied in various engineering domains, including Computer Engineering, Mechanical Engineering, Electrical Engineering, Civil Engineering, Electronics Engineering, and Biomedical Engineering.

### 5.2 Applications of Machine Learning in Different Engineering Fields

#### 1. Computer Engineering

Machine Learning plays an important role in software development, intelligent computing, cybersecurity, and computer vision.

**Applications:**

- **Cybersecurity:** Detecting malware, phishing attacks, spam emails, and network intrusions.
- **Software Engineering:** Predicting software defects and analysing code quality.
- **Computer Vision:** Face recognition, object detection, and image classification.
- **Natural Language Processing:** Chatbots, language translation, and text analysis.
- **Recommendation Systems:** Suggesting products, movies, and online content.
- **Predictive Analytics:** Analysing system performance and predicting failures.

**Real-World Example:** An ML-based intrusion detection system analyses network traffic and identifies suspicious activities that may indicate cyberattacks.

#### 2. Mechanical Engineering

Machine Learning helps improve machine performance, manufacturing processes, product design, and equipment maintenance.

**Applications:**

- Predictive maintenance of industrial machines.
- Fault detection in motors and engines.
- Quality inspection in manufacturing.
- Robot movement and automation.
- Energy consumption optimisation.
- Predicting mechanical component failures.

**Real-World Example:** Machine sensor data such as temperature, vibration, and pressure can be analysed to predict equipment failures before they occur.

#### 3. Electrical Engineering

Machine Learning is used in electrical power systems, smart grids, renewable energy, and electrical equipment monitoring.

**Applications:**

- Electricity demand forecasting.
- Power consumption prediction.
- Fault detection in electrical networks.
- Smart grid management.
- Solar and wind energy forecasting.
- Battery performance prediction.

**Real-World Example:** An ML model analyses historical electricity consumption data to predict future power demand and support efficient electricity distribution.

#### 4. Civil Engineering

Machine Learning supports infrastructure development, structural monitoring, construction management, and safety analysis.

**Applications:**

- Predicting structural failures.
- Monitoring bridges and buildings.
- Construction cost estimation.
- Traffic flow prediction.
- Road damage detection.
- Predicting material strength.

**Real-World Example:** Machine Learning models analyse sensor readings from bridges to identify unusual structural behaviour and help engineers plan maintenance.

#### 5. Electronics and Communication Engineering

Machine Learning is used in electronic devices, communication networks, signal processing, and embedded systems.

**Applications:**

- Signal classification and processing.
- Speech recognition.
- Wireless network optimisation.
- Smart sensor systems.
- Fault detection in electronic circuits.
- Internet of Things (IoT) applications.

**Real-World Example:** ML algorithms analyse network traffic and signal conditions to improve communication performance and optimise network resources.

#### 6. Biomedical Engineering

Machine Learning helps analyse medical data, support healthcare technologies, and improve medical equipment.

**Applications:**

- Medical image classification.
- Disease prediction.
- Patient health monitoring.
- ECG signal analysis.
- Smart medical devices.
- Biomedical signal processing.

**Real-World Example:** An ML model can analyse ECG signals to identify abnormal heart activity and assist healthcare professionals.

### 5.3 Important Engineering Applications of Machine Learning

| Engineering Application | Description | Real-World Example |
|---|---|---|
| Predictive Maintenance | Predicts equipment failures using sensor data. | Predicting motor failure in factories. |
| Fault Detection | Identifies abnormal behaviour in systems. | Detecting faults in electrical circuits. |
| Quality Control | Identifies defects in manufactured products. | Detecting damaged components using cameras. |
| Robotics | Helps robots learn and perform intelligent tasks. | Automated industrial robots. |
| Autonomous Systems | Enables systems to make decisions with limited human intervention. | Autonomous vehicle research. |
| Energy Optimisation | Predicts and reduces unnecessary energy consumption. | Smart energy management systems. |
| Computer Vision | Enables computers to analyse images and videos. | Face and object recognition. |
| Traffic Prediction | Analyses traffic data to estimate congestion. | Intelligent traffic management. |
| Cybersecurity | Detects suspicious patterns and cyber threats. | Network intrusion detection. |
| Smart Agriculture | Analyses agricultural data to improve farming. | Crop disease detection. |

### 5.4 Benefits of Machine Learning in Engineering

1. **Automation:** Reduces repetitive manual work through intelligent systems.
2. **Improved Efficiency:** Optimises engineering processes and system performance.
3. **Predictive Maintenance:** Helps identify possible equipment failures before they happen.
4. **Cost Reduction:** Reduces maintenance expenses, material waste, and operational costs.
5. **Better Accuracy:** Identifies patterns that may be difficult to detect manually.
6. **Real-Time Monitoring:** Analyses sensor and system data continuously.
7. **Decision Support:** Helps engineers make data-driven decisions.
8. **Innovation:** Supports the development of intelligent machines and advanced engineering solutions.

### 5.5 Challenges of Machine Learning in Engineering

| Challenge | Explanation |
|---|---|
| Data Quality | Incorrect, incomplete, or noisy data can reduce model performance. |
| High Computational Cost | Complex ML models may require powerful hardware. |
| Data Privacy | Sensitive engineering or user data must be protected. |
| Model Accuracy | Incorrect predictions may affect system performance and safety. |
| Integration Complexity | ML models can be difficult to integrate with existing engineering systems. |
| Maintenance | Models require monitoring and retraining when operating conditions change. |
| Reliability | Engineering applications may require extensive testing before deployment. |

### 5.6 Conclusion

Machine Learning has become an important technology in modern engineering. It is used in predictive maintenance, fault detection, robotics, smart energy systems, cybersecurity, medical applications, and industrial automation. By analysing data and identifying hidden patterns, ML helps engineers improve efficiency, reduce costs, enhance reliability, and develop intelligent systems.

---

# 6. Types of Machine Learning

## 6.1 Introduction

Machine Learning is classified into different types based on how an algorithm learns from data and interacts with its environment.

The four major types of Machine Learning are:

1. Supervised Learning
2. Unsupervised Learning
3. Semi-Supervised Learning
4. Reinforcement Learning

Each type uses a different learning approach and is suitable for different real-world problems.

## 6.2 Classification of Machine Learning

| Type | Training Data | Learning Method | Main Objective |
|---|---|---|---|
| Supervised Learning | Labelled data | Learns from input-output examples. | Predicts outputs for new inputs. |
| Unsupervised Learning | Unlabelled data | Identifies hidden patterns and structures. | Discovers groups and relationships. |
| Semi-Supervised Learning | Small labelled and large unlabelled datasets | Combines labelled and unlabelled data. | Improves learning when labelled data is limited. |
| Reinforcement Learning | Interaction with an environment and reward signals | Learns through trial and error. | Maximises cumulative rewards. |

---

## 6.3 Supervised Learning

### Definition

**Supervised Learning** is a type of Machine Learning in which a model is trained using labelled data, where both input features and their corresponding correct outputs are provided.

The algorithm learns the relationship between inputs and outputs and uses the learned patterns to predict results for new and unseen data.

In simple words, the model learns from examples that already contain the correct answers.

### Working Principle

1. Collect a labelled dataset.
2. Separate input features and target labels.
3. Provide the training data to a suitable ML algorithm.
4. The algorithm learns relationships between inputs and outputs.
5. Generate a trained model.
6. Provide new input data to the model.
7. The model predicts the output.

**Working Formula:**

`Input Data + Correct Output Labels → Learning Algorithm → Trained Model`

### Example: House Price Prediction

Consider a dataset containing house information and their actual selling prices.

| House Area (sq. ft.) | Bedrooms | Actual Price |
|---:|---:|---:|
| 800 | 2 | ₹30,00,000 |
| 1000 | 2 | ₹40,00,000 |
| 1200 | 3 | ₹50,00,000 |
| 1500 | 3 | ₹65,00,000 |
| 1800 | 4 | ₹80,00,000 |

The model learns the relationship between house features and their prices. It can then estimate the price of a new house.

### Types of Supervised Learning

Supervised Learning is mainly divided into two categories.

#### A. Classification

Classification is a supervised learning technique used to predict discrete categories or class labels.

The output belongs to a predefined category.

**Examples:**

- Spam or Not Spam email detection.
- Disease or No Disease classification.
- Fraudulent or Legitimate transaction detection.
- Image classification.
- Customer churn prediction.

**Example: Spam Detection**

| Email | Output |
|---|---|
| Win a free prize now! | Spam |
| Your order has been shipped. | Not Spam |
| Claim your reward today! | Spam |

**Common Classification Algorithms:**

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbours (KNN)
- Support Vector Machine (SVM)
- Naive Bayes

#### B. Regression

Regression is a supervised learning technique used to predict continuous numerical values.

The output is a measurable quantity rather than a category.

**Examples:**

- House price prediction.
- Temperature forecasting.
- Sales prediction.
- Electricity demand prediction.
- Salary prediction.

**Example: House Price Prediction**

| House Area (sq. ft.) | Predicted Price |
|---:|---:|
| 800 | ₹30,00,000 |
| 1000 | ₹40,00,000 |
| 1500 | ₹65,00,000 |
| 1800 | ₹80,00,000 |

**Common Regression Algorithms:**

- Linear Regression
- Polynomial Regression
- Decision Tree Regression
- Random Forest Regression
- Support Vector Regression (SVR)

### Advantages of Supervised Learning

1. Produces predictions using known examples.
2. Performance can be evaluated using actual labels.
3. Suitable for classification and regression problems.
4. Useful in many real-world applications.
5. Can achieve good predictive performance with high-quality labelled data.

### Limitations of Supervised Learning

1. Requires labelled training data.
2. Labelling large datasets can be expensive and time-consuming.
3. Biased or incorrect labels can reduce accuracy.
4. Models may suffer from overfitting.
5. Performance may decrease when new data differs significantly from training data.

---

## 6.4 Unsupervised Learning

### Definition

**Unsupervised Learning** is a type of Machine Learning in which a model is trained using unlabelled data.

Unlike supervised learning, the dataset does not contain predefined output labels. The algorithm independently identifies hidden patterns, similarities, relationships, and structures within the data.

In simple words, the model discovers patterns without being provided with correct answers.

### Working Principle

1. Collect an unlabelled dataset.
2. Provide the dataset to an unsupervised learning algorithm.
3. The algorithm analyses similarities and differences.
4. It identifies hidden patterns or groups.
5. The model produces clusters, associations, or other discovered structures.
6. Interpret the results to obtain meaningful information.

**Working Formula:**

`Unlabelled Data → Learning Algorithm → Hidden Patterns / Groups`

### Example: Customer Segmentation

Consider an online shopping company that wants to group customers based on their shopping behaviour.

| Customer | Annual Spending (₹) | Shopping Frequency |
|---|---:|---|
| A | 5,000 | Low |
| B | 6,000 | Low |
| C | 50,000 | High |
| D | 55,000 | High |
| E | 25,000 | Medium |

The algorithm can identify groups of customers with similar shopping behaviours without receiving predefined group labels.

Possible groups:

- Low-spending customers.
- Medium-spending customers.
- High-spending customers.

This helps businesses develop targeted marketing strategies.

### Types of Unsupervised Learning

#### A. Clustering

Clustering is a technique that groups similar data points based on their characteristics.

Data points within the same cluster have similar properties, while points in different clusters are relatively different.

**Examples:**

- Customer segmentation.
- Grouping similar documents.
- Image segmentation.
- Grouping news articles.
- Identifying communities in networks.

**Common Clustering Algorithms:**

- K-Means Clustering
- Hierarchical Clustering
- DBSCAN
- Gaussian Mixture Models (GMM)

#### B. Association

Association is a technique used to discover relationships and frequently occurring combinations among items in a dataset.

It is commonly used in market basket analysis.

**Example:**

A supermarket analyses customer purchase records and discovers that customers who buy bread frequently also buy butter.

This relationship can help the supermarket improve product placement and recommendations.

**Common Association Algorithms:**

- Apriori Algorithm
- FP-Growth Algorithm
- Eclat Algorithm

#### C. Dimensionality Reduction

Dimensionality Reduction is a technique used to reduce the number of features in a dataset while preserving as much important information as possible.

It helps simplify complex datasets, reduce computational requirements, and support visualisation.

**Examples:**

- Reducing hundreds of data features into a smaller set.
- Visualising high-dimensional datasets.
- Removing redundant information.

**Common Algorithms:**

- Principal Component Analysis (PCA)
- t-Distributed Stochastic Neighbour Embedding (t-SNE)
- Uniform Manifold Approximation and Projection (UMAP)

### Advantages of Unsupervised Learning

1. Does not require labelled data.
2. Discovers hidden patterns and relationships.
3. Useful for exploring unknown datasets.
4. Helps identify customer groups and unusual observations.
5. Can support feature extraction and data reduction.

### Limitations of Unsupervised Learning

1. Results may be difficult to interpret.
2. There are no predefined labels for straightforward accuracy measurement.
3. Different algorithms may produce different groups.
4. Selecting the correct number of clusters can be challenging.
5. Discovered patterns may not always be meaningful.

---

## 6.5 Semi-Supervised Learning

### Definition

**Semi-Supervised Learning** is a type of Machine Learning that uses a combination of a small amount of labelled data and a large amount of unlabelled data for training.

It combines aspects of supervised and unsupervised learning.

It is especially useful when obtaining labelled data is expensive, difficult, or time-consuming, but large amounts of unlabelled data are available.

### Working Principle

1. Collect a dataset containing a small number of labelled examples.
2. Collect a larger number of unlabelled examples.
3. Use the labelled data to provide initial learning information.
4. Use the unlabelled data to identify additional patterns and structure.
5. Train the model using both types of data.
6. Generate a model that can make predictions on new data.

**Working Formula:**

`Small Labelled Dataset + Large Unlabelled Dataset → Learning Algorithm → Trained Model`

### Example: Medical Image Classification

Consider a hospital that has thousands of X-ray images.

- Only a small number of images have been labelled by medical experts.
- The remaining images are available without labels.
- Labelling every image requires expert time and effort.
- Semi-supervised learning uses the labelled images along with the unlabelled images to improve model training.

The trained model can then assist with classifying new medical images. Its predictions still require appropriate clinical validation.

### Applications of Semi-Supervised Learning

1. Medical image classification.
2. Speech recognition.
3. Web page classification.
4. Text classification.
5. Image recognition.
6. Fraud detection.
7. Document categorisation.

### Advantages of Semi-Supervised Learning

1. Requires fewer labelled examples than fully supervised learning.
2. Makes use of large unlabelled datasets.
3. Reduces the cost and effort of manual labelling.
4. Can improve model performance when labelled data is limited.
5. Useful in domains where expert annotation is expensive.

### Limitations of Semi-Supervised Learning

1. Incorrect assumptions about unlabelled data can affect predictions.
2. Poor-quality labelled data can reduce performance.
3. The learning process can be more complex.
4. Unlabelled data may contain patterns unrelated to the target task.
5. Performance depends on the relationship between labelled and unlabelled data.

---

## 6.6 Reinforcement Learning

### Definition

**Reinforcement Learning (RL)** is a type of Machine Learning in which an agent learns to make decisions by interacting with an environment.

The agent performs actions and receives rewards or penalties based on those actions.

Through repeated interactions, it learns a strategy that aims to maximise the total cumulative reward over time.

Unlike supervised learning, reinforcement learning does not require a labelled dataset containing the correct answer for every situation.

### Important Components of Reinforcement Learning

| Component | Definition | Example |
|---|---|---|
| Agent | The learner or decision-maker. | A robot. |
| Environment | The surroundings in which the agent operates. | A room or maze. |
| State | The current situation of the agent. | Robot's current position. |
| Action | A decision taken by the agent. | Moving left or right. |
| Reward | Feedback received after an action. | Positive points for reaching a destination. |
| Policy | Strategy used by the agent to select actions. | Choosing the shortest route. |

### Working Principle

1. The agent observes the current state of the environment.
2. The agent selects an action based on its current policy.
3. The environment responds to the action.
4. The agent receives a reward or penalty.
5. The agent updates its learning based on the feedback.
6. The process repeats until the agent learns a better strategy.

**Working Formula:**

`Agent → Action → Environment → Reward / Penalty → Learning`

### Example: Robot Navigation

Consider a robot that needs to find the correct path through a maze.

- **Agent:** The robot.
- **Environment:** The maze.
- **State:** The robot's current location.
- **Action:** Moving forward, backward, left, or right.
- **Reward:** Positive reward for reaching the destination.
- **Penalty:** Negative reward for hitting obstacles or taking undesirable actions.

Initially, the robot may take incorrect paths. Through repeated interactions and feedback, it learns a better navigation strategy.

### Types of Reinforcement Learning

#### A. Positive Reinforcement

Positive reinforcement occurs when an agent receives a reward for performing a desirable action.

Example: A robot receives a positive reward when it successfully reaches its destination.

#### B. Negative Reinforcement

Negative reinforcement occurs when an agent learns to avoid or remove an undesirable condition by selecting a suitable action.

Example: A robot learns to move away from an obstacle to avoid an unfavourable situation.

**Note:** Negative reinforcement is different from punishment. It involves removing or avoiding an undesirable condition, whereas punishment applies a negative consequence to discourage an action.

### Common Reinforcement Learning Algorithms

- Q-Learning
- Deep Q-Network (DQN)
- SARSA
- Policy Gradient Methods
- Actor-Critic Methods

### Applications of Reinforcement Learning

1. Robotics and robot navigation.
2. Game playing and strategy development.
3. Autonomous vehicle research.
4. Industrial process optimisation.
5. Traffic signal control.
6. Resource allocation.
7. Intelligent energy management.

### Advantages of Reinforcement Learning

1. Learns through interaction and feedback.
2. Does not require predefined correct outputs for every situation.
3. Can solve sequential decision-making problems.
4. Adapts its strategy based on experience.
5. Useful in robotics, automation, and game playing.

### Limitations of Reinforcement Learning

1. May require a large number of interactions.
2. Training can be computationally expensive.
3. Designing suitable reward functions is difficult.
4. Learning may take considerable time.
5. Unsafe exploration can be problematic in real-world environments.

---

## 6.7 Comparison of All Four Types of Machine Learning

| Comparison | Supervised | Unsupervised | Semi-Supervised | Reinforcement |
|---|---|---|---|---|
| Training Data | Labelled data | Unlabelled data | Labelled and unlabelled data | Interaction and feedback |
| Learning Method | Learns from correct input-output examples. | Discovers hidden patterns. | Learns from a combination of labelled and unlabelled data. | Learns through trial and error. |
| Main Goal | Predict outputs. | Discover structures. | Improve learning with limited labels. | Maximise cumulative rewards. |
| Feedback | Correct labels are provided during training. | No predefined labels. | Labels are available for only some examples. | Rewards or penalties. |
| Output | Predicted values or categories. | Clusters, patterns and relationships. | Predictions using combined data. | Actions and learned policies. |
| Main Tasks | Classification and regression. | Clustering, association and dimensionality reduction. | Classification and other prediction tasks. | Sequential decision-making. |
| Example | Spam detection. | Customer segmentation. | Medical image classification with limited labels. | Robot navigation. |
| Algorithms | Linear Regression, Decision Tree, SVM. | K-Means, DBSCAN, Apriori. | Self-training, label propagation. | Q-Learning, DQN, SARSA. |

## 6.8 Real-World Examples of the Four Learning Types

| Learning Type | Real-World Application | How It Works |
|---|---|---|
| Supervised Learning | Email Spam Detection | Learns from emails labelled as Spam or Not Spam. |
| Unsupervised Learning | Customer Segmentation | Groups customers based on similar purchasing behaviour. |
| Semi-Supervised Learning | Medical Image Analysis | Learns from a small set of labelled images and many unlabelled images. |
| Reinforcement Learning | Robot Navigation | Learns suitable movements through rewards and penalties. |

## 6.9 How to Identify the Type of Machine Learning?

| Problem Situation | Type of Learning |
|---|---|
| Correct answers are provided with training examples. | Supervised Learning |
| No correct answers are provided and the model must discover groups. | Unsupervised Learning |
| Only a few training examples are labelled. | Semi-Supervised Learning |
| An agent learns by performing actions and receiving rewards. | Reinforcement Learning | Predicting house prices using historical labelled data. | Supervised Learning |
| Grouping customers based on shopping behaviour. | Unsupervised Learning |
| Training an agent to play a game. | Reinforcement Learning |

# Machine Learning Models, Feature Engineering and Dimensionality Reduction

# 7. Models of Machine Learning

## 7.1 Introduction to Machine Learning Models

A **Machine Learning Model** is a mathematical or computational representation of patterns and relationships learned from data. It uses these learned patterns to make predictions, classify information, identify groups, or support decision-making.

Different Machine Learning models use different approaches to understand data and solve problems.

Machine Learning models can be broadly understood through the following categories:

1. Geometric Models
2. Probabilistic Models
3. Logical Models
4. Grouping Models
5. Grading Models
6. Parametric Models
7. Non-Parametric Models

## 7.2 Geometric Models

### Definition

**Geometric Models** are Machine Learning models that represent data as points in a geometrical space and use mathematical concepts such as distance, direction, boundaries, and angles to identify patterns.

Each data point is represented using its features as coordinates in a multidimensional space.

These models use geometrical relationships to classify data, identify similar observations, and make predictions.

### Working Principle

1. Represent each data sample as a point in a feature space.
2. Calculate distances or geometrical relationships between data points.
3. Identify patterns, boundaries, or similarities.
4. Use these relationships to classify or predict new data.

### Example

Consider a dataset containing students' study hours and examination marks.

| Student | Study Hours | Marks |
|---|---:|---:|
| A | 2 | 35 |
| B | 3 | 45 |
| C | 6 | 75 |
| D | 8 | 90 |

Each student can be represented as a point using study hours and marks as two coordinates.

A geometric model can analyse the positions of these points and identify relationships between the features.

### Common Geometric Models

- K-Nearest Neighbours (KNN)
- Support Vector Machine (SVM)
- Linear Regression
- Perceptron

### Applications

- Face recognition.
- Pattern classification.
- Similarity-based recommendation.
- Handwriting recognition.
- Image classification.

### Advantages

1. Useful for understanding relationships between data points.
2. Effective for classification and similarity-based tasks.
3. Can work with multidimensional feature spaces.
4. Provides mathematical representations of decision boundaries.

### Limitations

1. Performance may depend on feature scaling.
2. High-dimensional data can create computational challenges.
3. Some models are sensitive to irrelevant features.
4. Complex data relationships may require nonlinear decision boundaries.

---

## 7.3 Probabilistic Models

### Definition

**Probabilistic Models** are Machine Learning models that use probability theory to represent uncertainty and estimate the likelihood of different outcomes.

Instead of always producing a fixed decision directly, these models estimate how likely an event or prediction is based on available data.

They are useful when data contains uncertainty or when predictions involve multiple possible outcomes.

### Working Principle

1. Collect and analyse training data.
2. Identify probability distributions and relationships between variables.
3. Estimate probabilities using statistical methods.
4. Calculate the probability of possible outcomes.
5. Select or report the most likely outcome.

### Important Concept: Bayes' Theorem

Bayes' theorem is an important mathematical foundation used in probabilistic Machine Learning.

**Formula:**

`P(A|B) = [P(B|A) × P(A)] / P(B)`

Where:

- `P(A|B)` = Probability of event A given event B.
- `P(B|A)` = Probability of event B given event A.
- `P(A)` = Prior probability of event A.
- `P(B)` = Probability of event B.

### Example: Spam Email Detection

A probabilistic spam detection model estimates the probability that an email belongs to the Spam or Not Spam category.

| Email Content | Probability of Spam | Prediction |
|---|---:|---|
| Win a free lottery | 0.95 | Spam |
| Meeting scheduled tomorrow | 0.05 | Not Spam |
| Claim your free reward | 0.90 | Spam |

The model uses learned probabilities to identify the most likely category.

### Common Probabilistic Models

- Naive Bayes.
- Bayesian Networks.
- Gaussian Mixture Models.
- Hidden Markov Models.
- Probabilistic Graphical Models.

### Applications

- Spam filtering.
- Medical diagnosis support.
- Weather forecasting.
- Speech recognition.
- Risk assessment.
- Fraud detection.

### Advantages

1. Handles uncertainty in predictions.
2. Provides probability-based outputs.
3. Useful for decision-making under uncertainty.
4. Can incorporate prior knowledge.
5. Suitable for classification and forecasting problems.

### Limitations

1. Some models require assumptions about probability distributions.
2. Complex probability calculations may be computationally expensive.
3. Incorrect assumptions can affect prediction quality.
4. Accurate probability estimation may require sufficient data.

---

## 7.4 Logical Models

### Definition

**Logical Models** are Machine Learning models that represent knowledge using logical rules, conditions, and decision structures.

They make predictions by applying learned or predefined rules to input data.

These models are useful when decisions need to be understandable and explainable.

### Working Principle

1. Analyse the training data.
2. Identify important conditions and relationships.
3. Create logical rules or decision structures.
4. Apply these rules to new input data.
5. Generate the predicted output.

### Example: Student Result Prediction

Consider a simple rule-based classification system.

| Attendance | Marks | Predicted Result |
|---|---:|---|
| High | 85 | Pass |
| High | 70 | Pass |
| Low | 25 | Fail |
| Low | 35 | Fail |

**Example Logical Rules:**

```python
marks = 75
attendance = 80

if marks >= 40 and attendance >= 75:
    print("Eligible / Pass")
else:
    print("Not Eligible / Fail")
```

**Output:**

```text
Eligible / Pass
```

This is a manually defined logical example. A learned decision tree can instead derive decision rules from training data.

### Common Logical Models

- Decision Trees.
- Rule-Based Learning.
- Rule Induction Models.
- Inductive Logic Programming.

### Applications

- Medical decision support.
- Loan eligibility classification.
- Fault diagnosis.
- Fraud detection.
- Business rule automation.

### Advantages

1. Easy to understand and interpret.
2. Decisions can be explained using rules.
3. Useful for structured decision-making.
4. Supports transparent classification.

### Limitations

1. Complex rule structures can become difficult to manage.
2. May struggle with highly complex patterns.
3. Rule-based models can be sensitive to missing or noisy data.
4. Some models require careful rule construction.

---

## 7.5 Grouping Models

### Definition

**Grouping Models** are Machine Learning models that organise data into groups or clusters based on similarities among data points.

They are mainly associated with unsupervised learning because the algorithm discovers groups without requiring predefined class labels.

The objective is to place similar observations in the same group and dissimilar observations in different groups.

### Working Principle

1. Collect an unlabelled dataset.
2. Identify relevant features.
3. Measure similarities or distances between data points.
4. Group similar data points together.
5. Analyse the resulting clusters.

### Example: Customer Segmentation

An online shopping company wants to divide customers into groups based on their purchasing behaviour.

| Customer | Annual Spending | Shopping Frequency |
|---|---:|---|
| A | Low | Low |
| B | Low | Low |
| C | High | High |
| D | High | High |
| E | Medium | Medium |

A grouping model can identify three customer groups:

- Group 1: Low-spending customers.
- Group 2: Medium-spending customers.
- Group 3: High-spending customers.

The company can use these groups to develop different marketing strategies.

### Common Grouping Models

- K-Means Clustering.
- Hierarchical Clustering.
- DBSCAN.
- Gaussian Mixture Models.

### Applications

- Customer segmentation.
- Document grouping.
- Image segmentation.
- Social network analysis.
- Market research.
- Anomaly exploration.

### Advantages

1. Does not require predefined output labels.
2. Identifies hidden patterns in datasets.
3. Helps discover similarities among observations.
4. Useful for exploratory data analysis.

### Limitations

1. Selecting the correct number of groups can be difficult.
2. Results may depend on the selected algorithm.
3. Cluster interpretation may require domain knowledge.
4. Noise and outliers can affect grouping quality.

---

## 7.6 Grading Models

### Definition

**Grading Models** assign scores, rankings, or grades to data points based on their characteristics, importance, or predicted performance.

They evaluate observations and arrange them according to a numerical score or relative ranking.

The term grading is used here in the sense of scoring and ranking models.

### Working Principle

1. Collect relevant input features.
2. Identify the criteria used for evaluation.
3. Assign weights or learn relationships between features and scores.
4. Calculate a score for each observation.
5. Rank or classify observations according to their scores.

### Example: Student Performance Grading

A student evaluation system assigns grades based on examination marks.

| Student | Marks | Grade |
|---|---:|---|
| A | 90 | A |
| B | 78 | B |
| C | 65 | C |
| D | 45 | D |

A grading system can use predefined score ranges or a learned model to estimate student performance.

### Common Techniques

- Linear Scoring Models.
- Learning to Rank.
- Regression-Based Scoring.
- Ranking Models.
- Weighted Scoring Systems.

### Applications

- Student performance evaluation.
- Credit risk scoring.
- Product ranking.
- Search engine ranking.
- Employee performance assessment.
- Recommendation systems.

### Advantages

1. Helps compare different observations.
2. Supports ranking and prioritisation.
3. Simplifies decision-making.
4. Can combine multiple evaluation criteria.

### Limitations

1. Incorrect scoring criteria can produce unfair results.
2. Poor feature selection can affect rankings.
3. Ranking does not always represent absolute quality.
4. Models may inherit bias from historical data.

---

## 7.7 Parametric Models

### Definition

**Parametric Models** are Machine Learning models that assume a specific mathematical structure and represent the learned relationship using a fixed number of parameters.

These parameters are estimated during training using the available dataset.

The number of model parameters generally remains fixed even when the size of the training dataset increases.

### Working Principle

1. Select a mathematical model.
2. Define its parameters.
3. Train the model using available data.
4. Estimate the parameter values.
5. Use the trained model to make predictions.

### Example: Linear Regression

Linear Regression is a common parametric model.

**Equation:**

`y = mx + c`

Where:

- `y` = Predicted output.
- `x` = Input feature.
- `m` = Slope or model parameter.
- `c` = Intercept or model parameter.

The model learns the values of `m` and `c` from the training data.

### Common Parametric Models

- Linear Regression.
- Logistic Regression.
- Naive Bayes.
- Perceptron.
- Linear Discriminant Analysis (LDA).

### Advantages

1. Usually requires less computational memory.
2. Often faster to train.
3. Easier to interpret when the model structure is simple.
4. Works well when the assumed mathematical structure is appropriate.

### Limitations

1. Depends on assumptions about the data.
2. May underfit complex relationships.
3. Limited flexibility compared with many non-parametric models.
4. Incorrect model assumptions can reduce performance.

---

## 7.8 Non-Parametric Models

### Definition

**Non-Parametric Models** are Machine Learning models that do not assume a fixed mathematical structure with a fixed number of parameters.

Their complexity can grow with the amount of training data or the complexity of the problem.

These models are generally more flexible and can represent complex relationships.

### Working Principle

1. Collect the training dataset.
2. Analyse the data without assuming a fixed functional form.
3. Identify patterns or relationships.
4. Build a flexible model based on the data.
5. Use the learned structure to predict new outputs.

### Example: K-Nearest Neighbours (KNN)

KNN is a common non-parametric learning algorithm.

Suppose a new customer needs to be classified based on purchasing behaviour.

The KNN algorithm:

1. Stores the training examples.
2. Calculates the distance between the new customer and existing customers.
3. Identifies the K nearest neighbours.
4. Uses the neighbours' classes or values to make a prediction.

### Common Non-Parametric Models

- K-Nearest Neighbours (KNN).
- Decision Trees.
- Random Forests.
- Kernel Density Estimation.
- DBSCAN.
- Kernel-based Support Vector Machines.

### Advantages

1. Flexible and capable of modelling complex relationships.
2. Requires fewer assumptions about the mathematical form of the data.
3. Can adapt to different data structures.
4. Useful when the underlying relationship is unknown.

### Limitations

1. May require more memory and computational resources.
2. Can be slower during prediction.
3. May overfit if not properly controlled.
4. Often requires more data to learn complex patterns effectively.

---

## 7.9 Comparison of Parametric and Non-Parametric Models

| Comparison | Parametric Models | Non-Parametric Models |
|---|---|---|
| Definition | Assume a specific mathematical structure with a fixed number of parameters. | Do not assume a fixed mathematical structure with a fixed number of parameters. |
| Model Structure | Predefined structure. | More flexible structure. |
| Number of Parameters | Usually fixed. | Can grow with data or model complexity. |
| Flexibility | Relatively less flexible. | Generally more flexible. |
| Training Speed | Often faster. | Can be slower. |
| Memory Requirement | Often lower. | Can be higher. |
| Data Requirement | Can work well with smaller datasets when assumptions are suitable. | May require more data for complex relationships. |
| Interpretability | Often easier to interpret. | Depends on the model. |
| Examples | Linear Regression, Logistic Regression, Naive Bayes. | KNN, Decision Trees, Random Forests. |
| Best Suited For | Problems with a suitable known model structure. | Problems involving complex or unknown relationships. |

**Important:** Parametric versus non-parametric is a separate way of describing model assumptions. It is not another mutually exclusive learning type alongside supervised and unsupervised learning. For example, KNN is commonly used for supervised learning and is non-parametric.

---

# 8. Introduction to Feature Engineering

## 8.1 Definition of Feature Engineering

**Feature Engineering** is the process of selecting, creating, extracting, transforming, and modifying input variables (features) to improve the performance of Machine Learning models.

Features are the measurable properties or characteristics of data that are provided to a model for learning and prediction.

Feature Engineering converts raw data into meaningful and useful information that helps Machine Learning algorithms identify patterns more effectively.

In simple words, Feature Engineering means preparing and improving the input data so that a Machine Learning model can learn better.

## 8.2 What is a Feature?

A feature is an individual input variable or attribute used by a Machine Learning model to make predictions.

### Example: House Price Prediction

Consider a dataset containing information about houses.

| Area (sq. ft.) | Bedrooms | Age (Years) | Location | Price |
|---:|---:|---:|---|---:|
| 800 | 2 | 10 | Urban | ₹30 lakh |
| 1200 | 3 | 5 | Suburban | ₹50 lakh |
| 1500 | 3 | 3 | Urban | ₹65 lakh |
| 1800 | 4 | 2 | Suburban | ₹80 lakh |

In this dataset:

- Area = Feature.
- Bedrooms = Feature.
- Age = Feature.
- Location = Feature.
- Price = Target variable.

The Machine Learning model uses the features to predict the house price.

## 8.3 Need for Feature Engineering

Raw datasets often contain missing values, inconsistent formats, irrelevant information, and features that are not directly useful for learning.

Feature Engineering helps improve data quality and model performance.

**Main Reasons:**

1. Improve model accuracy.
2. Handle missing and inconsistent data.
3. Remove irrelevant and redundant features.
4. Convert categorical data into numerical form.
5. Create meaningful features from existing data.
6. Reduce data complexity.
7. Improve model training efficiency.
8. Make patterns easier for algorithms to identify.

## 8.4 Main Steps in Feature Engineering

### 1. Feature Extraction

Feature Extraction involves obtaining useful information or characteristics from raw data.

Example: Extracting edges, shapes, and textures from images.

### 2. Feature Selection

Feature Selection involves selecting the most relevant features and removing unnecessary or redundant ones.

Example: Selecting house area, location, and number of bedrooms for price prediction.

### 3. Feature Creation

Feature Creation involves generating new features from existing variables.

Example:

`Total Area = Number of Rooms × Average Room Area`

Another example:

`Age of House = Current Year - Construction Year`

### 4. Feature Transformation

Feature Transformation involves converting features into a suitable format or scale for Machine Learning algorithms.

Examples:

- Normalisation.
- Standardisation.
- Log Transformation.
- Encoding categorical variables.
- Dimensionality reduction.

### 5. Feature Scaling

Feature Scaling adjusts the numerical ranges of features so that variables with large values do not unnecessarily dominate the learning process.

Example: Converting salary and age into comparable numerical scales.

## 8.5 Types of Features

| Feature Type | Description | Example |
|---|---|---|
| Numerical Features | Represent measurable quantities. | Age, salary, temperature. |
| Categorical Features | Represent categories or groups. | Gender category, city, product type. |
| Ordinal Features | Categorical values having a meaningful order. | Low, Medium, High. |
| Binary Features | Have only two possible values. | Yes/No, 0/1. |
| Text Features | Contain textual information. | Reviews, emails, comments. |
| Date and Time Features | Represent dates and time information. | Day, month, year, hour. |

## 8.6 Feature Engineering Techniques

| Technique | Description | Example |
|---|---|---|
| Missing Value Imputation | Replaces missing values with suitable values. | Replacing missing age with the median. |
| One-Hot Encoding | Converts categories into binary columns. | City = Pune, Mumbai, Delhi. |
| Label Encoding | Assigns numerical labels to categories. | Low = 0, Medium = 1, High = 2. |
| Normalisation | Scales values into a specified range. | Scaling values between 0 and 1. |
| Standardisation | Converts data to zero mean and unit variance. | Scaling salary and age. |
| Log Transformation | Reduces skewness in numerical data. | Transforming highly skewed income values. |
| Feature Selection | Selects important input variables. | Removing irrelevant columns. |
| Feature Creation | Creates new variables from existing data. | Calculating age from date of birth. |
| Dimensionality Reduction | Reduces the number of features while preserving useful information. | PCA and LDA. |

## 8.7 Advantages of Feature Engineering

1. Improves the predictive performance of Machine Learning models.
2. Helps remove irrelevant and redundant information.
3. Makes raw data suitable for ML algorithms.
4. Reduces unnecessary computational complexity.
5. Helps models identify meaningful patterns.
6. Improves model interpretability in suitable applications.
7. Can reduce overfitting when irrelevant features are removed appropriately.

## 8.8 Challenges of Feature Engineering

1. Requires understanding of the dataset and problem domain.
2. Creating useful features can be time-consuming.
3. Incorrect transformations can remove important information.
4. Too many features can increase model complexity.
5. Feature selection requires careful evaluation.
6. Transformations must be learned from training data to avoid data leakage.

---

# 9. Feature Transformation

## 9.1 Definition

**Feature Transformation** is the process of converting existing features into a different mathematical representation or scale to make them more suitable for Machine Learning algorithms.

It helps improve the quality, consistency, and usability of input data.

Feature Transformation can change the scale, distribution, encoding, or dimensionality of the original features.

## 9.2 Why is Feature Transformation Required?

1. Features may have different numerical ranges.
2. Some algorithms are sensitive to feature scales.
3. Data may contain skewed distributions.
4. Categorical variables may need numerical representation.
5. High-dimensional datasets may increase computational complexity.
6. Transformations can improve learning efficiency.

## 9.3 Common Feature Transformation Techniques

| Technique | Purpose | Example |
|---|---|---|
| Normalisation | Scales values into a fixed range. | Min-Max Scaling. |
| Standardisation | Converts features to zero mean and unit variance. | Z-score Standardisation. |
| Log Transformation | Reduces positive skewness. | Logarithm of income values. |
| Encoding | Converts categorical data into numerical form. | One-Hot Encoding. |
| Polynomial Transformation | Creates higher-order features. | Creating x² from x. |
| Power Transformation | Changes data distribution. | Box-Cox Transformation. |
| Dimensionality Reduction | Reduces the number of features. | PCA and LDA. |

---

# 10. Dimensionality Reduction Techniques

## 10.1 Introduction to Dimensionality Reduction

**Dimensionality Reduction** is the process of reducing the number of input features or variables in a dataset while retaining as much relevant information as possible.

In Machine Learning, a dataset with a large number of features is called high-dimensional data.

When a dataset contains too many features, it can increase computational cost, make visualisation difficult, introduce redundant information, and sometimes reduce model performance.

Dimensionality Reduction addresses these problems by transforming the original high-dimensional data into a lower-dimensional representation.

### Example

Consider a dataset containing 100 input features.

After applying a dimensionality reduction technique, the dataset may be represented using only 10 important components.

This reduces the number of dimensions from 100 to 10 while attempting to preserve important information.

## 10.2 Need for Dimensionality Reduction

1. **Reduce Computational Complexity:** Fewer features require less processing.
2. **Improve Visualisation:** High-dimensional data can be represented in two or three dimensions.
3. **Remove Redundancy:** Reduces repeated or highly correlated information.
4. **Reduce Noise:** Can remove less informative variations.
5. **Improve Model Efficiency:** May reduce training time.
6. **Control Overfitting:** Reducing unnecessary dimensions may improve generalisation.
7. **Handle High-Dimensional Data:** Makes complex datasets easier to analyse.

## 10.3 Types of Dimensionality Reduction

Dimensionality Reduction techniques are mainly divided into two categories.

### A. Feature Selection

Feature Selection selects a subset of the original features without creating new features.

It keeps the most relevant variables and removes unnecessary ones.

**Example:**

Original Features:

`Age, Salary, Location, House Area, Customer ID, Purchase Amount`

Selected Features:

`Age, Salary, House Area, Purchase Amount`

The selected features remain unchanged.

**Common Techniques:**

- Filter Methods.
- Wrapper Methods.
- Embedded Methods.
- Correlation-Based Feature Selection.

### B. Feature Extraction

Feature Extraction transforms the original features into a new set of features or components with fewer dimensions.

The new features are created by combining or transforming the original features.

**Example:**

Original Features:

`Feature 1, Feature 2, Feature 3, Feature 4, Feature 5`

After transformation:

`Component 1, Component 2`

**Common Techniques:**

- Principal Component Analysis (PCA).
- Linear Discriminant Analysis (LDA).
- Autoencoders.
- Independent Component Analysis (ICA).

## 10.4 Comparison of Feature Selection and Feature Extraction

| Comparison | Feature Selection | Feature Extraction |
|---|---|---|
| Definition | Selects important features from the original dataset. | Creates new features by transforming original features. |
| Original Features | Retains selected original features. | Converts original features into new representations. |
| Feature Meaning | Usually easier to interpret. | New components may be difficult to interpret. |
| Data Transformation | Does not create new features. | Creates new features or components. |
| Main Goal | Remove irrelevant features. | Reduce dimensions while preserving useful information. |
| Examples | Filter, Wrapper and Embedded Methods. | PCA, LDA and Autoencoders. |

---

# 11. Principal Component Analysis (PCA)

## 11.1 Definition

**Principal Component Analysis (PCA)** is an unsupervised linear dimensionality reduction technique that transforms a dataset containing multiple correlated numerical features into a smaller set of uncorrelated variables called principal components.

These principal components are arranged in descending order of the amount of variance they explain.

The first principal component captures the maximum possible variance, the second captures the maximum remaining variance while being orthogonal to the first, and subsequent components follow the same principle.

PCA is mainly used to reduce dimensionality while retaining as much variation in the original data as possible.

## 11.2 Objective of PCA

The main objectives of PCA are:

1. Reduce the number of input features.
2. Preserve maximum possible variance.
3. Remove redundancy caused by correlated features.
4. Simplify complex datasets.
5. Improve data visualisation.
6. Reduce computational complexity.

## 11.3 Important Terminologies in PCA

| Term | Meaning |
|---|---|
| Feature | An original input variable in the dataset. |
| Variance | Measures how much a feature varies. |
| Covariance | Measures how two variables change together. |
| Principal Component | A new feature created as a linear combination of original features. |
| Eigenvector | Represents the direction of a principal component. |
| Eigenvalue | Represents the variance captured along an eigenvector. |
| Explained Variance | Indicates the amount of total variance captured by a component. |

## 11.4 Working Principle of PCA

PCA works by identifying directions in the data along which the variation is maximum.

**Steps involved in PCA:**

**Step 1: Collect the Dataset**

Obtain a numerical dataset containing multiple features.

Example:

| Student | Mathematics | Physics | Chemistry |
|---|---:|---:|---:|
| A | 80 | 85 | 78 |
| B | 70 | 75 | 72 |
| C | 90 | 92 | 88 |
| D | 60 | 65 | 62 |

**Step 2: Standardise the Data**

Standardise the features so that variables with different scales do not dominate the analysis.

The standardisation formula is:

`Z = (X - μ) / σ`

Where:

- X = Original value.
- μ = Mean of the feature.
- σ = Standard deviation.
- Z = Standardised value.

**Step 3: Calculate the Covariance Matrix**

Calculate the covariance matrix to understand the relationships between features.

For standardised data with n observations:

`Cov(X) = XᵀX / (n - 1)`

**Step 4: Calculate Eigenvalues and Eigenvectors**

Calculate the eigenvalues and eigenvectors of the covariance matrix.

- Eigenvalues indicate the variance captured by each principal component.
- Eigenvectors indicate the directions of the principal components.

**Step 5: Sort the Principal Components**

Arrange the eigenvalues in descending order.

The eigenvector associated with the largest eigenvalue represents the first principal component.

**Step 6: Select the Principal Components**

Select the required number of principal components based on the explained variance.

For example, select two components if they preserve a sufficient amount of the original variance.

**Step 7: Transform the Original Data**

Project the standardised data onto the selected principal components.

`Transformed Data = Standardised Data × Selected Eigenvectors`

The result is a lower-dimensional representation of the original dataset.

## 11.5 Explained Variance Ratio

Explained Variance Ratio indicates how much of the total variance is represented by an individual principal component.

**Formula:**

`Explained Variance Ratio = Eigenvalue of Component / Sum of All Eigenvalues`

For multiple selected components:

`Total Explained Variance = Sum of Selected Eigenvalues / Sum of All Eigenvalues`

The result is generally expressed as a percentage.

**Example:**

Suppose the explained variance ratios are:

| Principal Component | Explained Variance |
|---|---:|
| PC1 | 60% |
| PC2 | 25% |
| PC3 | 10% |
| PC4 | 5% |

If we select PC1 and PC2:

`Total Explained Variance = 60% + 25% = 85%`

Therefore, two principal components preserve 85% of the original dataset's variance.

## 11.6 Python Implementation of PCA

**Required Libraries:**

- NumPy
- Pandas
- Matplotlib
- Scikit-learn

**Python Code:**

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

# Standardise the features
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

# Create a DataFrame
pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)

# Visualise the reduced data
plt.figure(figsize=(8, 6))

plt.scatter(
    pca_df["PC1"],
    pca_df["PC2"],
    c=y
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - Iris Dataset")

plt.show()
```

**Explanation:**

1. Load the Iris dataset.
2. Standardise the input features.
3. Create a PCA object with two components.
4. Transform the original data into two dimensions.
5. Display the explained variance.
6. Visualise the transformed dataset using a scatter plot.

## 11.7 Applications of PCA

1. Image compression.
2. Face recognition.
3. Data visualisation.
4. Noise reduction.
5. Bioinformatics.
6. Financial data analysis.
7. Feature extraction.
8. Exploratory data analysis.

## 11.8 Advantages of PCA

1. Reduces the number of dimensions.
2. Preserves maximum possible variance for the selected linear components.
3. Removes linear correlation between principal components.
4. Improves visualisation of high-dimensional data.
5. Can reduce computational complexity.
6. Useful for removing some redundant information.

## 11.9 Limitations of PCA

1. PCA does not use class labels.
2. Principal components may be difficult to interpret.
3. It captures linear relationships.
4. It can be sensitive to outliers.
5. Information may be lost during dimensionality reduction.
6. Feature scaling is generally important when features use different measurement scales.

---

# 12. Linear Discriminant Analysis (LDA)

## 12.1 Definition

**Linear Discriminant Analysis (LDA)** is a supervised dimensionality reduction and classification technique that uses class labels to find a lower-dimensional representation of data.

It identifies linear combinations of features that maximise the separation between different classes while minimising variation within each class.

Unlike PCA, LDA considers the class labels while finding important directions in the data.

## 12.2 Objective of LDA

The main objectives of LDA are:

1. Reduce the dimensionality of data.
2. Maximise separation between different classes.
3. Minimise variation within the same class.
4. Improve classification performance.
5. Identify features that help distinguish different categories.

## 12.3 Important Terminologies in LDA

| Term | Meaning |
|---|---|
| Class | A category or group to which a data point belongs. |
| Mean Vector | Average value of features for a class. |
| Within-Class Scatter | Measures variation of data points within the same class. |
| Between-Class Scatter | Measures separation between different class means. |
| Discriminant Function | A linear combination of features used to separate classes. |
| Discriminant Component | A new feature representing a direction that separates classes. |

## 12.4 Working Principle of LDA

LDA finds directions that provide maximum separation between different classes.

**Steps involved in LDA:**

**Step 1: Collect Labelled Data**

Obtain a dataset containing input features and their corresponding class labels.

Example:

| Student | Mathematics | Physics | Class |
|---|---:|---:|---|
| A | 85 | 90 | Pass |
| B | 75 | 80 | Pass |
| C | 40 | 45 | Fail |
| D | 35 | 40 | Fail |

**Step 2: Calculate Class Mean Vectors**

Calculate the mean of each feature for every class.

**Step 3: Calculate Within-Class Scatter Matrix**

Measure the variation of observations within each class.

The objective is to minimise within-class variation.

**Step 4: Calculate Between-Class Scatter Matrix**

Measure the separation between different class mean vectors.

The objective is to maximise between-class variation.

**Step 5: Calculate the Discriminant Directions**

Find the directions that maximise the separation between classes relative to the variation within classes.

**Step 6: Select the Discriminant Components**

Select the required number of discriminant components.

For a dataset containing C classes, the maximum number of LDA components is:

`Maximum Components = min(Number of Features, C - 1)`

For example:

If a dataset has three classes and five features:

`Maximum Components = min(5, 3 - 1) = 2`

Therefore, LDA can produce a maximum of two discriminant components.

**Step 7: Transform the Original Data**

Project the original feature data onto the selected discriminant directions.

The resulting dataset has fewer dimensions and aims to preserve class separation.

## 12.5 Mathematical Objective of LDA

LDA aims to maximise the ratio of between-class scatter to within-class scatter.

**Objective Function:**

`J(w) = (wᵀ S_B w) / (wᵀ S_W w)`

Where:

- `w` = Projection direction.
- `S_B` = Between-class scatter matrix.
- `S_W` = Within-class scatter matrix.
- `J(w)` = Separation measure.

A larger value indicates better class separation along the selected direction.

## 12.6 Python Implementation of LDA

**Required Libraries:**

- NumPy
- Pandas
- Matplotlib
- Scikit-learn

**Python Code:**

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

# Standardise the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply LDA
lda = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)

# Display explained variance ratio
print("Explained Variance Ratio:")
print(lda.explained_variance_ratio_)

# Create DataFrame
lda_df = pd.DataFrame(
    X_lda,
    columns=["LD1", "LD2"]
)

# Visualise the reduced data
plt.figure(figsize=(8, 6))

plt.scatter(
    lda_df["LD1"],
    lda_df["LD2"],
    c=y
)

plt.xlabel("Linear Discriminant 1")
plt.ylabel("Linear Discriminant 2")
plt.title("LDA - Iris Dataset")

plt.show()
```

**Explanation:**

1. Load the Iris dataset with class labels.
2. Standardise the input features.
3. Create an LDA object with two components.
4. Fit the LDA model using the input data and class labels.
5. Transform the original data into two discriminant dimensions.
6. Display the explained discriminant information.
7. Visualise the reduced dataset.

## 12.7 Applications of LDA

1. Face recognition.
2. Medical diagnosis and classification.
3. Pattern recognition.
4. Document classification.
5. Customer classification.
6. Image recognition.
7. Bioinformatics.
8. Predictive classification systems.

## 12.8 Advantages of LDA

1. Reduces the dimensionality of labelled data.
2. Maximises separation between different classes.
3. Uses class information during feature extraction.
4. Can improve classification performance.
5. Provides a relatively interpretable linear projection.

## 12.9 Limitations of LDA

1. Requires labelled training data.
2. Assumes that classes can be reasonably separated using linear combinations of features.
3. Standard LDA relies on assumptions about class distributions and covariance.
4. Performance may decrease when assumptions are strongly violated.
5. Cannot produce more than C - 1 discriminant components for C classes.
6. May be affected by outliers and multicollinearity.

---

# 13. Difference Between PCA and LDA

PCA and LDA are two important dimensionality reduction techniques, but they have different objectives and working principles.

| Comparison | Principal Component Analysis (PCA) | Linear Discriminant Analysis (LDA) |
|---|---|---|
| Full Form | Principal Component Analysis | Linear Discriminant Analysis |
| Learning Type | Unsupervised | Supervised |
| Class Labels | Does not require class labels. | Requires class labels. |
| Main Objective | Maximises the variance of projected data. | Maximises separation between different classes. |
| Approach | Finds directions with maximum variance. | Finds directions with maximum class discrimination. |
| Focus | Overall data variation. | Class separability. |
| Components | Principal Components (PCs). | Linear Discriminants (LDs). |
| Maximum Components | At most the number of original features. | At most the minimum of the number of features and classes minus one. |
| Data Requirement | Numerical features. | Numerical features and class labels. |
| Application | Data compression and visualisation. | Classification and class separation. |
| Example | Reducing 100 features to 10 components. | Separating different categories of medical images. |

## 13.1 When to Use PCA and LDA?

| Situation | Suitable Technique | Reason |
|---|---|---|
| Dataset does not have class labels. | PCA | Does not require labelled data. |
| Goal is to preserve maximum variance. | PCA | Finds directions with maximum variance. |
| Goal is to separate different classes. | LDA | Uses class labels to maximise separation. |
| Reducing features for visualisation. | PCA | Useful for exploring overall data structure. |
| Improving class discrimination. | LDA | Finds discriminative directions. |
| Dataset has many correlated numerical features. | PCA | Creates uncorrelated principal components. |

## 13.2 Important Difference to Remember

**PCA:** Focuses on preserving maximum variance in the dataset, regardless of class labels.

**LDA:** Focuses on finding directions that best separate known classes.

For example, PCA may preserve directions with large variation even if they do not help distinguish classes. LDA specifically uses class information to find discriminative directions.

---

# 14. Overall Summary

| Topic | Main Concept | Important Example |
|---|---|---|
| Geometric Models | Use distances and geometrical relationships. | KNN, SVM |
| Probabilistic Models | Use probability to handle uncertainty. | Naive Bayes |
| Logical Models | Use rules and decision structures. | Decision Trees |
| Grouping Models | Group similar data points. | K-Means |
| Grading Models | Assign scores and rankings. | Learning to Rank |
| Parametric Models | Use a fixed number of parameters. | Linear Regression |
| Non-Parametric Models | Use flexible model structures. | KNN |
| Feature Engineering | Creates and improves useful input features. | Feature creation and selection |
| Feature Transformation | Converts features into suitable representations. | Normalisation and standardisation |
| Dimensionality Reduction | Reduces the number of features. | PCA and LDA |
| PCA | Preserves maximum variance. | Unsupervised dimensionality reduction |
| LDA | Maximises class separation. | Supervised dimensionality reduction |

# 15. Important Points to Remember

1. Geometric models use distances, directions, and decision boundaries.
2. Probabilistic models use probability theory to estimate possible outcomes.
3. Logical models use rules and decision structures.
4. Grouping models identify similar data points and create clusters.
5. Grading models assign scores and rankings to observations.
6. Parametric models have a fixed number of parameters.
7. Non-parametric models have flexible structures that can grow with data.
8. Feature Engineering improves the quality and usefulness of input features.
9. Feature Transformation converts data into a suitable mathematical representation.
10. Dimensionality Reduction decreases the number of input features.
11. Feature Selection chooses existing important features.
12. Feature Extraction creates new features from existing ones.
13. PCA is an unsupervised technique that maximises variance.
14. LDA is a supervised technique that maximises class separation.
15. PCA does not require class labels, whereas LDA requires labelled data.
16. Both PCA and LDA are commonly used for dimensionality reduction and data visualisation.

