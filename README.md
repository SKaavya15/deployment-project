# Credit Card Fraud Detection using Machine Learning

## Project Overview

This project focuses on detecting fraudulent credit card transactions using Machine Learning. A Random Forest Classifier is trained on historical transaction data to identify suspicious transactions and classify them as either legitimate or fraudulent. The project includes data preprocessing, model training, evaluation, and deployment through a Streamlit web application.

---

## Problem Statement

Credit card fraud causes significant financial losses for banks and customers. Manual detection is time-consuming and inefficient. This project automates fraud detection by leveraging machine learning algorithms to identify fraudulent transactions in real time.

---

## Objectives

* Detect fraudulent credit card transactions.
* Analyze transaction patterns.
* Build a machine learning classification model.
* Evaluate model performance using standard metrics.
* Deploy the model using Streamlit.
* Allow users to upload transaction data and receive fraud predictions.

---

## Dataset Information

Dataset: Credit Card Fraud Detection Dataset

Features:

* Time
* V1 to V28 (PCA-transformed features)
* Amount
* Class (Target Variable)

Target Variable:

* 0 → Legitimate Transaction
* 1 → Fraudulent Transaction

Dataset Size:

* Records: 284,807
* Features: 31

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* Streamlit
* Pickle

---

## Project Workflow

### 1. Data Collection

Load the credit card transaction dataset.

### 2. Data Preprocessing

* Check for missing values.
* Remove duplicate records.
* Analyze class distribution.
* Separate features and target variable.

### 3. Train-Test Split

Split the dataset into:

* Training Set (80%)
* Testing Set (20%)

### 4. Model Training

Train a Random Forest Classifier on the training dataset.

### 5. Model Evaluation

Evaluate the model using:

* Accuracy Score
* Confusion Matrix
* Precision
* Recall
* F1 Score

### 6. Model Saving

Save the trained model using Pickle.

### 7. Deployment

Deploy the model through a Streamlit web application where users can upload transaction datasets and obtain fraud predictions.

---

## Project Structure

```text
Credit_Card_Fraud_Detection/
│
├── creditcard.csv
├── train_model.py
├── fraud_model.pkl
├── app.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd Credit_Card_Fraud_Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Model Training

```bash
python train_model.py
```

Output:

```text
Model Saved Successfully
```

A file named `fraud_model.pkl` will be generated.

---

## Running the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## How to Use

1. Launch the Streamlit application.
2. Upload a CSV file containing transaction data.
3. Click **Predict Fraud**.
4. View prediction results.
5. Download the prediction report as a CSV file.

---

## Evaluation Metrics

### Accuracy

Measures the overall correctness of predictions.

### Precision

Measures how many predicted fraud transactions are actually fraud.

### Recall

Measures how many actual fraud transactions are successfully detected.

### F1 Score

Provides a balance between Precision and Recall.

### Confusion Matrix

Displays the number of correct and incorrect predictions.

---

## Key Insights

* Fraudulent transactions account for a very small percentage of all transactions.
* The dataset is highly imbalanced.
* Random Forest effectively captures complex transaction patterns.
* Recall is particularly important because missing fraudulent transactions can lead to financial losses.
* Automated fraud detection improves transaction security and reduces manual effort.

---

## Expected Results

```text
Dataset Shape: (284807, 31)

Accuracy: 99%+

Fraudulent Transactions Detected Successfully

Prediction Results Generated


