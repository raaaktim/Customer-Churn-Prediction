# 📊 End-to-End Telecom Churn Prediction & Risk Analysis System

## 📝 Project Overview
In the highly competitive telecommunications industry, retaining existing customers is more cost-effective than acquiring new ones. This project provides a comprehensive **Machine Learning solution** to identify at-risk customers (churn) before they leave. 

Unlike static data science projects, this system features a **Dynamic Inference Engine** via a Streamlit web application, allowing business users to predict churn for individual customers or process entire datasets in bulk.

---

## 🛠️ The Technical Pipeline

### 1. Logic-Based Data Synthesis (`generate_data.py`)
To simulate a real-world environment, a synthetic dataset of **3,000 customers** was generated using a **logit-based probability model**. 
*   **Engineered Trends:** Churn probability was weighted based on business logic:
    *   **Contract Type:** "Month-to-month" users have significantly higher churn rates due to low exit barriers.
    *   **Tenure:** New customers show higher volatility (negative correlation).
    *   **Cost:** Higher monthly charges increase the likelihood of "bill shock" churn.

### 2. Exploratory Data Analysis (`eda.py`)
Statistical analysis confirmed the following:
*   **Loyalty Correlation:** A strong negative correlation (**-0.48**) between Tenure and Churn.
*   **Price Sensitivity:** A positive correlation (**0.23**) between Monthly Charges and Churn.

### 3. Feature Engineering & Preprocessing (`preprocess.py`)
To prepare raw data for the AI "brain," the following transformations were applied:
*   **One-Hot Encoding:** Categorical text (Gender, Contract Type) was converted into numerical binary format.
*   **Standard Scaling:** Used `StandardScaler` to normalize numerical features (Tenure, Charges) to ensure the model treats all features with equal mathematical weight.
*   **Pipeline Persistence:** The scaler was saved as `scaler.joblib` to ensure future "new" data is transformed exactly like the training data.

### 4. Machine Learning Model (`train_model.py`)
*   **Algorithm:** **Random Forest Classifier** (Ensemble Learning).
*   **Architecture:** 100 Decision Trees working in parallel to vote on the final outcome.
*   **Metric Focus:** While accuracy is important, we prioritized **Recall** (the ability to catch as many churners as possible) to maximize business impact.

---

## 📈 Performance Results

| Metric | Score | Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | **~80%** | Overall correctness on unseen test data. |
| **Precision** | **~74%** | Accuracy of the "Churn" warnings (low false alarms). |
| **Recall** | **~72%** | The "Catch Rate"—successfully identified 72% of all actual churners. |

---

## 💻 Web Application Features (`app.py`)

The project concludes with a production-ready **Streamlit dashboard** featuring two distinct modes:

1.  **Individual Health Check:** Allows agents to input customer details manually (Tenure, Contract, Charges) to get an instant risk assessment and probability score.
2.  **Bulk CSV Prediction:** Allows managers to upload an entire customer list. The system processes the data, identifies at-risk individuals, and provides a **downloadable CSV report** for the marketing team.

---

## 📂 Project Structure
```text
├── app.py                # Streamlit Web Application (UI)
├── generate_data.py      # Synthetic Data Generation Script
├── eda.py                # Exploratory Data Analysis & Visuals
├── preprocess.py         # Feature Engineering & Scaling Pipeline
├── train_model.py        # Model Training & Serialization
├── evaluate.py           # Model Performance Testing
├── churn_rf_model.joblib # The Trained "Brain" (Saved Model)
├── scaler.joblib         # The Data Normalization "Key"
├── telecom_churn.csv     # The Raw Dataset
└── requirements.txt      # List of dependencies
