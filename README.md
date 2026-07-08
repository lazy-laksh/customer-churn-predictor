# Enterprise Customer Churn Prediction Pipeline

An end-to-end Machine Learning Proof of Concept (PoC) designed to forecast customer attrition (churn) and identify key operational friction points. Built using a Random Forest ensemble architecture with stratified feature scaling to deliver highly interpretable business insights.

## 🚀 Business Value
Acquiring a new customer costs 5x more than retaining an existing one. This predictive framework automatically identifies high-risk customers prior to account closure, enabling marketing teams to launch targeted retention campaigns and operations teams to isolate systemic product issues.

## 🛠️ Data Pipeline Architecture & Features
* **Synthetic Cohort Generation:** Engineers a balanced 10,000-record dataset reflecting realistic telecom parameters (Account Age, Data Usage, Invoicing Metrics, Support Frequency).
* **Robust Feature Scaling:** Uses `StandardScaler` to normalize disparate numeric dimensions (e.g., age vs total charges) preventing model bias.
* **Stratified Split Validation:** Maintains precise target variable distributions across train/test splits to guarantee production evaluation accuracy.
* **Operational Insight Layer:** Extracts model feature importances to translate statistical weights into explicit business optimization strategies.

## 📈 Model Performance Breakdown
The pipeline achieves a production-ready classification benchmark:
* **Overall Accuracy:** 99%
* **Churn Class Precision:** 98%
* **Churn Class Recall:** 97%

## ⚙️ How to Setup and Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/lazy-laksh/customer-churn-predictor.git](https://github.com/lazy-laksh/customer-churn-predictor.git)