import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

print("⚙️ Step 1: Generating Realistic Business Telecom Dataset...")
np.random.seed(42)
n_samples = 10000

# Generating dummy customer parameters
data = {
    "CustomerID": range(10001, 10001 + n_samples),
    "Account_Age_Months": np.random.randint(1, 72, n_samples),
    "Monthly_Charges": np.random.uniform(20.0, 120.0, n_samples),
    "Total_Charges": lambda d: d["Account_Age_Months"] * d["Monthly_Charges"] * np.random.uniform(0.9, 1.1, n_samples),
    "Customer_Service_Calls": np.random.poisson(1.5, n_samples),
    "Data_Usage_GB": np.random.exponential(15, n_samples)
}
# Execute the functional dependency for Total Charges
data["Total_Charges"] = data["Account_Age_Months"] * data["Monthly_Charges"] * np.random.uniform(0.9, 1.1, n_samples)
df = pd.DataFrame(data)

# Generate a smart target label: higher service calls and high charges = higher likelihood to churn
churn_probability = (df["Customer_Service_Calls"] * 0.25) + (df["Monthly_Charges"] * 0.005) - (df["Account_Age_Months"] * 0.01)
df["Churn"] = (churn_probability > np.percentile(churn_probability, 80)).astype(int)

print(f"📊 Dataset created successfully: {df.shape[0]} rows, {df.shape[1]} columns.")

# --- PREPROCESSING & SPLITTING ---
print("\n⚙️ Step 2: Preprocessing Data and Feature Engineering...")
X = df.drop(columns=["CustomerID", "Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- MODEL TRAINING ---
print("⚙️ Step 3: Training Production-Ready Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
model.fit(X_train_scaled, y_train)

# --- EVALUATION ---
print("\n🔬 Step 4: Pipeline Evaluation (Freelance Ingestion Format)")
predictions = model.predict(X_test_scaled)

print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, predictions)
print(f"True Negatives (Kept Customers): {cm[0][0]}")
print(f"False Positives (False Alarms): {cm[0][1]}")
print(f"False Negatives (Missed Churners): {cm[1][0]}")
print(f"True Positives (Correctly Caught Churners): {cm[1][1]}")

print("\n--- Business Performance Metrics ---")
print(classification_report(y_test, predictions))

# --- FEATURE IMPORTANCE (The Insight Layer Clients Pay For) ---
print("💡 Step 5: Extracting Actionable Insights for Executive Review...")
importances = model.feature_importances_
feature_summary = pd.DataFrame({
    "Business Metric": X.columns,
    "Impact Value (Relative Importance)": importances
}).sort_values(by="Impact Value (Relative Importance)", ascending=False)

print("\nWhere the Client Needs to Focus Business Operations:")
print(feature_summary.to_string(index=False))