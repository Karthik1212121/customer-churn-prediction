import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("customer_churn.csv")

# Display first 5 rows
print("First 5 rows:")
print(df.head())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Dataset information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Customer churn distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())
# Data cleaning
print("\n--- Data Cleaning ---")

# Convert TotalCharges into numeric values
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values after conversion
print("\nMissing TotalCharges:")
print(df["TotalCharges"].isnull().sum())

# Remove rows with missing TotalCharges
df = df.dropna(subset=["TotalCharges"])

# Remove duplicate records
df = df.drop_duplicates()

# Remove unnecessary customer ID column
df = df.drop(columns=["customerID"])

# Convert target variable into numerical values
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Display cleaned dataset
print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum().sum())

print("\nData Cleaning Completed Successfully!")

# Exploratory Data Analysis
import matplotlib.pyplot as plt
import seaborn as sns

print("\n--- Exploratory Data Analysis ---")

sns.set_theme(style="whitegrid")

# 1. Customer Churn Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn", hue="Churn",
              palette="Set2", legend=False)
plt.title("Customer Churn Distribution")
plt.xlabel("Customer Status")
plt.ylabel("Number of Customers")
plt.xticks([0, 1], ["Retained", "Churned"])
plt.tight_layout()
plt.savefig("churn_distribution.png", dpi=300)
plt.close()

# 2. Churn by Contract Type
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="Contract", hue="Churn",
              palette="Set2")
plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("contract_churn.png", dpi=300)
plt.close()

# 3. Monthly Charges vs Churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges",
            hue="Churn", palette="Set2", legend=False)
plt.title("Monthly Charges vs Customer Churn")
plt.xticks([0, 1], ["Retained", "Churned"])
plt.tight_layout()
plt.savefig("monthly_charges_churn.png", dpi=300)
plt.close()

# 4. Customer Tenure vs Churn
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="tenure", hue="Churn",
             bins=30, palette="Set1")
plt.title("Customer Tenure vs Churn")
plt.xlabel("Tenure in Months")
plt.tight_layout()
plt.savefig("tenure_churn.png", dpi=300)
plt.close()

print("\nAll 4 visualization charts saved successfully!")
print("EDA Completed Successfully!")

# Feature Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

print("\n--- Feature Preprocessing ---")

# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Identify categorical and numerical columns
categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

# Create preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_columns)
    ]
)

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Dataset Shape:")
print(X_train.shape)

print("\nTesting Dataset Shape:")
print(X_test.shape)

print("\nFeature Preprocessing Setup Completed!")

# Machine Learning Model Training
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import cross_validate

print("\n--- Machine Learning Model Training ---")

# Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

results = []
trained_models = {}

# Train and compare models
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring=[
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]
    )

    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1 Score": scores["test_f1"].mean(),
        "ROC AUC": scores["test_roc_auc"].mean()
    })

    print(f"\n{name} trained successfully!")

# Model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC AUC", ascending=False
)

print("\nModel Comparison Results:")
print(results_df.to_string(index=False))

# Select best model
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBest Performing Model:")
print(best_model_name)

print("\nModel Training Completed Successfully!")

# Final Model Evaluation
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve
)

print("\n--- Final Model Evaluation ---")

# Predict on unseen test data
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

# Display evaluation metrics
print("Best Model:", best_model_name)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Test Precision:", precision_score(y_test, y_pred))
print("Test Recall:", recall_score(y_test, y_pred))
print("Test F1 Score:", f1_score(y_test, y_pred))
print("Test ROC AUC:", roc_auc_score(y_test, y_prob))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Retained", "Churned"]
))

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Retained", "Churned"],
    yticklabels=["Retained", "Churned"]
)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

# 2. Model Comparison Chart
results_df.set_index("Model").plot(
    kind="bar", figsize=(12, 6)
)
plt.title("Machine Learning Model Comparison")
plt.ylabel("Performance Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.close()

# 3. ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(
    fpr, tpr,
    label=f"{best_model_name} (AUC = {auc_score:.3f})"
)
plt.plot([0, 1], [0, 1], "k--")
plt.title("ROC Curve - Customer Churn Prediction")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=300)
plt.close()

print("\nAll 3 evaluation charts saved successfully!")
print("Model Evaluation Completed Successfully!")

# Save Trained Machine Learning Model

import joblib

print("\n--- Saving Trained Model ---")

# Save the trained model
joblib.dump(best_model, "churn_model.pkl")

# Save input feature names
joblib.dump(X_train.columns.tolist(), "feature_columns.pkl")


# Save cross-validation model comparison results
results_df.to_csv("model_results.csv", index=False)

# Save final test evaluation results
test_results_df = pd.DataFrame([{
    "Model": best_model_name,
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1 Score": f1_score(y_test, y_pred),
    "ROC AUC": roc_auc_score(y_test, y_prob)
}])

test_results_df.to_csv("test_results.csv", index=False)

print("Final test evaluation results saved successfully!")


# Verify the saved model
loaded_model = joblib.load("churn_model.pkl")

sample_prediction = loaded_model.predict(X_test.iloc[[0]])

sample_probability = loaded_model.predict_proba(
    X_test.iloc[[0]]
)[0][1]

print("Saved Model:", best_model_name)
print("Sample Prediction:", sample_prediction[0])
print(f"Churn Probability: {sample_probability:.2%}")

print("\nModel saved successfully!")
print("Feature columns saved successfully!")
print("Model results saved successfully!")