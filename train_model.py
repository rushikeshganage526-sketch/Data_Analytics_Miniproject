import os
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# 1. Dataset Collection & Loading
df = pd.read_csv("Crop_recommendation.csv")
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())

# 2. Data Cleaning & Preprocessing
print("\nMissing Values:\n", df.isnull().sum())
print("Duplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates()

# 3. Exploratory Data Analysis (EDA) & Statistical Analysis
print("\nSummary Statistics:\n", df.describe())

# ANOVA Hypothesis Test: Does Nitrogen (N) significantly differ across crops?
groups = [group["N"].values for name, group in df.groupby("label")]
f_stat, p_val = stats.f_oneway(*groups)
print(f"\nANOVA Test for Nitrogen (N) across crops: F={f_stat:.2f}, p-value={p_val:.4e}")
if p_val < 0.05:
    print("Result: Reject H0 — Nitrogen levels differ significantly across crops.")

# Save Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.drop("label", axis=1).corr(), annot=True, cmap="YlGn", fmt=".2f")
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png")
plt.close()

# 4. Feature Engineering
df["NPK_Total"] = df["N"] + df["P"] + df["K"]
df["Temp_Humidity_Index"] = df["temperature"] * (df["humidity"] / 100.0)

le = LabelEncoder()
X = df.drop("label", axis=1)
y = le.fit_transform(df["label"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Model Selection, Training & Comparison
models = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), True),
    "KNN": (KNeighborsClassifier(n_neighbors=5), True),
    "Decision Tree": (DecisionTreeClassifier(random_state=42), False),
    "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42), False),
    "SVM": (SVC(kernel="rbf", probability=True, random_state=42), True),
}

results = []
best_acc = 0
best_model_name = ""
best_model = None

print("\n--- Model Comparison ---")
for name, (model, use_scaling) in models.items():
    Xtr = X_train_scaled if use_scaling else X_train
    Xte = X_test_scaled if use_scaling else X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    acc = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, Xtr, y_train, cv=5)

    results.append({
        "Model": name,
        "Test Accuracy": round(acc * 100, 2),
        "CV Mean Accuracy": round(cv_scores.mean() * 100, 2),
    })
    print(f"{name}: Test Acc = {acc*100:.2f}% | 5-Fold CV = {cv_scores.mean()*100:.2f}%")

    if acc > best_acc:
        best_acc = acc
        best_model_name = name
        best_model = model

# 6. Hyperparameter Optimization (Random Forest)
param_grid = {"n_estimators": [100, 200], "max_depth": [None, 15, 25]}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, n_jobs=-1)
grid.fit(X_train, y_train)
rf_best = grid.best_estimator_
rf_acc = accuracy_score(y_test, rf_best.predict(X_test))
print(f"\nTuned Random Forest Best Params: {grid.best_params_} | Test Acc: {rf_acc*100:.2f}%")

if rf_acc >= best_acc:
    best_model = rf_best
    best_model_name = "Tuned Random Forest"
    best_acc = rf_acc

print(f"\nSelected Best Model: {best_model_name} ({best_acc*100:.2f}%)")

res_df = pd.DataFrame(results)
plt.figure(figsize=(8, 4))
sns.barplot(data=res_df, x="Model", y="Test Accuracy", palette="viridis")
plt.ylim(80, 101)
plt.title("Algorithm Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.tight_layout()
plt.savefig("plots/model_comparison.png")
plt.close()

joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(le, "models/label_encoder.pkl")
joblib.dump(best_model_name, "models/model_meta.pkl")
res_df.to_csv("models/model_results.csv", index=False)
print("Models and plots saved successfully!")
