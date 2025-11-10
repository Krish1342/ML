#!/usr/bin/env python
# coding: utf-8

# Name:Krish Lodha
#
# Prn:1032232193
#
# Roll No:13
#
# Problem Statement: Implementing KNN and NaiveBayes

# Import Libraries

# In[10]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display


# Read Datasets
#
# The datasets contains values for guessing if the person has heart disease or not

# In[11]:


df = pd.read_csv("datasets/heart.csv")


# Encoding categorical columns

# In[12]:


le = LabelEncoder()
for col in ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]:
    df[col] = le.fit_transform(df[col])


# Splitting the data

# In[13]:


X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Scaling the data

# In[14]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_mnb = np.maximum(X_train, 0)
X_test_mnb = np.maximum(X_test, 0)


# Evaluating the model

# In[15]:


def evaluate_model(name, y_true, y_pred):
    print(f"\n===== {name} Evaluation =====")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1 Score:", f1_score(y_true, y_pred))
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="viridis")
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))


# Models

# In[16]:


models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "GaussianNB": GaussianNB(),
    "MultinomialNB": MultinomialNB(),
    "BernoulliNB": BernoulliNB(),
}

models["KNN"].fit(X_train_scaled, y_train)
models["GaussianNB"].fit(X_train_scaled, y_train)
models["MultinomialNB"].fit(X_train_mnb, y_train)
models["BernoulliNB"].fit(X_train_scaled, y_train)


#
# Predictions and evaluations

# In[17]:


for name, model in models.items():
    if name == "MultinomialNB":
        preds = model.predict(X_test_mnb)
    else:
        preds = model.predict(X_test_scaled)
    evaluate_model(name, y_test, preds)


# Custom Evaluation Metrics

# In[19]:


def custom_accuracy(y_true, y_pred):
    # Accuracy = (TP + TN) / ALL
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return (tp + tn) / (tp + tn + fp + fn)


def custom_precision(y_true, y_pred):
    # Precision = TP / (TP + FP)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return tp / (tp + fp) if (tp + fp) > 0 else 0


def custom_recall(y_true, y_pred):
    # Recall = TP / (TP + FN)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp / (tp + fn) if (tp + fn) > 0 else 0


def custom_f1(y_true, y_pred):
    # F1 Score = 2 * (Precision * Recall) / (Precision + Recall)
    prec = custom_precision(y_true, y_pred)
    rec = custom_recall(y_true, y_pred)
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0


# Store predictions for custom metrics
knn_preds = models["KNN"].predict(X_test_scaled)
gaussiannb_preds = models["GaussianNB"].predict(X_test_scaled)
multinb_preds = models["MultinomialNB"].predict(X_test_mnb)
bernoullinb_preds = models["BernoulliNB"].predict(X_test_scaled)

# Prepare list for results
model_predictions = [
    ("KNN", knn_preds),
    ("GaussianNB", gaussiannb_preds),
    ("MultinomialNB", multinb_preds),
    ("BernoulliNB", bernoullinb_preds),
]

# Calculate custom metrics
results = []
for name, preds in model_predictions:
    acc = custom_accuracy(y_test.values, preds)
    prec = custom_precision(y_test.values, preds)
    rec = custom_recall(y_test.values, preds)
    f1 = custom_f1(y_test.values, preds)
    results.append(
        {
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
        }
    )

# Convert to DataFrame
results_df = pd.DataFrame(results)
display(results_df)

# Plot comparison
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
results_df.set_index("Model")[metrics].plot(kind="bar", figsize=(10, 6))
plt.title("Classifier Performance Comparison (Custom Metrics)")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.show()


# Comparison between different classification models
#
#
# | Model         |   Accuracy |  Precision |     Recall |   F1 Score | Best in Metric?           |
# | ------------- | ---------: | ---------: | ---------: | ---------: | ------------------------- |
# | **KNN**       | **0.8478** | **0.9072** |     0.8224 | **0.8627** | Accuracy, Precision, F1   |
# | GaussianNB    |     0.8424 |     0.8824 | **0.8411** |     0.8612 | Recall                    |
# | MultinomialNB |     0.6033 |     0.7361 |     0.4953 |     0.5922 | None                      |
# | BernoulliNB   |     0.8207 |     0.8936 |     0.7850 |     0.8358 | None                      |
#
# Summary:
#
# -> KNN is the overall winner with the best Accuracy, Precision, and F1 Score.
#
# -> GaussianNB has the best Recall (meaning it finds more true positives).
#
# ->MultinomialNB performs significantly worse than others.
#
# ->BernoulliNB is decent but not top in any metric.
#
