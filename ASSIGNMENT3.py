#!/usr/bin/env python
# coding: utf-8

# Name:Krish Lodha
# 
# Prn:1032232193
# 
# Roll No:13
# 
# Problem Statement : To Implement K-Fold CV on Tree Based Classifier

# In[1]:


# Objectives:
# To study tree-based classifier
# To implement kfold cv on the give tree-based classifier using python


# In[2]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# The data has been split into two groups:
# 
# training set (train.csv)
# test set (test.csv)
# The training set should be used to build your machine learning models. For the training set, we provide the outcome (also known as the “ground truth”) for each passenger. Your model will be based on “features” like passengers’ gender and class. You can also use feature engineering to create new features.
# 
# The test set should be used to see how well your model performs on unseen data. For the test set, we do not provide the ground truth for each passenger. It is your job to predict these outcomes. For each passenger in the test set, use the model you trained to predict whether or not they survived the sinking of the Titanic.
# 
# We also include gender_submission.csv, a set of predictions that assume all and only female passengers survive, as an example of what a submission file should look like.

# In[3]:


#Load Dataset
df = pd.read_csv("./datasets/train.csv")


# Features (all columns except 'HeartDisease')
df = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Survived"]] 
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Age"].fillna(df["Age"].median(), inplace=True)

X = df.drop("Survived", axis=1)
y = df["Survived"]

# X = df.iloc[:, :-1]  # Features
# y = df.iloc[:, -1]   # Target


# Train test split

# In[4]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Decision Tree Classifier

# In[5]:


dt_model = DecisionTreeClassifier(
    criterion='entropy',    # 'gini' for CART or 'entropy' for C4.5-like
    max_depth=4,
    random_state=42
)
dt_model.fit(X_train, y_train)


# Predictions and Evaluation

# In[6]:


y_pred = dt_model.predict(X_test)
print("Accuracy on Test Data:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# confusion matrix

# In[7]:


cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)


# In[8]:


# Visualization
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Diabetes','Diabetes'], yticklabels=['No Diabetes','Diabetes'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Decision Tree (Diabetes Dataset)")
plt.show()


# In[9]:


#Kfold cross validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(dt_model, X, y, cv=kf)
print("\nScores for each fold:", cv_scores)
print("Mean Accuracy (Cross-Validation):", cv_scores.mean())


# Accuracy before CV : 69.5%
# Accuracy after CV : 73.9%

# In[10]:


#Decision tree visualization
plt.figure(figsize=(18,10))
plot_tree(dt_model, feature_names=X.columns, class_names=['No Diabetes','Diabetes'], filled=True)
plt.title("Decision Tree Visualization")
plt.show()


# In[11]:


from sklearn.model_selection import GridSearchCV

# Define parameter grid for DecisionTreeClassifier
param_grid = {
    'max_depth': [2, 4, 6, 8, 10],
    'min_samples_split': [2, 4, 6],
    'min_samples_leaf': [1, 2, 4],
    'criterion': ['gini', 'entropy']
}

# GridSearchCV setup
grid = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5)
grid.fit(X, y)

print("Best parameters:", grid.best_params_)
print("Best cross-validated accuracy:", grid.best_score_)


# In[12]:


DecisionTreeClassifier().get_params()


# K-Fold: How to get feasible values
# 
# k must be ≤ dataset size (obvious, but easy to overlook).
# Larger 𝑘
# k → less bias, more variance, longer training time.
# Smaller 𝑘
# k → more bias, less variance, faster training.
# 
# 

# Grid Search is a technique to find the best combination of hyperparameters for a machine learning model.
# 
# You define a grid (dictionary) of possible values for each parameter.
# The algorithm trains and evaluates the model for every possible combination using cross-validation.
# It selects the combination that gives the highest score (e.g., accuracy).
