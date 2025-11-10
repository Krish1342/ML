#!/usr/bin/env python
# coding: utf-8

# **Create your own binary class dataset with 5 features (Exploratory Variable) and atleast 30 observations. Numerical or categorical attributes in data values. CSV file.**

# Name:Krish Lodha
#
# Prn:1032232193
#
# Roll No:13
#
# Problem Statement: Describing the dataset, EDA

# In[54]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# In[55]:


data = {
    "ApplicantID": list(range(1, 31)),
    "Gender": [
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
    ],
    "Age": [
        25,
        45,
        35,
        29,
        42,
        31,
        50,
        33,
        27,
        46,
        39,
        28,
        48,
        35,
        30,
        40,
        26,
        38,
        44,
        32,
        29,
        37,
        41,
        34,
        36,
        30,
        47,
        43,
        28,
        39,
    ],
    "Income": [
        32000,
        54000,
        28000,
        39000,
        20000,
        47000,
        25000,
        43000,
        31000,
        62000,
        36000,
        40000,
        22000,
        52000,
        33000,
        56000,
        27000,
        48000,
        24000,
        41000,
        30000,
        51000,
        26000,
        49000,
        34000,
        45000,
        23000,
        50000,
        31000,
        46000,
    ],
    "EducationLevel": [
        "Bachelor",
        "Master",
        "HighSchool",
        "Bachelor",
        "HighSchool",
        "Master",
        "HighSchool",
        "Bachelor",
        "Bachelor",
        "PhD",
        "Bachelor",
        "Master",
        "HighSchool",
        "Master",
        "Bachelor",
        "PhD",
        "HighSchool",
        "Bachelor",
        "HighSchool",
        "Bachelor",
        "Bachelor",
        "Master",
        "HighSchool",
        "Bachelor",
        "Bachelor",
        "Master",
        "HighSchool",
        "Master",
        "Bachelor",
        "Master",
    ],
    "CreditScore": [
        670,
        720,
        580,
        650,
        500,
        700,
        590,
        680,
        600,
        750,
        640,
        710,
        520,
        730,
        610,
        740,
        590,
        690,
        550,
        660,
        600,
        720,
        570,
        700,
        620,
        680,
        530,
        710,
        610,
        690,
    ],
    "LoanApproved": [
        1,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        1,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
    ],
}

df = pd.DataFrame(data)
df.to_csv("loan_dataset.csv", index=False)
print("Dataset created and saved as loan_dataset.csv")


# In[56]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# In[57]:


### Load the dataset
df = pd.read_csv("datasets/diabetes.csv")

df.head()


# In[58]:


# Display from row 4 to 12
df.iloc[3:12]


# In[59]:


# Display first 19 records of the dataset
df.head(19)


# In[60]:


# Identify missing values for each row
df.isnull()


# In[61]:


# Total count of missing values per row
df.isnull().sum(axis=1)


# In[62]:


# Display numeric attributes
df.select_dtypes(include=[np.number]).head()


# In[63]:


# Remove duplicate rows if any
df = df.drop_duplicates()

# Example: Detect outliers using Z-score for numeric columns
from scipy.stats import zscore

numeric_cols = df.select_dtypes(include=[np.number]).columns
z_scores = np.abs(zscore(df[numeric_cols]))
outliers = (z_scores > 3).any(axis=1)
print("Number of outliers:", outliers.sum())
# Optionally, remove outliers
df_no_outliers = df[~outliers]


# In[64]:


# Replace missing values with zero
df_zero_imputed = df.fillna(0)

print("Zero Imputed Data:")
print(df_zero_imputed)


# Replace missing values with mean,median for numeric columns and mode for categorical column

# In[65]:


df_mean_imputed = df.fillna(df.mean(numeric_only=True))

df_median_imputed = df.fillna(df.median(numeric_only=True))

for col in df.select_dtypes(include=["object"]).columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("Mean Imputed Data:")
print(df_mean_imputed)


# In[66]:


print("Median Imputed Data:")
print(df_median_imputed)


# Split the data into independent (X) and dependent (y) variables

# In[67]:


X = df.drop("Outcome", axis=1)
y = df["Outcome"]
print("Independent Variables (X):")
print(X)


# In[68]:


print("Dependent Variable (y):")
print(y)


# Encoding the datasets by using labelencoder and onehotencoder

# In[69]:


from sklearn.preprocessing import LabelEncoder

# Load the dataset
df = pd.read_csv("loan_dataset.csv")

# One-hot encoding for categorical columns
df_onehot = pd.get_dummies(df, columns=["Gender", "EducationLevel"])

# Label encoding for 'Gender' and 'EducationLevel'
le_gender = LabelEncoder()
le_edu = LabelEncoder()
df_label = df.copy()
df_label["Gender"] = le_gender.fit_transform(df_label["Gender"])
df_label["EducationLevel"] = le_edu.fit_transform(df_label["EducationLevel"])

print("One-hot encoded DataFrame:")
print(df_onehot.head())

print("\nLabel encoded DataFrame:")
print(df_label.head())


# Scaling the dataset using MinMaxScaler and StandardScaler

# In[70]:


from sklearn.preprocessing import MinMaxScaler, StandardScaler

# For demonstration, use the label encoded DataFrame (df_label)
# Exclude the target column 'LoanApproved' from scaling
features = df_label.drop(["ApplicantID", "LoanApproved"], axis=1)

# Normalization (Min-Max Scaling)
minmax_scaler = MinMaxScaler()
features_minmax = minmax_scaler.fit_transform(features)
df_minmax = pd.DataFrame(features_minmax, columns=features.columns)
print("Min-Max Normalized Data:")
print(df_minmax.head())

# Standardization (Z-score Scaling)
standard_scaler = StandardScaler()
features_standard = standard_scaler.fit_transform(features)
df_standard = pd.DataFrame(features_standard, columns=features.columns)
print("\nStandard Scaled Data:")


#
# Load the diabetes dataset

# In[71]:


df = pd.read_csv("datasets/diabetes.csv")


# 1. Pie Chart: Distribution of Outcome (Univariate):

# In[72]:


plt.figure(figsize=(5, 5))
outcome_counts = df["Outcome"].value_counts()
plt.pie(outcome_counts, autopct="%1.1f%%", labels=["No Diabetes", "Diabetes"])
plt.title("Diabetes Outcome Distribution")
plt.ylabel("")
plt.show()


# 2. Histogram: Age distribution (Univariate): Shows the distribution of Age

# In[73]:


plt.figure(figsize=(6, 4))
plt.hist(df["Age"], bins=10, color="skyblue", edgecolor="black")
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()


# 3. Bar Plot: Average Glucose by Outcome (Bivariate): Shows the average glucose levels for diabetic and non-diabetic patients

# In[74]:


plt.figure(figsize=(6, 4))
sns.barplot(x="Outcome", y="Glucose", data=df, ci=None)
plt.title("Average Glucose by Outcome")
plt.xlabel("Outcome (0=No, 1=Yes)")
plt.ylabel("Average Glucose")
plt.show()


# 4. Scatter Plot: Glucose vs BMI (Bivariate): Shows how Glucose and BMI are related

# In[75]:


plt.figure(figsize=(6, 4))
sns.scatterplot(x="Glucose", y="BMI", hue="Outcome", data=df)
plt.title("Glucose vs BMI")
plt.xlabel("Glucose")
plt.ylabel("BMI")
plt.show()


#  5. Box Plot: Blood Pressure by Outcome (Bivariate): Shows the distribution of Blood Pressure for each Outcome

# In[76]:


plt.figure(figsize=(6, 4))
sns.boxplot(x="Outcome", y="BloodPressure", data=df)
plt.title("Blood Pressure by Outcome")
plt.xlabel("Outcome (0=No, 1=Yes)")
plt.ylabel("Blood Pressure")
plt.show()


# 6. KDE Plot: BMI (Univariate): Shows the distribution of BMI

# In[77]:


plt.figure(figsize=(6, 4))
sns.kdeplot(data=df, x="BMI", fill=True)
plt.title("KDE Plot of BMI")
plt.xlabel("BMI")
plt.show()


# 7. Correlation Matrix and Heatmap: Shows the correlation between different features

# In[78]:


plt.figure(figsize=(10, 8))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix Heatmap")


# Plotting the feature importance chart

# In[79]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the diabetes dataset
df = pd.read_csv("datasets/diabetes.csv")

correlations = df.corr(numeric_only=True)["Outcome"].drop("Outcome")
print("Feature correlation with Outcome:")
print(correlations)

# Plot the correlation scores as feature importance
plt.figure(figsize=(8, 5))
correlations.sort_values().plot(kind="barh", color="teal")
plt.title("Feature Importance (Correlation with Outcome)")
plt.xlabel("Correlation Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()


# In[ ]:
