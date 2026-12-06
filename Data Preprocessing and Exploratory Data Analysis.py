
# CodeOrbit Tech - Machine Learning Internship
# Task 1: Data Preprocessing and Exploratory Data Analysis

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.datasets import load_iris

# --------------------------------------------------
# STEP 1: LOAD THE DATASET
# --------------------------------------------------

print("STEP 1: Loading Dataset")

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target_names[iris.target]

print("\nFirst 5 rows of dataset:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Save original dataset
df.to_csv("outputs/iris_original.csv", index=False)


# --------------------------------------------------
# STEP 2: UNDERSTAND THE DATA
# --------------------------------------------------

print("\nSTEP 2: Dataset Information")

print("\nColumn names:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\nSummary Statistics:")
print(df.describe())

print("\nSpecies Count:")
print(df["species"].value_counts())


# --------------------------------------------------
# STEP 3: CHECK MISSING VALUES
# --------------------------------------------------

print("\nSTEP 3: Missing Values")

print(df.isnull().sum())

# Fill missing numerical values with median
for column in df.select_dtypes(include=np.number).columns:
    df[column] = df[column].fillna(df[column].median())

# Fill missing categorical values with mode
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].fillna(df[column].mode()[0])

print("\nMissing values after cleaning:")
print(df.isnull().sum())


# --------------------------------------------------
# STEP 4: REMOVE DUPLICATES
# --------------------------------------------------

print("\nSTEP 4: Duplicate Records")

duplicates = df.duplicated().sum()

print("Duplicate rows found:", duplicates)

df = df.drop_duplicates()

print("Rows after removing duplicates:", len(df))


# --------------------------------------------------
# STEP 5: DETECT AND HANDLE OUTLIERS
# --------------------------------------------------

print("\nSTEP 5: Outlier Detection")

numeric_columns = df.select_dtypes(include=np.number).columns

outlier_counts = {}

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    outlier_counts[column] = len(outliers)

    print(column, "Outliers:", len(outliers))

    # Handle outliers using IQR capping
    df[column] = df[column].clip(
        lower=lower_limit,
        upper=upper_limit
    )

print("\nOutlier handling completed.")


# --------------------------------------------------
# STEP 6: EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

print("\nSTEP 6: Exploratory Data Analysis")

print("\nFinal Summary Statistics:")
print(df.describe())

print("\nAverage measurements by species:")
print(df.groupby("species").mean(numeric_only=True))


# --------------------------------------------------
# STEP 7: VISUALIZATION
# --------------------------------------------------

print("\nSTEP 7: Creating Visualizations")

sns.set_theme(style="whitegrid")

# Graph 1: Species Distribution

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="species")

plt.title("Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")

plt.tight_layout()
plt.savefig("outputs/species_distribution.png")
plt.show()


# Graph 2: Feature Distribution

df[numeric_columns].hist(
    figsize=(10, 8),
    bins=15
)

plt.suptitle("Distribution of Iris Features")

plt.tight_layout()
plt.savefig("outputs/feature_distribution.png")
plt.show()


# Graph 3: Boxplot for Outlier Analysis

plt.figure(figsize=(10, 6))

sns.boxplot(data=df[numeric_columns])

plt.title("Boxplot of Iris Features")

plt.tight_layout()
plt.savefig("outputs/feature_boxplot.png")
plt.show()


# Graph 4: Correlation Heatmap

plt.figure(figsize=(8, 6))

correlation = df[numeric_columns].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()


# Graph 5: Petal Length vs Petal Width

plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=df,
    x="petal length (cm)",
    y="petal width (cm)",
    hue="species"
)

plt.title("Petal Length vs Petal Width")

plt.tight_layout()
plt.savefig("outputs/petal_relationship.png")
plt.show()


# --------------------------------------------------
# STEP 8: SAVE CLEANED DATASET
# --------------------------------------------------

df.to_csv("outputs/iris_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully.")


# --------------------------------------------------
# STEP 9: GENERATE PROJECT REPORT
# --------------------------------------------------

report = open("outputs/EDA_Report.txt", "w")

report.write("CODEORBIT TECH - MACHINE LEARNING INTERNSHIP\n")
report.write("TASK 1: DATA PREPROCESSING AND EDA\n\n")

report.write("Dataset: Iris Flower Dataset\n")
report.write("Source: Scikit-learn public dataset\n\n")

report.write("Original number of rows: 150\n")
report.write("Original number of columns: 5\n")
report.write("Duplicate records detected: " + str(duplicates) + "\n")
report.write("Rows after duplicate removal: " + str(len(df)) + "\n\n")

report.write("Missing values after cleaning:\n")
report.write(str(df.isnull().sum()) + "\n\n")

report.write("Outlier counts before capping:\n")
report.write(str(outlier_counts) + "\n\n")

report.write("Final summary statistics:\n")
report.write(str(df.describe()) + "\n\n")

report.write("Average measurements by species:\n")
report.write(str(df.groupby("species").mean(numeric_only=True)) + "\n\n")

report.write("EDA Findings:\n")
report.write("1. The dataset contains three Iris flower species.\n")
report.write("2. The dataset has four numerical flower measurements.\n")
report.write("3. Petal measurements are useful for distinguishing species.\n")
report.write("4. Correlation analysis shows relationships between features.\n")
report.write("5. Missing values, duplicate rows, and outliers were checked.\n")
report.write("6. Outliers were handled using IQR capping.\n")

report.close()

print("\nEDA Report generated successfully!")

print("\nPROJECT COMPLETED SUCCESSFULLY!")
print("Check the outputs folder for all results.")
