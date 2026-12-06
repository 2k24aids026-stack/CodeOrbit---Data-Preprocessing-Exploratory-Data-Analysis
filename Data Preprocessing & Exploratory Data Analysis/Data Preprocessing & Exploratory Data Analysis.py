import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.datasets import load_iris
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
os.makedirs("outputs", exist_ok=True)
df.to_csv("outputs/iris_original.csv", index=False)
print("\nSTEP 2: Dataset Information")
print("\nColumn names:")
print(df.columns)
print("\nData types:")
print(df.dtypes)
print("\nSummary Statistics:")
print(df.describe())
print("\nSpecies Count:")
print(df["species"].value_counts())
print("\nSTEP 3: Missing Values")
print(df.isnull().sum())
for column in df.select_dtypes(include=np.number).columns:
    df[column] = df[column].fillna(df[column].median())
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].fillna(df[column].mode()[0])
print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("\nSTEP 4: Duplicate Records")
duplicates = df.duplicated().sum()
print("Duplicate rows found:", duplicates)
df = df.drop_duplicates()
print("Rows after removing duplicates:", len(df))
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
    df[column] = df[column].clip(
        lower=lower_limit,
        upper=upper_limit
    )
print("\nOutlier handling completed.")
print("\nSTEP 6: Exploratory Data Analysis")
print("\nFinal Summary Statistics:")
print(df.describe())
print("\nAverage measurements by species:")
print(df.groupby("species").mean(numeric_only=True))
print("\nSTEP 7: Creating Visualizations")
sns.set_theme(style="whitegrid")
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="species")
plt.title("Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/species_distribution.png")
plt.show()
df[numeric_columns].hist(
    figsize=(10, 8),
    bins=15
)
plt.suptitle("Distribution of Iris Features")
plt.tight_layout()
plt.savefig("outputs/feature_distribution.png")
plt.show()
plt.figure(figsize=(10, 6))
sns.boxplot(data=df[numeric_columns])
plt.title("Boxplot of Iris Features")
plt.tight_layout()
plt.savefig("outputs/feature_boxplot.png")
plt.show()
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
df.to_csv("outputs/iris_cleaned.csv", index=False)
print("\nCleaned dataset saved successfully.")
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