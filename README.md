# CodeOrbit Internship - Task 1
## Data Preprocessing and Exploratory Data Analysis (EDA)

### Project Overview
This project performs data preprocessing and Exploratory Data Analysis (EDA) on the Iris dataset using Python. The objective is to understand the dataset, handle data quality issues, and visualize patterns and relationships between different features.

### Objectives
- Load and explore the Iris dataset.
- Identify missing values and duplicate records.
- Detect and handle outliers.
- Generate descriptive statistics.
- Visualize data distributions and feature relationships.
- Prepare a cleaned dataset for further analysis.

### Dataset
**Dataset Name:** Iris Dataset

The Iris dataset contains flower measurements for three species:
- Iris Setosa
- Iris Versicolor
- Iris Virginica

Features include:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width
- Species

The dataset is obtained using the Scikit-learn library.

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

### Project Structure
```text
Task 1 - EDA/
│
├── iris_eda.py
├── README.md
│
└── outputs/
    ├── iris_original.csv
    ├── iris_cleaned.csv
    ├── EDA_Report.txt
    ├── species_count.png
    ├── histograms.png
    ├── boxplot.png
    └── correlation_heatmap.png
```

### Data Preprocessing
The following preprocessing steps are performed:
1. Check for missing values.
2. Identify duplicate records.
3. Detect outliers using the Interquartile Range (IQR) method.
4. Handle outliers through capping.
5. Prepare the cleaned dataset for analysis.

### Exploratory Data Analysis
The project includes:
- Descriptive statistical analysis
- Species distribution visualization
- Feature distribution histograms
- Boxplots for outlier analysis
- Correlation heatmap
- Scatter plot to examine relationships between features

### How to Run the Project

1. Install Python on your system.
2. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Run the Python file:

```bash
python iris_eda.py
```

4. The generated graphs, cleaned dataset, and analysis report will be available in the `outputs` folder.

### Results
The project explores the Iris dataset, identifies data quality issues, performs preprocessing, and generates visualizations to understand feature distributions and relationships.

### Conclusion
This project demonstrates the basic workflow of data preprocessing and Exploratory Data Analysis using Python. The cleaned dataset and visualizations provide a foundation for further machine learning tasks.

### Internship
**Organization:** CodeOrbit Tech  
**Internship Domain:** Machine Learning  
**Task:** Data Preprocessing and Exploratory Data Analysis
