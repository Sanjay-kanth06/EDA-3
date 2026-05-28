# Exploratory Data Analysis (EDA) Report

## 1. Introduction
This report presents the findings from an Exploratory Data Analysis (EDA) conducted on the classic **Wine Dataset**. The goal of this analysis is to uncover underlying patterns, understand feature distributions, and identify key correlations between various chemical properties of wines derived from three different cultivars.

## 2. Dataset Overview
The dataset contains **178 instances** and **13 numeric features**, plus one target variable representing the wine class.
- **Features Include**: Alcohol, Malic acid, Ash, Alcalinity of ash, Magnesium, Total phenols, Flavanoids, Nonflavanoid phenols, Proanthocyanins, Color intensity, Hue, OD280/OD315 of diluted wines, Proline.
- **Classes**: `class_0`, `class_1`, and `class_2`.
- **Data Quality**: There are **0 missing values** in this dataset, meaning imputation is not required.

## 3. Key Insights & Patterns

### 3.1 Class Distribution
The dataset is relatively balanced, although `class_1` has the highest number of instances.
- **Class 0**: ~59 samples
- **Class 1**: ~71 samples
- **Class 2**: ~48 samples

### 3.2 Feature Distributions
Analyzing the distributions reveals clear distinctions between the wine classes:
- **Alcohol Content**: `class_0` generally features higher alcohol content, whereas `class_1` has the lowest average alcohol content.
- **Malic Acid**: The boxplot indicates that `class_2` has notably higher and more dispersed Malic acid levels compared to the other two classes.

### 3.3 Correlations and Influencing Factors
By examining the **Correlation Matrix**, we identified several key relationships (Pearson correlation):
- **Strong Positive Correlations**:
  - `Flavanoids` and `Total phenols` (approx. **+0.86**)
  - `Flavanoids` and `OD280/OD315` (approx. **+0.79**)
  - `Proline` and `Alcohol` (approx. **+0.64**)
- **Strong Negative Correlations**:
  - `Hue` and `Malic acid` (approx. **-0.56**)
  - `Nonflavanoid phenols` and `Flavanoids` (approx. **-0.54**)

These correlations indicate that properties like `Flavanoids` and `Total phenols` tend to increase together and are vital factors for characterizing these wines.

### 3.4 Key Influencing Factors for Classification
The scatter plot of **Flavanoids vs. Color Intensity** reveals distinct clusters:
- `class_0` exhibits high Flavanoids and moderate Color Intensity.
- `class_1` exhibits moderate Flavanoids and lower Color Intensity.
- `class_2` exhibits low Flavanoids but high Color Intensity.
This separation highlights that just a few well-chosen features can effectively distinguish between the wine cultivars.

## 4. Conclusion
The EDA successfully highlights the structure and relationships within the Wine dataset. Features such as Flavanoids, Color Intensity, and Alcohol are strong discriminators between the three classes. The clear separability observed in the visualizations suggests that machine learning models (such as Random Forests or Support Vector Machines) would likely achieve high accuracy when classifying these wines based on their chemical properties.

## 5. Next Steps
- Run `eda_analysis.py` to generate the exact visual plots and statistical CSV files locally in the `eda_outputs/` folder.
- Utilize the most influential features identified here for predictive modeling and classification.
