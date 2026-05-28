import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
import os

def main():
    print("Starting Exploratory Data Analysis (EDA) Project...")
    
    # Create a directory for outputs
    output_dir = 'eda_outputs'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Dataset
    print("\n[1/4] Loading Wine dataset from scikit-learn...")
    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df['target_class'] = wine.target

    # Add target names for better readability
    target_names = dict(zip(range(len(wine.target_names)), wine.target_names))
    df['class_name'] = df['target_class'].map(target_names)

    # 2. Statistical Summaries
    print("\n[2/4] Generating Statistical Summaries...")
    print("\n--- Dataset Info ---")
    df.info()

    print("\n--- Basic Statistics ---")
    summary = df.describe()
    print(summary.head()) # print just the head to console
    summary.to_csv(f'{output_dir}/statistical_summary.csv')
    print(f" -> Saved full summary to {output_dir}/statistical_summary.csv")

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print("Total missing values across all columns:", missing.sum())

    # 3. Visualizations
    print("\n[3/4] Generating Visualizations...")
    # Set aesthetic style
    sns.set_theme(style="whitegrid")

    # A. Class Distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x='class_name', hue='class_name', palette='Set2', legend=False)
    plt.title('Distribution of Wine Classes', fontsize=14)
    plt.xlabel('Wine Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/class_distribution.png')
    plt.close()

    # B. Distribution of Alcohol Content
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='alcohol', hue='class_name', kde=True, palette='Set2', bins=30)
    plt.title('Distribution of Alcohol Content by Class', fontsize=14)
    plt.xlabel('Alcohol Content', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/alcohol_distribution.png')
    plt.close()

    # C. Correlation Matrix
    plt.figure(figsize=(12, 10))
    # Drop the non-numeric 'class_name' for correlation matrix
    numeric_cols = df.drop(columns=['class_name'])
    corr_matrix = numeric_cols.corr()
    
    # Create a mask for the upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Correlation Matrix of Wine Features', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/correlation_matrix.png')
    plt.close()

    # D. Scatter Plot (Flavanoids vs Color Intensity)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='flavanoids', y='color_intensity', hue='class_name', palette='Set2', s=100, alpha=0.8)
    plt.title('Flavanoids vs Color Intensity', fontsize=14)
    plt.xlabel('Flavanoids', fontsize=12)
    plt.ylabel('Color Intensity', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/flavanoids_vs_color_intensity.png')
    plt.close()

    # E. Boxplot for Malic Acid by Class
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x='class_name', y='malic_acid', hue='class_name', palette='Set2', legend=False)
    plt.title('Malic Acid Distribution by Wine Class', fontsize=14)
    plt.xlabel('Wine Class', fontsize=12)
    plt.ylabel('Malic Acid', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/malic_acid_boxplot.png')
    plt.close()
    
    print(f" -> Saved 5 plots to {output_dir}/")

    print("\n[4/4] EDA completed successfully!")
    print(f"Please check the '{output_dir}' folder for the generated plots and statistical CSV files.")

if __name__ == "__main__":
    main()
