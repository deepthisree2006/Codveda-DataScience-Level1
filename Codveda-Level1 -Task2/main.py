import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Data/iris.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())
# Histogram
df.hist(figsize=(10, 8))
plt.tight_layout()
plt.savefig("images/histogram.png")
plt.show()

# Box Plot
plt.figure(figsize=(8, 6))
sns.boxplot(data=df.select_dtypes(include='number'))
plt.title("Box Plot")
plt.savefig("images/boxplot.png")
plt.show()

# Scatter Plot
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="sepal_length", y="petal_length", hue="species")
plt.title("Scatter Plot")
plt.savefig("images/scatterplot.png")
plt.show()

# Correlation Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.savefig("images/correlation_matrix.png")
plt.show()