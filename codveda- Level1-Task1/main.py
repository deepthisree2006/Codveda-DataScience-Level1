import pandas as pd

# Load Dataset
df = pd.read_csv("Data/house.csv", sep=r"\s+", header=None)

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Check Duplicate Rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Remove Duplicate Rows
df = df.drop_duplicates()

# Fill Missing Values
# Numeric columns -> Mean
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Categorical columns -> Mode
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Verify Missing Values
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Save Cleaned Dataset
df.to_csv("cleaned_dataset.csv", index=False)

print("\nData Cleaning Completed Successfully!")