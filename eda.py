import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load your data
df = pd.read_csv('crop_yield_dataset.csv', parse_dates=['Date'])

# General info and missing values
print("Info:")
print(df.info())
print("\nMissing Values:\n", df.isnull().sum())

# Summary statistics for numerical columns
print("\nDescriptive Statistics:")
print(df.describe())

# Value counts for categorical variables
print("\nCrop Types:\n", df['Crop_Type'].value_counts())
print("\nSoil Types:\n", df['Soil_Type'].value_counts())

# Plotting distributions of numerical features
num_cols = ['Soil_pH', 'Temperature', 'Humidity', 'Wind_Speed', 'N', 'P', 'K', 'Crop_Yield']
for col in num_cols:
    plt.figure(figsize=(6, 3))
    sns.histplot(df[col], kde=True)
    plt.title(f'Distribution of {col}')
    plt.show()

# Boxplot by Crop Type for yield
plt.figure(figsize=(10, 4))
sns.boxplot(data=df, x='Crop_Type', y='Crop_Yield')
plt.title('Crop Yield by Crop Type')
plt.xticks(rotation=45)
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# Categorical variable vs. target
plt.figure(figsize=(10, 4))
sns.boxplot(data=df, x='Soil_Type', y='Crop_Yield')
plt.title('Crop Yield by Soil Type')
plt.xticks(rotation=45)
plt.show()

# Time series line plot for Crop Yield
plt.figure(figsize=(10, 4))
df_sorted = df.sort_values('Date')
plt.plot(df_sorted['Date'], df_sorted['Crop_Yield'])
plt.xlabel('Date')
plt.ylabel('Crop Yield')
plt.title('Crop Yield Over Time')
plt.show()
