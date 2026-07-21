import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load the dataset
df = pd.read_csv('telecom_churn.csv')

# 2. Print the first 5 rows
print("--- First 5 Rows of Data ---")
print(df.head())

# 3. Print the distribution of 'Churn'
print("\n--- Churn Count (0 = Stayed, 1 = Left) ---")
churn_counts = df['Churn'].value_counts()
print(churn_counts)

# Calculate percentage (always helpful for a Senior DS to know)
print("\n--- Churn Percentage ---")
print(df['Churn'].value_counts(normalize=True) * 100)

# 4. Generate a Correlation Heatmap
# We select only numerical columns because correlation doesn't work on text
numerical_df = df.select_dtypes(include=['float64', 'int64'])
correlation_matrix = numerical_df.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap of Numerical Features')
plt.show()