import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

def generate_telecom_data(n_rows=3000):
    # 1. Generate Basic Categorical/ID Data
    customer_ids = [f'{i:04d}-SKU' for i in range(1, n_rows + 1)]
    genders = np.random.choice(['Male', 'Female'], n_rows)
    
    # Contract distribution: 55% Month-to-month, 20% One year, 25% Two year
    contract_options = ['Month-to-month', 'One year', 'Two year']
    contracts = np.random.choice(contract_options, n_rows, p=[0.55, 0.20, 0.25])

    # 2. Generate Numerical Data
    # Tenure: 1 to 72 months (skewed toward new and very loyal customers)
    tenure = np.random.randint(1, 73, n_rows)
    
    # Monthly Charges: $20 to $120
    monthly_charges = np.random.uniform(18.0, 118.0, n_rows)

    # 3. Logic-Driven Churn Generation
    # We create a 'churn_score' based on the rules of the business
    # Higher score = Higher probability of leaving
    
    # Start with a base logit (log-odds)
    logit = -1.5  
    
    # Add weights for trends:
    # Rule A: High charges increase churn risk
    logit += (monthly_charges - 60) / 30 
    
    # Rule B: Short tenure increases churn risk
    logit -= (tenure - 36) / 12  
    
    # Rule C: Contract friction
    # Month-to-month has no "exit barrier", so it increases churn significantly
    contract_weights = {'Month-to-month': 1.5, 'One year': -0.5, 'Two year': -2.0}
    logit += np.array([contract_weights[c] for c in contracts])

    # Convert log-odds to probability using the Sigmoid function: P = 1 / (1 + exp(-logit))
    prob_churn = 1 / (1 + np.exp(-logit))
    
    # Final Churn label (1 or 0) based on the calculated probability
    churn = np.random.binomial(1, prob_churn)

    # 4. Create DataFrame
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'Gender': genders,
        'Tenure_Months': tenure,
        'Monthly_Charges': np.round(monthly_charges, 2),
        'Contract_Type': contracts,
        'Churn': churn
    })

    return df

# Generate and Save
df_churn = generate_telecom_data(3000)
df_churn.to_csv('telecom_churn.csv', index=False)

# Senior DS Quick Check: Validate the trends
print("--- Dataset Snapshot ---")
print(df_churn.head())
print("\n--- Churn Rate by Contract Type (Validation) ---")
print(df_churn.groupby('Contract_Type')['Churn'].mean())
print("\n--- Average Monthly Charges (Churned vs Stayed) ---")
print(df_churn.groupby('Churn')['Monthly_Charges'].mean())