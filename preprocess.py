import pandas as pd
import joblib  # For saving the scaler and data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_telecom_data(file_path):
    # 1. Load the data
    df = pd.read_csv(file_path)
    print(f"Successfully loaded {file_path}")

    # 2. Drop useless columns
    # CustomerID is a unique identifier; it contains no predictive patterns.
    df = df.drop(columns=['CustomerID'])

    # 3. One-Hot Encoding
    # Converts 'Gender' and 'Contract_Type' into multiple 0/1 columns.
    # drop_first=True prevents the "Dummy Variable Trap" (multicollinearity)
    df = pd.get_dummies(df, columns=['Gender', 'Contract_Type'], drop_first=True)
    
    # 4. Split into Features (X) and Target (y)
    X = df.drop(columns=['Churn'])
    y = df['Churn']

    # 5. Train-Test Split (80% Train, 20% Test)
    # random_state ensures the split is the same every time you run the code
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Data split: Train={len(X_train)}, Test={len(X_test)}")

    # 6. Feature Scaling
    # We scale 'Tenure_Months' and 'Monthly_Charges' so they have a mean of 0 and variance of 1.
    scaler = StandardScaler()
    
    # Identify numerical columns to scale (ignoring the 0/1 encoded columns)
    num_cols = ['Tenure_Months', 'Monthly_Charges']
    
    # IMPORTANT: Fit only on training data, transform both
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # 7. Save the processed data and the scaler
    # We save the scaler because we'll need it to process real user data later!
    joblib.dump(scaler, 'scaler.joblib')
    X_train.to_csv('X_train.csv', index=False)
    X_test.to_csv('X_test.csv', index=False)
    y_train.to_csv('y_train.csv', index=False)
    y_test.to_csv('y_test.csv', index=False)
    
    print("Preprocessing complete. Files saved: X_train.csv, X_test.csv, y_train.csv, y_test.csv, scaler.joblib")

if __name__ == "__main__":
    preprocess_telecom_data('telecom_churn.csv')