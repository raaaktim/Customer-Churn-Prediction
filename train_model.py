import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_churn_model():
    # 1. Load the preprocessed datasets
    X_train = pd.read_csv('X_train.csv')
    X_test = pd.read_csv('X_test.csv')
    
    # Use .values.ravel() to convert the y dataframes into 1D arrays 
    # (Scikit-learn expects 1D arrays for the target variable)
    y_train = pd.read_csv('y_train.csv').values.ravel()
    y_test = pd.read_csv('y_test.csv').values.ravel()

    print("Data loaded successfully. Starting training...")

    # 2. Initialize the Random Forest Classifier
    # n_estimators=100: We are building 100 different decision trees.
    # random_state=42: Ensures we get the same results every time.
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)

    # 3. Train the model (Fitting)
    rf_model.fit(X_train, y_train)
    print("Model training complete.")

    # 4. Make Predictions on the Test Data
    y_pred = rf_model.predict(X_test)

    # 5. Evaluate the Model
    print("\n--- Model Evaluation ---")
    print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.2f}")
    print("\n--- Classification Report ---")
    # This shows Precision, Recall, and F1-Score (very important in Churn!)
    print(classification_report(y_test, y_pred))

    # 6. Save the trained model
    # We use joblib (often preferred over pickle for sklearn) to save the model file.
    model_filename = 'churn_rf_model.joblib'
    joblib.dump(rf_model, model_filename)
    print(f"\nModel saved as {model_filename}")

if __name__ == "__main__":
    train_churn_model()