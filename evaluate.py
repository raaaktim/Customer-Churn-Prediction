import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, 
    confusion_matrix, 
    classification_report, 
    ConfusionMatrixDisplay
)

def evaluate_model():
    # 1. Load the model and the test data
    model = joblib.load('churn_rf_model.joblib')
    X_test = pd.read_csv('X_test.csv')
    y_test = pd.read_csv('y_test.csv').values.ravel()

    # 2. Generate predictions
    y_pred = model.predict(X_test)

    # 3. Calculate Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    # 4. Generate Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # 5. Print the results
    print("========================================")
    print(f"OVERALL ACCURACY: {accuracy:.2%}")
    print("========================================")
    
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred))

    print("\n--- SENIOR DS EXPLAINER ---")
    print("1. PRECISION (The 'Efficiency' Metric):")
    print("   If the model flags 100 people as 'About to Leave', and 80 actually do,")
    print("   Precision is 80%. High precision means we don't waste discount")
    print("   coupons on customers who were going to stay anyway.")
    
    print("\n2. RECALL (The 'Safety' Metric):")
    print("   If 100 people actually leave, and our model only caught 70 of them,")
    print("   Recall is 70%. High recall means we are successfully catching")
    print("   most of the 'at-risk' customers before they disappear.")

    print("\n3. F1-SCORE:")
    print("   The harmonic mean of Precision and Recall. It's the best 'all-around'")
    print("   score to look at if you want a balance of both.")

    # 6. Visualizing the Confusion Matrix
    print("\nDisplaying Confusion Matrix Plot...")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Stayed', 'Churned'])
    disp.plot(cmap='Blues')
    plt.title('Confusion Matrix: Predicted vs Actual')
    plt.show()

if __name__ == "__main__":
    evaluate_model()