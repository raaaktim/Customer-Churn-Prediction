import streamlit as st
import pandas as pd
import joblib

# 1. Load the "Brains"   (Model and Scaler):
@st.cache_resource
def load_assets():
    model = joblib.load('churn_rf_model.joblib')
    scaler = joblib.load('scaler.joblib')
    return model, scaler

model, scaler = load_assets()

# 2. Helper Function: Transform raw data to match Model format
def transform_data(input_df):
    # This must match exactly what we did in preprocess.py
    df = input_df.copy()
    
    # Encode Gender
    if 'Gender' in df.columns:
        df['Gender_Male'] = df['Gender'].map({'Male': 1, 'Female': 0})
    
    # Encode Contract
    if 'Contract_Type' in df.columns:
        df['Contract_Type_One year'] = (df['Contract_Type'] == 'One year').astype(int)
        df['Contract_Type_Two year'] = (df['Contract_Type'] == 'Two year').astype(int)
    
    # Scale Numerical values
    num_cols = ['Tenure_Months', 'Monthly_Charges']
    df[num_cols] = scaler.transform(df[num_cols])
    
    # Select only the columns the model was trained on (in order!)
    feature_cols = ['Tenure_Months', 'Monthly_Charges', 'Gender_Male', 
                    'Contract_Type_One year', 'Contract_Type_Two year']
    return df[feature_cols]

# --- UI Layout ---
st.title("Dynamic Churn Analysis System")

tab1, tab2 = st.tabs(["Individual Prediction", "Bulk CSV Upload"])

# --- TAB 1: Individual Prediction ---
with tab1:
    st.header("Single Customer Health Check")
    
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    with col2:
        tenure = st.number_input("Tenure (Months)", 1, 72, 12)
        charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 50.0)

    if st.button("Predict Individual"):
        # Create a tiny 1-row dataframe
        raw_data = pd.DataFrame([[gender, contract, tenure, charges]], 
                                columns=['Gender', 'Contract_Type', 'Tenure_Months', 'Monthly_Charges'])
        
        processed = transform_data(raw_data)
        prediction = model.predict(processed)[0]
        prob = model.predict_proba(processed)[0][1]
        
        if prediction == 1:
            st.error(f"Prediction: CHURN (Risk: {prob:.2%})")
        else:
            st.success(f"Prediction: STAY (Confidence: {1-prob:.2%})")

# --- TAB 2: Bulk CSV Upload ---
with tab2:
    st.header("Predict Multiple Customers")
    uploaded_file = st.file_uploader("Upload your customer list (CSV)", type="csv")

    if uploaded_file is not None:
        new_data = pd.read_csv(uploaded_file)
        
        # Display the uploaded data
        st.write("Uploaded Data Preview:", new_data.head())
        
        if st.button("Run Bulk Prediction"):
            try:
                # 1. Preprocess the whole file
                processed_bulk = transform_data(new_data)
                
                # 2. Predict
                predictions = model.predict(processed_bulk)
                probabilities = model.predict_proba(processed_bulk)[:, 1]
                
                # 3. Add results back to the dataframe
                new_data['Prediction'] = ["CHURN" if p == 1 else "STAY" for p in predictions]
                new_data['Churn_Probability'] = probabilities
                
                # 4. Display Results
                st.subheader("Results")
                st.dataframe(new_data)
                
                # 5. Allow user to download the results
                csv_result = new_data.to_csv(index=False).encode('utf-8')
                st.download_button("Download Predictions", data=csv_result, file_name="churn_predictions.csv")
                
            except Exception as e:
                st.error(f"Error: Make sure your CSV has the columns: Gender, Tenure_Months, Monthly_Charges, Contract_Type")