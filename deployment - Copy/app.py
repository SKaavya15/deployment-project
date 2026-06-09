import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("fraud_model.pkl", "rb") as file:
    model = pickle.load(file)

# App Title
st.title("Credit Card Fraud Detection System")

st.write("Upload a credit card transaction dataset to detect fraudulent transactions.")

# Upload CSV
uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    # Read CSV
    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")
    st.write(data.head())

    # Copy data for prediction
    prediction_data = data.copy()

    # Remove target column if present
    if "Class" in prediction_data.columns:
        prediction_data = prediction_data.drop("Class", axis=1)

    # Predict button
    if st.button("Predict Fraud"):

        try:
            predictions = model.predict(prediction_data)

            # Add prediction column
            data["Prediction"] = predictions

            # Convert numeric labels to text
            data["Prediction"] = data["Prediction"].map({
                0: "Legitimate",
                1: "Fraud"
            })

            st.success("Prediction Completed Successfully")

            st.subheader("Prediction Results")
            st.write(data.head(20))

            # Summary
            fraud_count = (data["Prediction"] == "Fraud").sum()
            legit_count = (data["Prediction"] == "Legitimate").sum()

            st.subheader("Summary")
            st.write(f"Fraudulent Transactions: {fraud_count}")
            st.write(f"Legitimate Transactions: {legit_count}")

            # Download Results
            csv = data.to_csv(index=False)

            st.download_button(
                label="Download Prediction Results",
                data=csv,
                file_name="fraud_predictions.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Error: {e}")