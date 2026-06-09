import streamlit as st
import pandas as pd
import pickle
import os

# Page Configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load Model
try:
    model_path = os.path.join(
        os.path.dirname(__file__),
        "fraud_model.pkl"
    )

    with open(model_path, "rb") as file:
        model = pickle.load(file)

except FileNotFoundError:
    st.error(
        "fraud_model.pkl not found. Please upload the model file to your repository."
    )
    st.stop()

# Title
st.title("Credit Card Fraud Detection System")

st.write(
    "Upload a credit card transaction dataset and detect fraudulent transactions."
)

# Upload File
uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")

        st.dataframe(data.head())

        # Create copy for prediction
        prediction_data = data.copy()

        # Remove target column if present
        if "Class" in prediction_data.columns:
            prediction_data.drop(
                "Class",
                axis=1,
                inplace=True
            )

        if st.button("Predict Fraud"):

            predictions = model.predict(
                prediction_data
            )

            # Add prediction column
            data["Prediction"] = predictions

            # Convert labels
            data["Prediction"] = data[
                "Prediction"
            ].map(
                {
                    0: "Legitimate",
                    1: "Fraud"
                }
            )

            st.success(
                "Prediction completed successfully."
            )

            st.subheader(
                "Prediction Results"
            )

            st.dataframe(
                data.head(20)
            )

            # Summary
            fraud_count = (
                data["Prediction"] == "Fraud"
            ).sum()

            legit_count = (
                data["Prediction"] == "Legitimate"
            ).sum()

            st.subheader(
                "Prediction Summary"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Fraudulent Transactions",
                    fraud_count
                )

            with col2:
                st.metric(
                    "Legitimate Transactions",
                    legit_count
                )

            # Download Results
            csv = data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Results",
                data=csv,
                file_name="fraud_predictions.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(
            f"Error while processing file: {e}"
        )