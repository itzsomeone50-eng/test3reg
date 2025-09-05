import streamlit as st
import pickle
import numpy as np

# ---------------------------
# Load trained model + encoders
# ---------------------------
with open("sales_model.pkl", "rb") as f:
    model, label_encoders, target = pickle.load(f)

st.title("🛒 Sales & Return Prediction Agent")

st.write(f"Model is predicting: **{target}**")

# ---------------------------
# User inputs
# ---------------------------
product_id = st.selectbox("Product ID", label_encoders["Product_ID"].classes_)
product_name = st.selectbox("Product Name", label_encoders["Product_Name"].classes_)
category = st.selectbox("Category", label_encoders["Category"].classes_)
seller_name = st.selectbox("Seller Name", label_encoders["Seller_Name"].classes_)

price = st.number_input("Price ($)", min_value=1.0, value=100.0)
discount = st.number_input("Discount (%)", min_value=0.0, max_value=100.0, value=10.0)
stock = st.number_input("Stock Available", min_value=0, value=50)
stock1 = st.number_input("Return Rate", min_value=0.1, value=0.2)

# ---------------------------
# Prediction
# ---------------------------
if st.button("🔮 Predict"):
    # Encode categorical inputs using saved encoders
    encoded_inputs = [
        label_encoders["Product_ID"].transform([product_id])[0],
        label_encoders["Product_Name"].transform([product_name])[0],
        label_encoders["Category"].transform([category])[0],
        label_encoders["Seller_Name"].transform([seller_name])[0],
        price,
        discount,
        stock,
        stock1
    ]

    # Convert to numpy 2D array
    input_array = np.array(encoded_inputs).reshape(1, -1)

    # Predict
    prediction = model.predict(input_array)[0]

    st.success(f"✅ Predicted {target}: {round(prediction, 2)}")
