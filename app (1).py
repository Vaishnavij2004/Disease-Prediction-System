import streamlit as st
import pandas as pd
import pickle

# Load the trained model
model = pickle.load(open('model.pkl', 'rb'))

# Streamlit app
st.title("🧠 Disease Prediction App")

st.write("Please enter the following symptoms:")

# Input fields
fever = st.number_input("Fever (1 for Yes, 0 for No)", min_value=0, max_value=1, step=1)
age = st.number_input("Age", min_value=0)
cough = st.number_input("Cough (1 for Yes, 0 for No)", min_value=0, max_value=1, step=1)
fatigue = st.number_input("Fatigue (1 for Yes, 0 for No)", min_value=0, max_value=1, step=1)

# Predict button
if st.button("Predict"):
    # Prepare the input DataFrame
    input_data = pd.DataFrame([[fever, age, cough, fatigue]],
                              columns=['fever', 'age', 'cough', 'fatigue'])

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Show the result
    st.success(f"✅ Predicted Disease: **{prediction}**")
