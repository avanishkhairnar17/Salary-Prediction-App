import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Salary Prediction", layout="centered")
model = joblib.load("salary_training_model.pkl")
st.title("Salary Prediction App")
st.write("This app predicts the salary based on the years of experience.")
st.sidebar.header("Employee Information")
exp=st.sidebar.number_input("Years of Experience", min_value=0, max_value=60, step=1)
if st.button("Predict Salary"):
    input=np.array([[exp]])
    prediction=model.predict(input)
    # to display result
    st.success(f"The predicted salary for {prediction}")
    