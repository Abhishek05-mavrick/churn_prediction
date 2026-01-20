import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from tensorflow.keras.models import load_model
# Load the trained model and preprocessing objects
model = load_model('churn_model.h5')
with open('standardscaler.model', 'rb') as f:
    sc = pickle.load(f)

with open('OHE.pkl', 'rb') as f:
    OHE = pickle.load(f)

with open('labelencoder.pkl', 'rb') as f:
    LE = pickle.load(f)
#streamlit app
st.title("Customer Churn Prediction")
credit=st.number_input("Enter Credit Score", min_value=300, max_value=850)
geography = st.selectbox("Select Geography", ["France", "Spain", "Germany"])
gender= st.selectbox("Select Gender", ["Male", "Female"])
age = st.number_input("Enter Age", min_value=18, max_value=100, value=30)
tenure = st.number_input("Enter Tenure (in years)", min_value=0, max_value=10, value=3)
balance = st.number_input("Enter Balance", min_value=0.0, value=1000.0)
num_of_products = st.number_input("Enter Number of Products", min_value=1, max_value=4, value=1)
has_cr_card = st.selectbox("Has Credit Card?", [0, 1])
is_active_member = st.selectbox("Is Active Member?", [0, 1])
estimated_salary = st.number_input("Enter Estimated Salary", min_value=0.0, value=50000.0)
if st.button("Predict Churn"):
    data = {
        'CreditScore': 600,  # Placeholder value
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_of_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active_member,
        'EstimatedSalary': estimated_salary
    }
    da_df = pd.DataFrame([data])
    # Preprocess the input data
    geoencoded=OHE.transform([[data['Geography']]]).toarray()
    geoencoded=pd.DataFrame(geoencoded,columns=OHE.get_feature_names_out(['Geography']))
    da_df=pd.concat([da_df.reset_index(drop=True),geoencoded.reset_index(drop=True)],axis=1)
    da_df=da_df.drop(columns=['Geography'])
    da_df['Gender']=LabelEncoder().fit_transform(da_df['Gender'])
    in_df=sc.transform(da_df)
    in_df=pd.DataFrame(in_df,columns=da_df.columns)
    # Make prediction
    op=model.predict(in_df)
    predicted_class = (op > 0.5).astype("int32")
    if predicted_class[0][0]==1:
        st.error("The customer is likely to churn.")
    else:
        st.success("The customer is unlikely to churn.")