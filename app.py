import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load('models/house_price_model.pkl')

# Page settings
st.set_page_config(page_title='Bangalore House Price Predictor', page_icon='🏠', layout='centered')

st.title('🏠 Bangalore House Price Predictor')
st.write('Enter property details to estimate the house price.')

# Load data to get location list
df = pd.read_csv('data/raw_bangalore_housing.csv')
locations = sorted(df['location'].unique())

# Input fields
location = st.selectbox('Location', locations)
bhk = st.number_input('BHK', min_value=1, max_value=10, value=2)
total_sqft = st.number_input('Total Sqft', min_value=300, max_value=10000, value=1200)
bath = st.number_input('Bathrooms', min_value=1, max_value=10, value=2)
balcony = st.number_input('Balcony', min_value=0, max_value=5, value=1)
age_years = st.number_input('Property Age (Years)', min_value=0, max_value=100, value=5)
near_metro = st.selectbox('Near Metro?', ['No', 'Yes'])

near_metro = 1 if near_metro == 'Yes' else 0

# Prediction
if st.button('Predict Price'):
    input_df = pd.DataFrame([{
        'bhk': bhk,
        'total_sqft': total_sqft,
        'bath': bath,
        'balcony': balcony,
        'age_years': age_years,
        'near_metro': near_metro,
        'location': location
    }])

    prediction = model.predict(input_df)[0]

    st.success(f'💰 Estimated Price: ₹ {prediction:.2f} Lakhs')
    st.info(f'Approximate price: ₹ {prediction/100:.2f} Crores')