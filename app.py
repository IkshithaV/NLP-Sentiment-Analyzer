# app.py

import streamlit as st
import joblib

model = joblib.load("models/sentiment_model.pkl")

st.title("Sentiment Analysis App")

review = st.text_area("Enter a review")

if st.button("Analyze"):
    
    prediction = model.predict([review])[0]

    if prediction == "positive":
        st.success("😊 Positive Review")

    else:
        st.error("😞 Negative Review")