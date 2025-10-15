import streamlit as st
from predict import predict_news

st.title("Fake News Detection Tool")

st.write("Enter a news article text below to check if it's real or fake.")

# Text input
user_input = st.text_area("News Article Text", height=200)

if st.button("Predict"):
    if user_input.strip():
        label, prob = predict_news(user_input)
        st.write(f"**Prediction:** {label}")
        st.write(f"**Confidence:** {prob:.4f}")
    else:
        st.warning("Please enter some text to predict.")

st.write("---")
st.write("This tool uses a machine learning model trained on fake news datasets.")
