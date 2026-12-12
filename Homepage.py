import streamlit as st

st.title("Welcome to the random forest explainability prototype")

st.write("Click the buttons below to get started, we recommend to first look at how it works!")


left, right = st.columns(2)
with left:
    with st.container():
        if st.button("How a random forest works"):
            st.switch_page("How_it_works.py")

        st.caption("Walkthrough and experiment on an existing model. Interpret the data as the model does to understand how it thinks.")

with right:
    with st.container():
        if st.button("Create your own random forest"):
            st.switch_page("Data_Loading.py")

        st.caption("Upload your own data or chose from a selection then create, train and evaluate your own model.")