import streamlit as st
from styling import tr

st.title(tr("welcome"))

st.write(tr("get_started"))


left, right = st.columns(2)
with left:
    with st.container():
        if st.button(tr("how_works")):
            st.switch_page("How_it_works.py")

        st.caption(tr("walkthrough"))

with right:
    with st.container():
        if st.button(tr("create_model")):
            st.switch_page("Data_Loading.py")

        st.caption(tr("create_model_caption"))