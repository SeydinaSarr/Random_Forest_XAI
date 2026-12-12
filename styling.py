# everything here is completely aesthetic
import streamlit as st

# default margin-bottom: 2em
def divider(x=2):
    st.html(f"<div style='margin-bottom: {x}em; border-style: solid; border-width: 0px 0px 1px 0px; opacity: 0.4'></div>")

# default margin-bottom: 1em
def spacing(x=1):
    st.html(f"<div style='margin-bottom: {x}em'></div>")