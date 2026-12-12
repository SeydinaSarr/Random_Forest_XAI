# https://docs.streamlit.io/
# https://shap.readthedocs.io/en/latest/
# https://pandas.pydata.org/
# https://matplotlib.org/
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html#sklearn.ensemble.RandomForestClassifier
import sklearn
import streamlit as st

if "initialised" not in st.session_state:
    st.session_state.model_trained = False
    st.session_state.tree_visualisation = False
    st.session_state.initialised = True
    st.session_state.uploaded_csv = None
    st.session_state.data_split = False
    st.session_state.data_split_valid = False
    st.session_state.model_evaluations = None
    st.session_state.traversal_node = 0
    st.session_state.shap_values = None
    st.session_state.preprocessing_intermediate = None
    st.session_state.thought_process = None
    st.session_state.features_in = None

    # put help button toggles here
    st.session_state.help_toggle_estimators = False
    st.session_state.help_toggle_max_depth = False
    st.session_state.help_toggle_max_features = False
    st.session_state.help_toggle_max_leaf_nodes = False
    st.session_state.help_toggle_training_percentage = False
    st.session_state.help_toggle_eval_threshold = False
    st.session_state.help_toggle_normalise = False
    st.session_state.help_toggle_zarp_eval = False
    st.session_state.split_percent = 80
    st.session_state.split_seed = 0

pg = st.navigation(
    [
        st.Page("Homepage.py"), 
        st.Page("Data_Loading.py"), 
        st.Page("Training.py"),
        st.Page("Testing.py"), 
        st.Page("Prediction.py"), 
        st.Page("How_it_works.py")
    ],
    position="top"
    )

pg.run()