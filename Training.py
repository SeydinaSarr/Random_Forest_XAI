import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch

from sklearn.ensemble import RandomForestClassifier
from sklearn import tree

from styling import divider, spacing

# tree visualisation
class tree_visualisation:
    """Class of related functions for tree visualisation"""
    def view():
        """Creates plot of the loaded cls in state.
        Conditional on model trained and visualisation enabled"""
        # st.button("Toggle Tree Visualisation", on_click=toggle_tree)
        
        if st.session_state.model_trained and not st.session_state.tree_visualisation:
            st.header("Model estimator view")
            st.caption("This shows each decision tree inside of the forest. Each square contains either a question or the prediction. The data is passed through the tree, left for a true condition and right for a false; the prediction square that the data reaches is given to the forest towards the final prediction.")
            for dt in st.session_state.clf.estimators_:
                tree.plot_tree(dt)

                # Create a matplotlib figure
                fig, ax = plt.subplots(figsize=(12, 8))
                ax.set_facecolor('#0E1117')         # dark background for axes
                tree.plot_tree(dt, feature_names=st.session_state.dataframe.columns,
                               class_names=[str(x) for x in st.session_state.model_class_dict.keys()],  # comprehension here is to ensure classes are strings when they're passed through
                               filled=True, ax=ax)

                # Display the figure in Streamlit
                st.pyplot(fig)


    def toggle_button():
        """The streamlit button to toggle visualisation"""
        if st.button("Toggle Estimator View"):
            st.session_state.tree_visualisation = not st.session_state.tree_visualisation

# class to hold parameter controls + help buttons
class clf_parameters:
    def n_estimators():
        st.session_state.n_estimators = st.slider("Number of trees", min_value=1, max_value=100, value=1)

    def max_depth():
        st.session_state.max_depth = st.slider("Max branches", min_value=1, max_value= 5, value=1)

    def max_features():
        st.session_state.max_features = st.slider("Max features in split", min_value = 1, max_value = len(st.session_state.dataframe.columns) - 1, value=1)

    def max_leaf_nodes():
        cap_leaf_nodes = st.toggle("Cap leaf nodes")

        if cap_leaf_nodes:
            st.session_state.max_leaf_nodes = st.slider("Max leaf nodes", min_value=2, max_value=10, value=10)
        else:
            st.session_state.max_leaf_nodes = None

    # parameter help toggles (shows literal explanations of things)
    def n_estimators_help():
        if st.button("What is this?", type="tertiary", icon=":material/help:", key="estimator_help"):
            st.session_state.help_toggle_estimators = not st.session_state.help_toggle_estimators

        if st.session_state.help_toggle_estimators:
            st.html("<p style='font-size: 0.9em'>" +
                "This controls how many decision trees will be generated in the model. " +
                "When the model is run, each tree will \"vote\" on the class it predicts. " +
                "This is done to help reduce bias towards any one class. More trees means more votes will be cast." +
                "</p>")
        divider()

    def max_depth_help():
        if st.button("What is this?", type="tertiary", icon=":material/help:", key="max_depth_help"):
            st.session_state.help_toggle_max_depth = not st.session_state.help_toggle_max_depth

        if st.session_state.help_toggle_max_depth:
            st.html("<p style='font-size: 0.9em'>" +
                "This controls how many branches a tree can have. " +
                "This affects the amount of questions it asks about the feature values before giving its prediction." +
                "</p>")
        divider()

    def max_features_help():
        if st.button("What is this?", type="tertiary", icon=":material/help:", key="max_features_help"):
            st.session_state.help_toggle_max_features = not st.session_state.help_toggle_max_features

        if st.session_state.help_toggle_max_features:
            st.html("<p style='font-size: 0.9em'>" +
                "This controls how many features will be considered when looking for the best way to split the tree." +
                "</p>")
        divider()

    def max_leaf_nodes_help():
        if st.button("What is this?", type="tertiary", icon=":material/help:", key="max_leaf_nodes_help"):
            st.session_state.help_toggle_max_leaf_nodes = not st.session_state.help_toggle_max_leaf_nodes

        if st.session_state.help_toggle_max_leaf_nodes:
            st.html("<p style='font-size: 0.9em'>" +
                "This controls the maximum amount of leaf nodes a tree can have." +
                "</p>")
        divider()

def train_model():
    """Trains model on loaded data, doesnt check data is loaded, called by train model button"""
    # Prepare data
    X = st.session_state.training_dataframe.copy()
    X = X.drop(st.session_state.label_column, axis=1)
    y = st.session_state.training_dataframe[st.session_state.label_column]

    st.session_state.clf = RandomForestClassifier(max_depth=st.session_state.max_depth, 
                                                  bootstrap=False, 
                                                  n_estimators=st.session_state.n_estimators,
                                                  max_features=st.session_state.max_features,
                                                  max_leaf_nodes=st.session_state.max_leaf_nodes)

    st.session_state.clf.fit(X, y)
    classes_in_model = st.session_state.clf.classes_

    # this is where model_class_dict is initialised. stores class names as keys and their order as values
    # use keys() to get labels
    st.session_state.model_class_dict = {}
    i = 0
    for c in classes_in_model:
        st.session_state.model_class_dict[c] = i
        i += 1
    st.session_state.model_trained = True
    st.session_state.thought_process = None
    st.session_state.model_evaluations = None

# Page layout

# Sidebar
with st.sidebar:
    # checks if the labels in the training and testing sets match/if any are missing
    # if any of the checks fail the user will be warned but not prevented from continuing
    def _check_labels_warnings(training_classes_set, testing_classes_set, training_class_count):
        # if any classes don't match or are missing in the testing set
        if training_classes_set != testing_classes_set:

            # if any classes in the testing set don't match those in the training set
            if training_classes_set.union(testing_classes_set) != training_classes_set:
                st.warning("""
                Testing set contains class labels training set doesn't. The trained model won't predict these labels.\n
                To fix this use stratified splitting in the data loading tab which maintains the number of classes in each set.
                """,
                           icon=":material/warning:")
                st.session_state.data_split_valid = False
                return

            st.warning("""
            Testing set contains class labels training set doesn't. The trained model won't predict these labels.\n
            To fix this use stratified splitting in the data loading tab which maintains the number of classes in each set.
            """,
                        icon=":material/warning:")
            st.session_state.data_split_valid = False
            return

        if training_class_count == 1:
            st.warning("""
            Only one class has been detected in the training set.\n
            Try a different dataset or label, or navigate to the data loading page to split it using random sampling.
            """,
                       icon=":material/warning:")
            st.session_state.data_split_valid = False
            return

        st.session_state.data_split_valid = True

        # sidebar function
    def _modeltrainingpy_sidebar():
        if st.session_state.uploaded_csv is None:
            st.write("Go to the data loading page to load your csv")
            return

        if not st.session_state.data_split:
            st.write("Go to the data loading page to make the training and testing sets")
            return
        else:
            columns_list = list(st.session_state.dataframe.columns)

            st.session_state.label_column = st.selectbox("Select label column: ", columns_list)

            # get label column
            col_index = list(st.session_state.dataframe).index(st.session_state.label_column)

            # converts label columns in intermediates to text and adds to training_dataframe and testing_dataframe
            # this is to prevent errors caused by labels that were stored as floats (.fit doesn't accept labels passed as floats)
            st.session_state.training_dataframe = st.session_state.training_intermediate.copy()
            st.session_state.testing_dataframe = st.session_state.testing_intermediate.copy()

            # convert all values to string in each
            temp_training_col = st.session_state.training_dataframe[st.session_state.label_column]
            temp_testing_col = st.session_state.testing_dataframe[st.session_state.label_column]

            training_label_col = pd.Series([str(temp_training_col[v]) for v in temp_training_col.index])
            testing_label_col = pd.Series([str(temp_testing_col[v]) for v in temp_testing_col.index])

            # drop old column, insert new column
            st.session_state.training_dataframe.drop(st.session_state.dataframe.columns[col_index], axis=1, inplace=True)
            st.session_state.training_dataframe.insert(col_index, st.session_state.dataframe.columns[col_index], training_label_col)

            st.session_state.testing_dataframe.drop(st.session_state.dataframe.columns[col_index], axis=1, inplace=True)
            st.session_state.testing_dataframe.insert(col_index, st.session_state.dataframe.columns[col_index], testing_label_col)

            # get all possible class labels
            all_labels = st.session_state.dataframe[st.session_state.dataframe.columns[col_index]].unique()

            # get all possible class labels in training
            training_classes_set = set(st.session_state.training_dataframe[st.session_state.training_dataframe.columns[col_index]].unique())
            training_class_count = len(training_classes_set)

            # get all possible class labels from testing
            # this is saved in session_state for later on
            st.session_state.classes_in_testing_list = st.session_state.testing_dataframe[st.session_state.testing_dataframe.columns[col_index]].unique()
            testing_classes_set = set(st.session_state.classes_in_testing_list)

            # perform checks (doing it like this so only one warning should display)
            _check_labels_warnings(training_classes_set, testing_classes_set, training_class_count)

            # check if this is binary or multi-class classification
            total_class_count = len(all_labels)

            if total_class_count < 3:
                st.session_state.classification_type = "Binary"
            else:
                st.session_state.classification_type = "Multi-class"
            st.write(f"Classification type: {st.session_state.classification_type} ({training_class_count} in training, " +
                     f"{total_class_count} unique classes detected overall)")
            spacing()

            # Model related functions
            clf_parameters.n_estimators()
            clf_parameters.n_estimators_help()

            clf_parameters.max_depth()
            clf_parameters.max_depth_help()

            clf_parameters.max_leaf_nodes()
            clf_parameters.max_leaf_nodes_help()

            clf_parameters.max_features()
            clf_parameters.max_features_help()


            st.button("Train model", on_click=train_model, icon=":material/playlist_play:")

            if st.session_state.model_trained:
                st.html("<p style='font-size: 0.9em'>" +
                    "Model has been trained." +
                    "</p>")

            tree_visualisation.toggle_button()
    _modeltrainingpy_sidebar()

    st.write("Once you have trained your model you can continue to the testing tab.")

# Main body
tree_visualisation.view()