import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn import model_selection
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.preprocessing import StandardScaler

from styling import divider, spacing

def data_view():
    """Displays loaded dataframe"""
    if st.session_state.uploaded_csv is not None:
        st.write("Original Dataset")
        st.dataframe(st.session_state.dataframe)

def preprocessed_view():
    """Displays the preprocessed form of the dataframe"""
    if st.session_state.preprocessing_intermediate is not None:
        st.write("Preprocessed Dataset")
        st.dataframe(st.session_state.preprocessing_intermediate)

def split_view():
    """Displays the split forms of the dataframe"""
    if st.session_state.data_split:
        st.write("Training Dataset")
        st.dataframe(st.session_state.training_intermediate)
        st.write("Testing Dataset")
        st.dataframe(st.session_state.testing_intermediate)

# class for holding dataset submission fields
class dataset_submission:
    def scikit_dataset_selection():
        st.session_state.predefined_dataset = st.selectbox("Predefined datasets", ["~ Select a dataset ~", "Iris", "Wine"])

        # when this button is pressed, load the selected dataset into dataframe
        if st.button("Load Dataset"):
            if st.session_state.predefined_dataset == "Iris":
                st.session_state.data_split = False
                st.session_state.uploaded_csv = load_iris(as_frame=True).frame
                # this is done so the label column shows up first with a more descriptive name for a more intuitive view
                st.session_state.dataframe = st.session_state.uploaded_csv.copy()
                # first swap the columns
                col_list = list(st.session_state.dataframe.columns)
                first_col, class_col = col_list.index("sepal length (cm)"), col_list.index("target")
                col_list[first_col], col_list[class_col] = col_list[class_col], col_list[first_col]
                st.session_state.dataframe = st.session_state.dataframe[col_list]
                # now rename target
                st.session_state.dataframe.rename(columns={"target": "species"}, inplace=True)
                # reset things
                dataset_submission._reset_all()
            elif st.session_state.predefined_dataset == "Wine":
                st.session_state.data_split = False
                st.session_state.uploaded_csv = load_wine(as_frame=True).frame
                # ditto
                st.session_state.dataframe = st.session_state.uploaded_csv.copy()
                col_list = list(st.session_state.dataframe.columns)
                first_col, class_col = col_list.index("alcohol"), col_list.index("target")
                col_list[first_col], col_list[class_col] = col_list[class_col], col_list[first_col]
                st.session_state.dataframe = st.session_state.dataframe[col_list]
                st.session_state.dataframe.rename(columns={"target": "type"}, inplace=True)
                # reset things
                dataset_submission._reset_all()
            else:
                st.error("Please select a dataset.", icon=":material/error:")

    def upload_data_button():
        """Button to upload data, automatically loads the data into csv.
        Stores the file into state.uploaded_csv which isnt needed...
        actual data is in .dataframe"""
        # Data related functions
        uploaded = st.file_uploader("Upload CSV Here", type=["csv"])

        if uploaded is not None:
            # reset everything whenever something new is loaded
            # type check helps avoid error when swapping between a predefined dataframe and uploaded csv
            if type(st.session_state.uploaded_csv) != type(uploaded) or uploaded != st.session_state.uploaded_csv:
                dataset_submission._reset_all()
                st.session_state.uploaded_csv = uploaded
                st.session_state.dataframe = pd.read_csv(st.session_state.uploaded_csv)

    def _reset_all():
        # this resets all variables related to the training and evaluation processes for consistency
        st.session_state.model_trained = False
        st.session_state.tree_visualisation = False
        st.session_state.data_split = False
        st.session_state.model_evaluations = None
        st.session_state.label_column = None
        st.session_state.data_split_valid = False
        st.session_state.thought_process = None
        st.session_state.preprocessing_intermediate = None
        st.session_state.training_intermediate = None
        st.session_state.testing_intermediate = None
        st.session_state.features_in = None

# class for functions related to splitting datasets
class dataset_splitting:
    def _split_data():
        if st.session_state.preprocessing_intermediate is not None:
            D = st.session_state.preprocessing_intermediate
        else:
            D = st.session_state.dataframe
        split_point = int((len(D.index) * (st.session_state.split_percent / 100)) // 1)

        # if random sampling is enabled, shuffle rows
        #D = D.sample(frac=1, random_state=st.session_state.split_seed, ignore_index=True)

        # split dataset
        # stored as intermediates, real training/testing will be made in ModelTraining.py
        st.session_state.training_intermediate = D.iloc[:split_point,:].reset_index(drop=True)
        st.session_state.testing_intermediate = D.iloc[split_point:, :].reset_index(drop=True)

        def stratified_split(df, label_col, test_size=0.3, random_state=42):
        # checks if set is too small to prevent crashing
            if len(df) <= df[label_col].nunique():
                raise ValueError(
                    "Dataset too small to guarantee one sample per class in test set."
                )
            train_df, test_df = train_test_split(
                df,
                test_size=test_size,
                stratify=df[label_col],
                random_state=random_state
                # ensures class distribution is proportional, was getting strange values before this
            )
            return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
        
        if "use_stratified_splitting" in st.session_state and st.session_state.use_stratified_splitting:
            if st.session_state.label_column is None:
                st.session_state.label_column= st.session_state.dataframe.columns[0]
            st.session_state.training_intermediate, st.session_state.testing_intermediate = stratified_split(D, st.session_state.label_column)

        # reset things
        st.session_state.data_split_valid = False
        st.session_state.thought_process = None
        st.session_state.model_evaluations = None
        st.session_state.model_trained = False
        st.session_state.tree_visualisation = False
        st.session_state.features_in = None
        st.session_state.data_split = True

    def data_split_options():
        """Get the percentage of data that'll be used for training and
        a seed value for randomly picking"""
        st.write("Splitting Options")
        dataset_splitting._split_data()
        st.session_state.split_percent = st.slider("Percentage in training set", min_value=1, max_value=99, value=70)
        dataset_splitting._training_percentage_help()

        #show_seed_option = st.toggle("Use random sampling", value=False)
        show_seed_option = True

        if show_seed_option:
            #st.session_state.split_seed = st.number_input("Randomness Seed", value=0)
            st.session_state.split_seed = None
            pass
        else:
            st.session_state.split_seed = None

    def data_split_button():
        pass
        #st.button("Split Data", icon=":material/call_split:", on_click=dataset_splitting._split_data)

    def _training_percentage_help():
        if st.button("What is this?", type="tertiary", icon=":material/help:", key="training_percentage_help"):
            st.session_state.help_toggle_training_percentage = not st.session_state.help_toggle_training_percentage

        if st.session_state.help_toggle_training_percentage:
            st.html("<p style='font-size: 0.9em'>" +
                "This setting controls how much of the dataset is used for training versus testing. Typically most data goes into training." +
                "</p>" +
                "<p style='font-size: 0.9em'>" +
                "If random sampling is turned on, the dataset will be automatically shuffled before being split. Ideal for avoiding bias if your dataset is sorted/rows aren't already randomly mixed." +
                "</p>" +
                "<p style='font-size: 0.9em'>" +
                "<strong>Tip:</strong> If you want to get a different shuffle, change the seed then re-run." +
                "</p>")
        divider()

class dataset_preprocessing:
    def dataset_preprocessing_options():
        #ignore_columns = set(st.multiselect("Columns to ignore", st.session_state.dataframe.columns))

        #if st.button("Normalise Data"):
        #    if len(ignore_columns) == len(st.session_state.dataframe.columns):
        #        st.error("Can't ignore all columns.", icon=":material/error:")
        #    else:
        #        dataset_preprocessing._normalise_data(ignore_columns)

        #st.button("Reset", on_click=dataset_preprocessing.reset, key="reset_preprocessing")
        pass

    def reset():
        # reset things
        st.session_state.preprocessing_intermediate = None
        st.session_state.data_split_valid = False
        st.session_state.data_split = False
        st.session_state.testing_intermediate = None
        st.session_state.training_intermediate = None
        st.session_state.thought_process = None
        st.session_state.model_evaluations = None
        st.session_state.model_trained = False
        st.session_state.tree_visualisation = False
        st.session_state.features_in = None

    @staticmethod
    def _normalise_data(ignore_columns):
        X = st.session_state.dataframe.copy()

        # preserve order
        replace_indices = []

        for col in X.columns:
            if col not in ignore_columns:
                col_index = list(X.columns).index(col)

                replace_indices.append(col_index)

        X = X.drop(ignore_columns, axis=1)    # get rid of columns that will be ignored

        X_normalised = StandardScaler().fit_transform(X)

        X = st.session_state.dataframe.copy()   # revert drop

        # replace columns
        for col in range(len(replace_indices)):
            # slice out col to replace in intermediate
            new_col = pd.Series(X_normalised[:, col])

            replace_index = replace_indices[col]

            X.iloc[:, replace_index] = new_col

        st.session_state.preprocessing_intermediate = X

        # reset things
        st.session_state.data_split_valid = False
        st.session_state.data_split = False
        st.session_state.testing_intermediate = None
        st.session_state.training_intermediate = None
        st.session_state.thought_process = None
        st.session_state.model_evaluations = None
        st.session_state.model_trained = False
        st.session_state.tree_visualisation = False
        st.session_state.features_in = None

    def _normalise_help():
        if st.button("What is this?", type="tertiary", icon=":material/help:", key="normalise_help"):
            st.session_state.help_toggle_normalise = not st.session_state.help_toggle_normalise

        if st.session_state.help_toggle_normalise:
            st.html("<p style='font-size: 0.9em'>" +
                "The button below will normalise all values to be between 1 and -1. This can help reduce a feature's impact on the model during training." +
                "</p>" +
                "<p style='font-size: 0.9em'>" +
                "Use the selection above to exclude any columns you don't want to be normalised, as they may be changed in ways you don't want." +
                "</p>")

# Sidebar
with st.sidebar:
    st.write("Dataset Selection")

    show_predefined_datasets = st.toggle("Use a predefined dataset", value=False)

    if show_predefined_datasets:
        dataset_submission.scikit_dataset_selection()
    else:
        dataset_submission.upload_data_button()
    divider()

    if st.session_state.uploaded_csv is not None:
        #dataset_preprocessing.dataset_preprocessing_options()
        #divider()

        dataset_splitting.data_split_options()
        #spacing()
        #dataset_splitting.data_split_button()
        st.session_state.use_stratified_splitting = st.toggle("Stratified Splitting", on_change=dataset_splitting._split_data, value=False)
        st.caption("This maintains an equal number of label classes in the training and testing split.")

    st.write("Once your data is loaded and split continue to the training tab.")

# Main body
data_view()
preprocessed_view()
split_view()
