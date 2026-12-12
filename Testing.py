import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import shap
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score, RocCurveDisplay,
                             det_curve, DetCurveDisplay, zero_one_loss, accuracy_score, recall_score, precision_score)
from streamlit import session_state

from styling import divider, spacing, tr

# class to hold evaluation functions
class model_evaluation_functions:
    def run_evaluations_button():
        st.button(tr("run_evaluations"), icon=":material/playlist_play:", on_click=model_evaluation_functions._run_evaluations)

    # prepares data, produces predictions, and runs all the evaluation functions below
    def _run_evaluations():
        # prepare data
        X = st.session_state.testing_dataframe.copy()
        X = X.drop(st.session_state.label_column, axis=1)
        st.session_state.y_true = st.session_state.testing_dataframe[st.session_state.label_column]

        baseline_y_pred = st.session_state.clf.predict(X)
        st.session_state.y_pred_probabilities = st.session_state.clf.predict_proba(X)

        # generate predictions based on threshold
        if st.session_state.classification_type == "Binary":
            st.session_state.y_pred = []

            # if probability of pos class is above threshold and probability of neg class
            pos_prob = st.session_state.y_pred_probabilities[:, 0]
            neg_prob = st.session_state.y_pred_probabilities[:, 0]

            # catch single-label models
            if len(st.session_state.clf.classes_) == 1:
                st.session_state.y_pred = [st.session_state.clf.classes_[0] for i in st.session_state.y_pred_probabilities[:, 0]]
            else:
                st.session_state.y_pred = np.where(st.session_state.y_pred_probabilities[:, 0] >= st.session_state.eval_threshold,
                                            st.session_state.clf.classes_[0], st.session_state.clf.classes_[1])
        else:
            st.session_state.y_pred = [str(x) for x in np.argmax(st.session_state.y_pred_probabilities, axis=1)]

        if st.session_state.classification_type == "Binary":
            average = "binary"
        else:
            average = "macro"

        # create a dictionary of evaluation figures
        st.session_state.model_evaluations = {
            "confusion_matrix": model_evaluation_functions._make_confusion_matrix(),
            "zero_one_loss": zero_one_loss(st.session_state.y_true, st.session_state.y_pred),
            "accuracy": accuracy_score(st.session_state.y_true, st.session_state.y_pred),
            "overall_recall": recall_score(st.session_state.y_true, st.session_state.y_pred, average=average, zero_division=0.0,
                                                pos_label=list(st.session_state.model_class_dict.keys())[0],
                                                labels=[list(st.session_state.model_class_dict.keys())[0]]),
            "overall_precision": precision_score(st.session_state.y_true, st.session_state.y_pred, average=average, zero_division=0.0,
                                                 pos_label=list(session_state.model_class_dict.keys())[0],
                                                 labels=[list(st.session_state.model_class_dict.keys())[0]])
        }

        # add binary or multiclass-specific metrics
        if st.session_state.classification_type == "Binary":
            st.session_state.pos_class_for_roc = st.session_state.classes_in_testing_list[0]
            st.session_state.pos_class_for_det = st.session_state.pos_class_for_roc
            # catches single-label models and testing datasets
            if len(st.session_state.model_class_dict) > 1 and len(st.session_state.classes_in_testing_list) > 1:
                st.session_state.model_evaluations["roc_curve"] = model_evaluation_functions._make_roc_curve()
                st.session_state.model_evaluations["det_curve"] = model_evaluation_functions._make_det_curve()
        else:
            model_evaluation_functions._multi_to_binary()
            st.session_state.model_evaluations["recall_dict"] = model_evaluation_functions._make_multiclass_recall()
            st.session_state.model_evaluations["precision_dict"] = model_evaluation_functions._make_multiclass_precision()

        # Compute SHAP values for explainability
        st.session_state.shap_values = model_evaluation_functions._make_shap(X)

    def _make_confusion_matrix():
        fig,ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(st.session_state.y_true, st.session_state.y_pred, ax=ax)
        ax.set_title("Confusion Matrix")
        return fig

    def _make_roc_curve():
        c = st.session_state.pos_class_for_roc
        fig, ax = plt.subplots()
        ax.grid(linestyle="--")

        # set true_class, target and title according to classification type
        if st.session_state.classification_type == "Binary":
            true_class = c
            target = st.session_state.y_true.copy()
            title = f"ROC (Receiver Operating Characteristic) Curve"
        else:
            true_class = c
            target = st.session_state.multi_to_binary_eval[c][0]
            title = f"ROC (Receiver Operating Characteristic) Curve\nClass {c} vs. Rest"

        # make dummy classifier (gives the same value no matter what)
        X = st.session_state.testing_dataframe.copy()
        X = X.drop(st.session_state.label_column, axis=1)
        constant_classifier = DummyClassifier(strategy="constant", constant=true_class).fit([c, f"not {c}"], [c, f"not {c}"])    # these params technically don't matter but are necessary to run
        RocCurveDisplay.from_estimator(constant_classifier, [c, f"not {c}"], [c, f"not {c}"], name="Non-informative baseline",
                                       curve_kwargs={"color": "black", "linestyle": "--"}, ax=ax)

        # get probabilities for specifically c through slicing the relevant column out
        if c in st.session_state.model_class_dict:
            p = st.session_state.y_pred_probabilities[:, st.session_state.model_class_dict[c]]
        else:
            # this is for when testing contains a class the model was never exposed to
            # generates a list consisting entirely of zeros the same length as an entry in y_pred_probabilities would be
            p = [0 for i in st.session_state.y_pred_probabilities[:, 0]]

        RocCurveDisplay.from_predictions(target, p, pos_label=true_class, ax=ax)

        ax.set_title(title)
        return fig

    def _make_det_curve():
        c = st.session_state.pos_class_for_det
        fig, ax = plt.subplots()
        ax.grid(linestyle="--")

        # set true_class, target and title according to classification type
        if st.session_state.classification_type == "Binary":
            true_class = c
            target = st.session_state.y_true.copy()
            title = f"DET (Detection Error Tradeoff) Curve"
        else:
            true_class = c
            target = st.session_state.multi_to_binary_eval[c][0]
            title = f"DET (Detection Error Tradeoff) Curve\nClass {c} vs. Rest"


        X = st.session_state.testing_dataframe.copy()
        X = X.drop(st.session_state.label_column, axis=1)
        constant_classifier = DummyClassifier(strategy="constant", constant=true_class).fit([c, f"not {c}"], [c, f"not {c}"])    # these params technically don't matter but are necessary to run
        DetCurveDisplay.from_estimator(constant_classifier, [c, f"not {c}"], [c, f"not {c}"], name="Non-informative baseline",
                                       color = "black", linestyle = "--", ax=ax)

        if c in st.session_state.model_class_dict:
            p = st.session_state.y_pred_probabilities[:, st.session_state.model_class_dict[c]]
        else:
            # this is for when testing contains a class the model was never exposed to
            # generates a list consisting entirely of zeros the same length as an entry in y_pred_probabilities would be
            p = [0 for i in st.session_state.y_pred_probabilities[:, 0]]

        DetCurveDisplay.from_predictions(target, p, pos_label=true_class, ax=ax)

        ax.set_title(title)
        return fig

    @staticmethod
    def _make_shap(X):

        try:
            explainer = shap.TreeExplainer(st.session_state.clf)
            shap_values = explainer.shap_values(X)
        except Exception:
            explainer = shap.KernelExplainer(
                st.session_state.clf.predict_proba, shap.sample(X, min(100, X.shape[0]))
            )
            shap_values = explainer.shap_values(X)
        return shap_values

    ### multiclass classification only
    def _multi_to_binary():
        # create binary versions of class labels where class c is the "positive" class and all others are the "negative"
        # [0] = list of true, [1] = list of predicted
        # set everything up
        t = st.session_state.y_true.copy()  # original true values
        p = st.session_state.y_pred.copy()  # original predicted values
        st.session_state.multi_to_binary_eval = {}

        for c in st.session_state.classes_in_testing_list:
            st.session_state.multi_to_binary_eval[c] = [list(), list()]

        # now everything is initialised, start binarising things
        for c in st.session_state.classes_in_testing_list: # c here will be treated as the "True" class. all other classes are False
            i = 0
            for x in t:
                # if true class in t (x) is the same as c, write as "{c}". otherwise, write as "not {c}"
                if c == x:
                    st.session_state.multi_to_binary_eval[c][0].append(c)
                else:
                    st.session_state.multi_to_binary_eval[c][0].append("not " + c)

                # if predicted class in p is the same as c, write as "{c}". otherwise, write as "not {c}"
                if c == p[i]:
                    st.session_state.multi_to_binary_eval[c][1].append(c)
                else:
                    st.session_state.multi_to_binary_eval[c][1].append("not " + c)

                # iterate
                i += 1

    def _make_multiclass_recall():
        recall_dict = {}

        # make each
        for c in st.session_state.classes_in_testing_list:
            recall_dict[c] = recall_score(st.session_state.multi_to_binary_eval[c][0],
                                          st.session_state.multi_to_binary_eval[c][1],
                                          pos_label=c, zero_division=0.0)

        return recall_dict

    def _make_multiclass_precision():
        precision_dict = {}

        # make each
        for c in st.session_state.classes_in_testing_list:
            precision_dict[c] = precision_score(st.session_state.multi_to_binary_eval[c][0],
                                                st.session_state.multi_to_binary_eval[c][1],
                                                pos_label=c)

        return precision_dict

    def multiclass_roc_curve_settings():
        st.session_state.pos_class_for_roc = st.selectbox(tr("positive_label"), st.session_state.classes_in_testing_list,
                                                          key="select_pos_for_roc")

        if st.button(tr("view_roc")):
            st.session_state.model_evaluations["multiclass_roc_curve"] = model_evaluation_functions._make_roc_curve()
            st.pyplot(st.session_state.model_evaluations["multiclass_roc_curve"])

    def multiclass_det_curve_settings():
        st.session_state.pos_class_for_det = st.selectbox(tr("positive_label"), st.session_state.classes_in_testing_list,
                                                          key="select_pos_for_det")

        if st.button(tr("view_det")):
            st.session_state.model_evaluations["multiclass_det_curve"] = model_evaluation_functions._make_det_curve()
            st.pyplot(st.session_state.model_evaluations["multiclass_det_curve"])

# Page Layout

# Sidebar
with st.sidebar:
    def _modelevaluationpy_sidebar():

        if st.session_state.uploaded_csv is None:
            st.write(tr("go_load_csv"))
            return

        if not st.session_state.data_split:
            st.write(tr("go_split"))
            return

        if st.session_state.model_trained:
            if not st.session_state.data_split_valid:
                st.warning("Your testing dataset contains classes that the model has not seen due to them not being present in the training data. To fix this enable randomised splitting and re-split data in the loading tab.",
                           icon=":material/warning:")

            if st.session_state.classification_type == "Binary":
                st.session_state.eval_threshold = st.sidebar.slider(tr("threshold"), 0.0, 1.0, 0.5, 0.05)

                if st.button(tr("what_is_this"), type="tertiary", icon=":material/help:", key="eval_threshold_help"):
                    st.session_state.help_toggle_eval_threshold = not st.session_state.help_toggle_eval_threshold

                if st.session_state.help_toggle_eval_threshold:
                    st.html("<p style='font-size: 0.9em'>" +
                            f"This setting affects how likely class {st.session_state.classes_in_testing_list[0]} is to be predicted." +
                            "</p>" +
                            "<p style='font-size: 0.9em'>" +
                            f"If the probability of class {st.session_state.classes_in_testing_list[0]} is above the threshold and above the probability of class {st.session_state.classes_in_testing_list[1]}, that class will be predicted." +
                            "</p>" +
                            "<p style='font-size: 0.9em'>" +
                            f"High thresholds mean class {st.session_state.classes_in_testing_list[0]} will be picked when probabilities of both are low. Low thresholds mean class {st.session_state.classes_in_testing_list[0]} will be picked more often overall." +
                            "</p>")
                divider()

            st.write(tr("click_evaluations"))
            model_evaluation_functions.run_evaluations_button()
        else:
            st.write(tr("go_train"))


    _modelevaluationpy_sidebar()


# Main
if st.session_state.model_evaluations is not None:
    # show predicted and true values and metrics
    results_tab, cfm_tab, roc_tab, det_tab, shap_tab = st.tabs([tr("prediction_results"), tr("confusion_matrix"), tr("roc_curve"),
                                                      tr("det_curve"), tr("shap_summary")])

    with results_tab:
        st.write("These are the probabilities of each class for each given set of features. The highest probability is the prediction." if tr("label") == "Label" else "Voici les probabilités de chaque classe pour les variables saisies. La plus élevée correspond à la prédiction du modèle.")

        # make and display dataframe for probabilities alongside features and true class
        features = st.session_state.testing_dataframe.copy()
        features = features.drop(st.session_state.label_column, axis=1)

        label_columns = []
        for c in st.session_state.model_class_dict:
            label_columns.append("Probability class = " + c)

        temp_prob = pd.DataFrame(st.session_state.y_pred_probabilities, columns=label_columns)

        prob_view = features.join([temp_prob, pd.DataFrame({"Predicted": st.session_state.y_pred, "True": st.session_state.y_true})])
        st.dataframe(prob_view)

        if st.button(tr("what_are_these"), type="tertiary", icon=":material/help:", key="zarp_help"):
            st.session_state.help_toggle_zarp_eval = not st.session_state.help_toggle_zarp_eval

        if st.session_state.help_toggle_zarp_eval:
            st.html("<p style='font-size: 0.9em'>" +
                "Zero-one Loss: Equivalent to 1 - accuracy. Closer to 0 is better." +
                "<br/>Accuracy: Percentage of all samples that were predicted correctly. Closer to 1 is better." +
                "<br/>Recall: Percentage of samples of the positive class that were predicted correctly. Closer to 1 is better." +
                "<br/>Precision: Percentage of positive predictions for samples that are actually positive. Closer to 1 is better."
                "</p>")

        st.write("Zero-one Loss:", str(st.session_state.model_evaluations["zero_one_loss"]))

        st.html("<div>" +
                f"<p style='display: inline-block; margin-right: 3em'>Accuracy: {st.session_state.model_evaluations['accuracy']}</p>" +
                f"<p style='display: inline-block; margin-right: 3em'>Recall: {str(st.session_state.model_evaluations['overall_recall'])}</p>" +
                f"<p style='display: inline-block'>Precision: {str(st.session_state.model_evaluations['overall_precision'])}</p>" +
                "</div>")

        if st.session_state.classification_type == "Multi-class":
            # make and display dataframe for recall and precision per class
            # convert classes_in_testing_list to a dictionary
            temp_dict = {}
            for v in st.session_state.classes_in_testing_list:
                temp_dict[v] = v

            metrics_view = pd.DataFrame({"True Label": temp_dict, "Recall": st.session_state.model_evaluations["recall_dict"],
                                              "Precision": st.session_state.model_evaluations["precision_dict"]})
            st.dataframe(metrics_view)

    with cfm_tab:
        st.pyplot(st.session_state.model_evaluations["confusion_matrix"])

    with roc_tab:
        st.write("""
        The ROC (Receiver Operating Characteristic) Curve plots the true positive rate against the false positive rate.
        An ideal ROC curve reaches the top-left corner of the axes.\n
        The closer the curve is to the dotted line (non-informative baseline), the closer it performs to a classifier that predicts randomly. 
        If it goes beneath this line, that means it makes more errors than it would if it predicted randomly.
        """)

        if st.session_state.classification_type == "Binary":
            # catches single-label models and testing datasets
            if len(st.session_state.model_class_dict) > 1 and len(st.session_state.classes_in_testing_list) > 1:
                st.pyplot(st.session_state.model_evaluations["roc_curve"])
            else:
                spacing()
                st.error("ROC curve is undefined as there's only one label to test for.",
                         icon=":material/error:")

        else:
            # catches single-label testing datasets
            if len(st.session_state.classes_in_testing_list) > 1:
                model_evaluation_functions.multiclass_roc_curve_settings()
            else:
                spacing()
                st.error("ROC curve is undefined as there's only one label to test for.",
                         icon=":material/error:")

    with det_tab:
        st.write("""
        The DET (Detection Error Tradeoff) Curve plots the false negative rate against the false positive rate. 
        An ideal DET curve is on the bottom-left corner of the axes.\n
        The closer the curve is to the dotted line (non-informative baseline), the closer it performs to a classifier that predicts randomly.
        If it goes above this line, that means it makes more errors than it would if it predicted randomly.
        """)

        if st.session_state.classification_type == "Binary":
            # catches single-label models and testing datasets
            if len(st.session_state.model_class_dict) > 1 and len(st.session_state.classes_in_testing_list) > 1:
                st.pyplot(st.session_state.model_evaluations["det_curve"])
            else:
                spacing()
                st.error("DET curve is undefined as there's only one label to test for.",
                         icon=":material/error:")
        else:
            # catches single-label testing datasets
            if len(st.session_state.classes_in_testing_list) > 1:
                st.info("Note: if no curve shows, this is likely because there are no false negatives and no false positives for that class.",
                        icon=":material/info:")
                model_evaluation_functions.multiclass_det_curve_settings()
            else:
                spacing()
                st.error("DET curve is undefined as there's only one label to test for.",
                         icon=":material/error:")

        with shap_tab:
            # Features for SHAP plotting
            X_scaled = st.session_state.testing_dataframe.drop(st.session_state.label_column, axis=1)
            shap_values = st.session_state.shap_values
            classes = st.session_state.clf.classes_

            # Had issues with the SHAP columns not being readable or going off screen
            X_truncated = X_scaled.copy()
            X_truncated.columns = [c if len(c) <= 25 else c[:22] + "..." for c in X_scaled.columns]

            # Decide plot type based on number of features
            plot_type = "dot" if X_truncated.shape[1] <= 20 else "bar"


            def plot_shap(values, X, plot_type="dot", class_name=None):
                n_features = X.shape[1]
                height = max(6, n_features * 0.4)
                width = min(18, max(12, n_features * 0.5))
                plt.figure(figsize=(width, height))
                shap.summary_plot(values, X, show=False, plot_type=plot_type, plot_size=(width, height))
                title = f"SHAP Summary" if class_name is None else f"SHAP Summary - Class: {class_name}"
                plt.title(title, fontsize=16, fontweight='bold', pad=20)
                if plot_type == "bar" and n_features > 15:
                    plt.xticks(rotation=45, ha='right', fontsize=10)
                else:
                    plt.xticks(fontsize=12)
                plt.yticks(fontsize=12)
                plt.tight_layout()
                st.pyplot(plt.gcf())
                plt.close()


            # Plot SHAP values for each class
            if isinstance(shap_values, list):
                for i in range(len(classes)):
                    plot_shap(shap_values[i], X_truncated, plot_type=plot_type, class_name=classes[i])
            else:
                plot_shap(shap_values, X_truncated, plot_type=plot_type)