import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
import random
from sklearn import tree

from styling import divider, spacing, tr

# this is used to get and display all the trees and votes
@dataclass
class ModelThoughtProcess:
    tree: int = 0   # track tree we're on
    node: int = 0   # track node/question we're looking at
    input_features: dict = field(default_factory=dict)
    feature_names: list = field(default_factory=list)
    possible_classes: list = field(default_factory=list)

    def __post_init__(self):
        self.input_features = st.session_state.features_in
        self.feature_names = list(st.session_state.features_in.keys())
        self.possible_classes = list(st.session_state.model_class_dict.keys())

    def is_leaf(self):
        left = st.session_state.clf.estimators_[self.tree].tree_.children_left[self.node]
        right = st.session_state.clf.estimators_[self.tree].tree_.children_right[self.node]

        return left == -1 and right == -1

    def getComparison(self):
        feature_idx = st.session_state.clf.estimators_[self.tree].tree_.feature[self.node]
        feature_idx -= 1    # for some reason the number it gives is one ahead of its index in feature_names
        threshold = st.session_state.clf.estimators_[self.tree].tree_.threshold[self.node]
        feature_name = self.feature_names[feature_idx]
        return threshold, feature_name, self.answerCondition(threshold, feature_name)

    # what's returned here will be the vote cast by that tree
    def getPredictedClass(self):
        pred_class_idx = np.argmax(st.session_state.clf.estimators_[self.tree].tree_.value[self.node])
        return self.possible_classes[pred_class_idx]

    def answerCondition(self, threshold, feature_name):
        left = st.session_state.clf.estimators_[self.tree].tree_.children_left[self.node]
        right = st.session_state.clf.estimators_[self.tree].tree_.children_right[self.node]

        ans = self.input_features[feature_name] <= threshold     # note: comparison will always be self.input_features[feature_name] <= threshold

        self.node = left if ans else right
        return ans

class tryout_walkthrough:
    def get_steps():
        paths = []  # list of dictionaries where node is the key to another dict with keys/values: threshold, feature, and result
        votes = []  # votes for each tree

        # get paths and votes for each tree
        for current_tree in range(len(st.session_state.clf.estimators_)):
            paths.append({})
            current_node = 0

            st.session_state.thought_process.tree = current_tree
            st.session_state.thought_process.node = 0

            while True:
                current_node = st.session_state.thought_process.node

                # get each step in the tree
                paths[current_tree][current_node] = {}

                paths[current_tree][current_node]["threshold"], paths[current_tree][current_node]["feature"], paths[current_tree][current_node]["result"] = st.session_state.thought_process.getComparison()

                if st.session_state.thought_process.is_leaf():
                    break

            # once at end of tree
            # represent end of tree
            paths[current_tree]["End"] = {"feature": None}

            # get class
            votes.append(st.session_state.thought_process.getPredictedClass())

        return paths, votes


class random_features():
    def generate_random_features():
        st.session_state.thought_process = None

        for feature in st.session_state.clf.feature_names_in_:
            st.session_state.feature_to_generate = feature

            if st.session_state.feature_type[feature] in ("Number", "Nombre"):
                # get min and max values
                X = pd.concat([st.session_state.training_intermediate, st.session_state.testing_intermediate]).reset_index()

                col_list = list(X.columns)
                col_index = col_list.index(feature)
                feature_values = X.iloc[:, col_index]

                min_feat = feature_values.min()
                max_feat = feature_values.max()

                # check to make sure a decimal portion is needed
                full_column = feature_values.convert_dtypes(infer_objects=True)
                if isinstance(full_column.iat[0], (int, np.int_, np.int8, np.int16, np.int32, np.int64)):
                    decimal_needed = False
                else:
                    decimal_needed = True

                st.session_state.features_in[feature] = random_features._generate_within_range(min_feat, max_feat, decimal_needed)
            else:
                # get all possible labels for this value
                col_list = list(st.session_state.dataframe.columns)
                col_index = col_list.index(feature)
                all_labels = list(st.session_state.dataframe.iloc[:, col_index].unique())

                st.session_state.features_in[feature] = random_features._generate_label(all_labels)

    @staticmethod
    # picks a random value
    def _generate_label(all_labels):
        rand_index = random.randrange(0, len(all_labels))
        rand_label = all_labels[rand_index]

        return rand_label

    # generates a value within the min and max
    @staticmethod
    def _generate_within_range(min_feat, max_feat, decimal_needed):
        # setup
        min_whole_half = int(min_feat)
        min_frac_half = 0
        max_whole_half = int(max_feat)
        max_frac_half = 0

        # if there's no range between the features, add as-is and skip over the rest
        if min_feat == max_feat:
            return min_feat

        # if min is a decimal number of some kind, split and prepare a whole and fraction half for random generation
        if min_feat % 1 != 0:
            min_as_str = str(min_feat)

            min_whole_half, min_frac_half = min_as_str.split(".")
            min_whole_half = int(min_whole_half)

            # preserve leading zeros by flipping the number
            min_frac_half = int(min_frac_half[::-1])

        # ditto
        if max_feat % 1 != 0:
            max_as_str = str(max_feat)

            max_whole_half, max_frac_half = max_as_str.split(".")
            max_whole_half = int(max_whole_half)

            max_frac_half = int(max_frac_half[::-1])

        # skip generating the whole half if there's no range in-between
        if min_whole_half == max_whole_half:
            rand_whole = min_feat
        else:
            rand_whole = random.randrange(min_whole_half, max_whole_half + 1)   # +1 is so max is included

        if not decimal_needed:
            rand_frac = 0
        else:
            # check to make sure frac will not breach max or min
            if rand_whole == max_whole_half:  # frac may breach max
                if max_frac_half != 0:
                    rand_frac = random.randrange(0, max_frac_half)
                else:
                    rand_frac = 0
            elif rand_whole == min_whole_half:  # frac may breach min
                # get number of digits in frac
                frac_length = len(str(min_frac_half))

                # 10^frac_length to get the placement above
                # (imagine this is 1.0, so the randrange is generating between min and 0.9999...9 where number of digits = len(min_frac_half))
                one_equiv = 10 ** frac_length

                rand_frac = random.randrange(min_frac_half, one_equiv)
            else:
                # generate 10 random bits to use in-between
                rand_frac = random.getrandbits(10)

        rand_frac = "0." + str(rand_frac)[::-1]
        rand_frac = np.float64(rand_frac)

        rand_feature = rand_whole + rand_frac
        return rand_feature

with st.sidebar:
    def _modeltryout_sidebar():

        if st.session_state.uploaded_csv is None:
            st.write(tr("go_load_csv"))
            return

        if not st.session_state.data_split:
            st.write(tr("go_split"))
            return

        if st.session_state.model_trained:
            if st.session_state.features_in is None or set(st.session_state.features_in.keys()) != set(st.session_state.clf.feature_names_in_):
                # get feature names in model
                col = st.session_state.clf.feature_names_in_

                st.session_state.features_in = {}
                st.session_state.feature_type = {}

                for feature in col:
                    st.session_state.features_in[feature] = 0.00
                    st.session_state.feature_type[feature] = "Number"

            st.write(tr("feature_types"))
            for feature in st.session_state.features_in:
                st.session_state.feature_type[feature] = st.selectbox(
                    f"{feature} data type",
                    [tr("number"), tr("label")],
                )
                divider(0.5)
            spacing()

            show_random_input = st.toggle(tr("generate_features"))

            if show_random_input:
                # this button will generate features within a range based on the min and max values for each column
                st.button(tr("generate_button"), on_click = random_features.generate_random_features)
            else:
                spacing(0.5)
                st.write(tr("enter_features"))

                # get features from user (this resets randomly generated features)
                for feature in st.session_state.features_in:
                    if st.session_state.feature_type[feature] in ("Number", tr("number")):
                        st.session_state.features_in[feature] = st.number_input(feature, step=0.01)

                    else:
                        col_list = list(st.session_state.dataframe.columns)
                        col_index = col_list.index(feature)
                        st.session_state.features_in[feature] = st.selectbox(feature, list(st.session_state.dataframe.iloc[:, col_index].unique()))
                    divider(0.5)

            if st.button(tr("submit")):
                st.session_state.current_tree = 0
                st.session_state.thought_process = ModelThoughtProcess()
        else:
            st.write(tr("go_train"))
    _modeltryout_sidebar()

# main
if st.session_state.features_in is not None:
    st.header(tr("feature_preview"))
    st.dataframe(pd.DataFrame(st.session_state.features_in, [0]))

if st.session_state.thought_process is not None:
    paths, votes = tryout_walkthrough.get_steps()

    votes_tab, paths_tab = st.tabs([tr("vote_summary"), tr("path_view")])
    with votes_tab:
        # show vote summary
        st.header(tr("vote_summary"))
        st.subheader(tr("all_votes"))

        st.dataframe(pd.Series(votes, index=[f"Tree {x}" for x in range(len(st.session_state.clf.estimators_))]))

        # show votes per class
        st.subheader(tr("votes_per_class"))
        votes_per_list = []

        for c in st.session_state.clf.classes_:
            votes_per_list.append(0)

        for v in votes:
            v_index = st.session_state.model_class_dict[v]

            votes_per_list[v_index] += 1


        st.dataframe(pd.Series(votes_per_list, index=list(st.session_state.clf.classes_)))

        # show predicted class
        predicted = list(st.session_state.clf.classes_)[votes_per_list.index(max(votes_per_list))]
        st.write(("Predicted class overall is:" if tr("label") == "Label" else "Classe prédite au global :") + f" {predicted}")

    with paths_tab:
        # let user select the tree they want to view (displayed as table)
        path_to_view = st.selectbox(tr("path_to_view"), [x for x in range(len(st.session_state.clf.estimators_))])

        if st.button(tr("view_path")):
            node_list = list(paths[path_to_view].keys())
            feature_value_list = list()
            comparison_list = list()
            result_list = list()

            # generate lists
            for x in node_list:
                if paths[path_to_view][x]['feature'] is None:   # end of tree
                    feature_value_list.append("")
                    comparison_list.append("Decision node, no comparison to be made.")
                    result_list.append(votes[path_to_view])
                else:
                    feature_value_list.append(paths[path_to_view][x]['feature'])
                    comparison_list.append(f"{st.session_state.features_in[paths[path_to_view][x]['feature']]} <= {paths[path_to_view][x]['threshold']}")

                    if paths[path_to_view][x]['result']:
                        result_list.append("True")
                    else:
                        result_list.append("False")

            st.subheader(("Tree " if tr("label") == "Label" else "Arbre ") + str(st.session_state.current_tree + 1))

            # snagged from how_it_works, shows tree
            st.caption("Cards without a comparison are at the end of a question chain." if tr("label") == "Label" else "Les cartes sans comparaison se trouvent à la fin d'une chaîne de questions.")
            dt = st.session_state.clf.estimators_[path_to_view]
            tree.plot_tree(dt)

            # Create a matplotlib figure
            fig, ax = plt.subplots(figsize=(12, 8))
            tree.plot_tree(dt, feature_names=list(st.session_state.clf.feature_names_in_),
                           class_names=st.session_state.clf.classes_, filled=True, ax=ax)

            # Display the figure in Streamlit
            st.pyplot(fig)

            # generate table to represent path in tree
            path_view = pd.DataFrame({"Node": node_list,
                                  "Feature Value": feature_value_list,
                                  "Comparison": comparison_list,
                                  "Result": result_list})

            st.dataframe(path_view)

            st.write(("Predicted class in this tree is:" if tr("label") == "Label" else "Classe prédite par cet arbre :"), votes[path_to_view])