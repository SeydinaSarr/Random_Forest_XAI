import streamlit as st
import numpy as np
from dataclasses import dataclass, field
import pickle
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import time
from sklearn import tree
import matplotlib.pyplot as plt

from Prediction import random_features
from styling import tr

@dataclass
class ModelWalkthrough:
    node : int = 0
    feature_names : list[str] = field(default_factory=list)
    clf : RandomForestClassifier = None
    tree_idx : int = 0
    table : pd.DataFrame = None

    def __post_init__(self):
        self.load_from_pickle()
        self.feature_names = list(self.clf.feature_names_in_)
        self.train = self.trainclass()



    def is_leaf(self):
        left = self.clf.estimators_[self.tree_idx].tree_.children_left[self.node]
        right = self.clf.estimators_[self.tree_idx].tree_.children_right[self.node]
        return left == -1 and right == -1

    def getComparison(self):
        if self.is_leaf():
            # Leaf reached, no question needed
            return None, None, self.getPredictedClass()
        feature_idx = self.clf.estimators_[self.tree_idx].tree_.feature[self.node]
        threshold = self.clf.estimators_[self.tree_idx].tree_.threshold[self.node]
        feature_name = self.feature_names[feature_idx]
        return threshold, feature_name, None
    
    def getPredictedClass(self):
        pred_class_idx = np.argmax(self.clf.estimators_[self.tree_idx].tree_.value[self.node])
        classes = self.clf.classes_
        return classes[pred_class_idx]
    
    def answerCondition(self, ans : bool):
        left = self.clf.estimators_[self.tree_idx].tree_.children_left[self.node]
        right = self.clf.estimators_[self.tree_idx].tree_.children_right[self.node]
        # Check if this is a leaf
        if self.is_leaf():
            return
        self.node = left if ans else right

    def reset(self):
        self.node = 0

    def load_from_pickle(self):
        with open('clf.pkl', 'rb') as file:
            self.clf = pickle.Unpickler(file).load()

    def pickle_clf(self):
        self.clf = st.session_state.clf
        with open('clf.pkl', 'wb') as file:
            pickle.Pickler(file).dump(self.clf)

    class trainclass:
        def __init__(self):
            self.current_row = 0

    def get_points_in_leaf(self):

        tree = self.clf.estimators_[self.tree_idx]
        inputs = get_dataframe().drop('gender', axis=1).to_numpy()
        leaf_indices = tree.apply(inputs)
        mask = leaf_indices == self.node
        return get_dataframe()[mask]



        

if ("walkthrough" not in st.session_state):
    st.session_state.walkthrough = ModelWalkthrough()
    

def create_walkthrough_instance_in_state():
    st.session_state.walkthrough = ModelWalkthrough()

@st.cache_data
def get_dataframe():
    return pd.read_csv('data/mini_for_walkthrough.csv').sample(frac=1).reset_index(drop=True)

def data_view():
    st.dataframe(get_dataframe(), height=180)


    
if ("walkthrough" in st.session_state):

    currentwalkthrough = st.session_state.walkthrough
    # Sidebar
    with st.sidebar:
        label = "There are many trees..." if tr("label") == "Label" else "Il existe plusieurs arbres..."
        currentwalkthrough.tree_idx = st.slider(label, max_value=len(currentwalkthrough.clf.estimators_), min_value=1, step=1, on_change=currentwalkthrough.reset) - 1
        

    # Main body
    if False:
        st.button("Restart", on_click=st.session_state.walkthrough.reset)
        st.button("pickle clf", on_click=st.session_state.walkthrough.pickle_clf)
        st.button("Reinstantiate", on_click=create_walkthrough_instance_in_state)

    st.caption("The dataset used to train this model" if tr("label") == "Label" else "Jeu de données utilisé pour entraîner ce modèle")
    data_view()

    tree_tab, forest_tab = st.tabs(
        ["Tree prediction and training" if tr("label") == "Label" else "Prédiction et entraînement de l'arbre",
         "Forest voting and prediction" if tr("label") == "Label" else "Vote et prédiction de la forêt"]
    )

    with tree_tab:
        st.write("The many decision trees in our model \"think\" by asking a series of questions about the person before predicting a gender. Answer questions below to see how the model traverses its tree and classifies a person." if tr("label") == "Label" else "Les nombreux arbres de décision du modèle \"réfléchissent\" en posant une série de questions sur une personne avant de prédire son genre. Répondez aux questions ci-dessous pour suivre le chemin dans l'arbre.")
        show_tree = st.toggle("Show this tree's internal question chain" if tr("label") == "Label" else "Afficher la chaîne de questions interne de cet arbre")
        if show_tree:
            st.caption("Cards without a comparison are at the end of a question chain." if tr("label") == "Label" else "Les cartes sans comparaison se trouvent à la fin d'une chaîne de questions.")
            dt = currentwalkthrough.clf.estimators_[currentwalkthrough.tree_idx]
            tree.plot_tree(dt)

            # Create a matplotlib figure
            fig, ax = plt.subplots(figsize=(12, 8))
            tree.plot_tree(dt, feature_names=list(currentwalkthrough.clf.feature_names_in_), class_names=['Class 1', 'Class 2'], filled=True, ax=ax)

            # Display the figure in Streamlit
            st.pyplot(fig)
        th, name, prediction = st.session_state.walkthrough.getComparison()

        if th is not None:
            th = int(th/10)
            
        question = f"Is their {name} less than or equal to {th}cm?"
        if th:
            # Questions being asked
            st.caption("Answering questions." if tr("label") == "Label" else "Répondre aux questions.")
            st.write(question)  
            left, right = st.columns(2)
            left.button("Yes" if tr("label") == "Label" else "Oui", on_click=st.session_state.walkthrough.answerCondition, args=(True,))
            right.button("No" if tr("label") == "Label" else "Non", on_click=st.session_state.walkthrough.answerCondition, args=(False,))
        else:
            # Prediction displayed
            st.caption("Predictive node reached." if tr("label") == "Label" else "Nœud prédictif atteint.")
            prediction = ["male", "female"][prediction-1]
            if tr("label") == "Label":
                st.write(f"A person with these attributes is predicted to be {prediction} by the tree. This is because {prediction} is the most common gender among those with these answers.")
            else:
                fr_prediction = "homme" if prediction == "male" else "femme"
                st.write(f"Une personne ayant ces caractéristiques est prédite comme étant {fr_prediction} par l'arbre.")

            # Show which had these answers in training
            show_answers = st.toggle("Show the training data which contributed to this prediction" if tr("label") == "Label" else "Afficher les données d'entraînement ayant contribué à cette prédiction")
            if show_answers:
                st.dataframe(st.session_state.walkthrough.get_points_in_leaf())
                st.caption(f"Notice that the majority with these answers are {prediction}." if tr("label") == "Label" else f"Remarque : la majorité des personnes ayant ces réponses sont {('hommes' if prediction == 'male' else 'femmes')}.")

            st.button("Reset question to start" if tr("label") == "Label" else "Recommencer les questions", on_click=currentwalkthrough.reset)

    with forest_tab:
        st.write("Many trees are used together to make a forest. The individual trees contribute to its prediction. Enter values below to see the predictions made by each tree." if tr("label") == "Label" else "Plusieurs arbres sont réunis pour former une forêt. Chaque arbre contribue à sa prédiction. Saisissez des valeurs ci-dessous pour voir les prédictions de chaque arbre.")
        def on_update():
            # Make prediction for each tree
            predictions = []
            for estimator in currentwalkthrough.clf.estimators_:
                prediction = estimator.predict(np.array([height, hand_length, foot_length]).reshape(1, -1))
                mf = ["male", "female"]
                prediction = mf[int(prediction)]
                predictions.append(prediction)
            dataframe = pd.DataFrame({"Tree": ["tree one", "tree two"],
                                      "Prediction" : predictions})
            st.session_state.predictions_walkthrough_dataframe = dataframe


        height_col, hand_length_col, foot_length_col = st.columns(3)
        # note: uses min and max from mw.csv
        # nice choice i was too lazy to do this
        gen_random = st.button("Choose random values" if tr("label") == "Label" else "Choisir des valeurs aléatoires")
        height, hand_length, foot_length = 1750, 200, 250
        if gen_random:
            height = int(random_features._generate_within_range(1485.3, 1888.7,True))
            hand_length = int(random_features._generate_within_range(133.7, 258.0,True))
            foot_length = int(random_features._generate_within_range(193.6, 283.1,True))

        
        with height_col:
            height = st.number_input("Height" if tr("label") == "Label" else "Taille", min_value=0, step=250, value=height)
        with hand_length_col:
            hand_length = st.number_input("Hand length" if tr("label") == "Label" else "Longueur de la main", step=50, min_value=0, value=hand_length)
        with foot_length_col:
            foot_length = st.number_input("Foot length" if tr("label") == "Label" else "Longueur du pied", step=50, min_value=0, value=foot_length)

        on_update()

        if "predictions_walkthrough_dataframe" in st.session_state:
            st.subheader("Model prediction" if tr("label") == "Label" else "Prédiction du modèle")
            st.table(st.session_state.predictions_walkthrough_dataframe)
            st.caption("The majority prediction is the one made by the forest." if tr("label") == "Label" else "La prédiction majoritaire est celle retenue par la forêt.")



    # Tree view below everything
