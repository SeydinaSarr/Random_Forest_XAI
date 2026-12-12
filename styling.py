# everything here is completely aesthetic
import streamlit as st

TRANSLATIONS = {
    "welcome": {"en": "Welcome to the random forest explainability prototype", "fr": "Bienvenue dans le prototype explicatif de forêt aléatoire"},
    "get_started": {"en": "Click the buttons below to get started. We recommend looking at how it works first!", "fr": "Cliquez sur les boutons ci-dessous pour commencer. Nous vous recommandons d'abord de découvrir le fonctionnement !"},
    "how_works": {"en": "How a random forest works", "fr": "Fonctionnement d'une forêt aléatoire"},
    "walkthrough": {"en": "Walkthrough and experiment on an existing model. Interpret the data as the model does to understand how it thinks.", "fr": "Démontrez et expérimentez avec un modèle existant. Interprétez les données comme le modèle pour comprendre son raisonnement."},
    "create_model": {"en": "Create your own random forest", "fr": "Créer votre propre forêt aléatoire"},
    "create_model_caption": {"en": "Upload your own data or choose a sample, then create, train and evaluate your own model.", "fr": "Téléversez vos données ou choisissez un exemple, puis créez, entraînez et évaluez votre propre modèle."},
    "homepage": {"en": "Homepage", "fr": "Accueil"},
    "data_loading": {"en": "Data Loading", "fr": "Chargement des données"},
    "training": {"en": "Training", "fr": "Entraînement"},
    "testing": {"en": "Testing", "fr": "Test"},
    "prediction": {"en": "Prediction", "fr": "Prédiction"},
    "language": {"en": "Language", "fr": "Langue"},
    "english": {"en": "English", "fr": "Anglais"},
    "french": {"en": "French", "fr": "Français"},
    "dataset_selection": {"en": "Dataset Selection", "fr": "Sélection du jeu de données"},
    "predefined": {"en": "Use a predefined dataset", "fr": "Utiliser un jeu de données prédéfini"},
    "predefined_datasets": {"en": "Predefined datasets", "fr": "Jeux de données prédéfinis"},
    "select_dataset": {"en": "~ Select a dataset ~", "fr": "~ Sélectionnez un jeu de données ~"},
    "load_dataset": {"en": "Load Dataset", "fr": "Charger le jeu de données"},
    "upload_csv": {"en": "Upload CSV Here", "fr": "Téléverser un fichier CSV ici"},
    "select_dataset_error": {"en": "Please select a dataset.", "fr": "Veuillez sélectionner un jeu de données."},
    "original_dataset": {"en": "Original Dataset", "fr": "Jeu de données original"},
    "preprocessed_dataset": {"en": "Preprocessed Dataset", "fr": "Jeu de données prétraité"},
    "training_dataset": {"en": "Training Dataset", "fr": "Jeu de données d'entraînement"},
    "testing_dataset": {"en": "Testing Dataset", "fr": "Jeu de données de test"},
    "splitting_options": {"en": "Splitting Options", "fr": "Options de séparation"},
    "training_percentage": {"en": "Percentage in training set", "fr": "Pourcentage dans l'ensemble d'entraînement"},
    "stratified": {"en": "Stratified Splitting", "fr": "Séparation stratifiée"},
    "stratified_caption": {"en": "This maintains an equal number of label classes in the training and testing split.", "fr": "Cela conserve une répartition équilibrée des classes dans les ensembles d'entraînement et de test."},
    "continue_training": {"en": "Once your data is loaded and split, continue to the training tab.", "fr": "Une fois vos données chargées et séparées, passez à l'onglet Entraînement."},
    "what_is_this": {"en": "What is this?", "fr": "Qu'est-ce que c'est ?"},
    "what_are_these": {"en": "What are these?", "fr": "Que représentent-elles ?"},
    "go_load_csv": {"en": "Go to the data loading page to load your CSV.", "fr": "Accédez à la page de chargement des données pour téléverser votre fichier CSV."},
    "go_split": {"en": "Go to the data loading page to make the training and testing sets.", "fr": "Accédez à la page de chargement des données pour créer les ensembles d'entraînement et de test."},
    "go_train": {"en": "Go to the model training page to train the model.", "fr": "Accédez à la page d'entraînement pour entraîner le modèle."},
    "number_trees": {"en": "Number of trees", "fr": "Nombre d'arbres"},
    "max_branches": {"en": "Max branches", "fr": "Profondeur maximale"},
    "max_features_split": {"en": "Max features in split", "fr": "Nombre maximal de variables par division"},
    "cap_leaf_nodes": {"en": "Cap leaf nodes", "fr": "Limiter les nœuds terminaux"},
    "max_leaf_nodes": {"en": "Max leaf nodes", "fr": "Nombre maximal de nœuds terminaux"},
    "select_label": {"en": "Select label column:", "fr": "Sélectionnez la colonne cible :"},
    "train_model": {"en": "Train model", "fr": "Entraîner le modèle"},
    "model_trained": {"en": "Model has been trained.", "fr": "Le modèle a été entraîné."},
    "continue_testing": {"en": "Once you have trained your model, continue to the testing tab.", "fr": "Une fois le modèle entraîné, passez à l'onglet Test."},
    "toggle_estimator": {"en": "Toggle Estimator View", "fr": "Afficher/Masquer les arbres"},
    "model_estimator": {"en": "Model estimator view", "fr": "Vue des estimateurs du modèle"},
    "classification_type": {"en": "Classification type", "fr": "Type de classification"},
    "run_evaluations": {"en": "Run Evaluations", "fr": "Lancer les évaluations"},
    "click_evaluations": {"en": "Click the button below to run evaluations.", "fr": "Cliquez sur le bouton ci-dessous pour lancer les évaluations."},
    "positive_label": {"en": "Positive Class Label", "fr": "Classe positive"},
    "view_roc": {"en": "View ROC Curve", "fr": "Afficher la courbe ROC"},
    "view_det": {"en": "View DET Curve", "fr": "Afficher la courbe DET"},
    "threshold": {"en": "Classification Threshold (binary only)", "fr": "Seuil de classification (binaire uniquement)"},
    "prediction_results": {"en": "Prediction Results", "fr": "Résultats de prédiction"},
    "confusion_matrix": {"en": "Confusion Matrix", "fr": "Matrice de confusion"},
    "roc_curve": {"en": "ROC Curve", "fr": "Courbe ROC"},
    "det_curve": {"en": "DET Curve", "fr": "Courbe DET"},
    "shap_summary": {"en": "SHAP Summary", "fr": "Synthèse SHAP"},
    "feature_preview": {"en": "Feature Preview", "fr": "Aperçu des variables"},
    "feature_types": {"en": "Feature types", "fr": "Types de variables"},
    "generate_features": {"en": "Generate random features", "fr": "Générer des variables aléatoires"},
    "generate_button": {"en": "Generate features", "fr": "Générer les variables"},
    "enter_features": {"en": "Enter features", "fr": "Saisir les variables"},
    "number": {"en": "Number", "fr": "Nombre"},
    "label": {"en": "Label", "fr": "Libellé"},
    "submit": {"en": "Submit", "fr": "Valider"},
    "vote_summary": {"en": "Vote Summary", "fr": "Synthèse des votes"},
    "all_votes": {"en": "All Votes", "fr": "Tous les votes"},
    "votes_per_class": {"en": "Votes Per Class", "fr": "Votes par classe"},
    "path_view": {"en": "Path View", "fr": "Vue du chemin"},
    "path_to_view": {"en": "Path to view", "fr": "Chemin à afficher"},
    "view_path": {"en": "View path", "fr": "Afficher le chemin"},
}

def get_language():
    return st.session_state.get("language", "en")

def tr(key):
    return TRANSLATIONS.get(key, {}).get(get_language(), key)

# default margin-bottom: 2em
def divider(x=2):
    st.html(f"<div style='margin-bottom: {x}em; border-style: solid; border-width: 0px 0px 1px 0px; opacity: 0.4'></div>")

# default margin-bottom: 1em
def spacing(x=1):
    st.html(f"<div style='margin-bottom: {x}em'></div>")