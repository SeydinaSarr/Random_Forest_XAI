# KV5046 - Explainable Random Forest / Forêt aléatoire explicable

## English

### What this application does

This project is an interactive Streamlit prototype for learning how random forest classification works and for creating explainable models.

The application provides:

- **Homepage:** entry point for choosing a walkthrough or creating a model.
- **How it works:** lets the user inspect a decision tree and follow one prediction through the individual questions and leaf nodes. It also shows how multiple trees vote in a random forest.
- **Data loading:** loads the built-in Iris or Wine dataset, or uploads a CSV file. It displays the data and allows the user to select a training percentage and optional stratified splitting.
- **Training:** selects the label column, configures the random forest parameters, and trains a `RandomForestClassifier` using scikit-learn.
- **Testing:** runs model evaluations on the test set, including confusion matrix, accuracy, precision, recall, ROC and DET curves. It also calculates SHAP values to show feature contributions.
- **Prediction:** creates a custom set of feature values and shows every tree's vote, the overall predicted class, and the decision path used by an individual tree.

Application state such as the uploaded data, split datasets, trained model, selected features and evaluation results is kept in `st.session_state`. The pre-trained walkthrough model is loaded from `clf.pkl`, and its sample data is in `data/mini_for_walkthrough.csv`.

### Requirements

- Python 3.11
- `pip`

### Setup

From the project directory, create and activate a virtual environment:

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run the application

Make sure the virtual environment is active, then run:

```bash
python -m streamlit run index.py
```

Open the local URL printed by Streamlit in your browser, normally `http://localhost:8501`.

To stop the application, press `Ctrl+C` in the terminal.

### Basic usage

1. Open **Homepage**.
2. Choose **How a random forest works** to explore the existing model and sample data.
3. Choose **Create your own random forest** to:
   - Load a built-in dataset or upload a CSV.
   - Split the data into training and testing sets.
   - Select the label column and train the model.
   - Run evaluations and view SHAP explanations.
   - Enter or generate feature values for a prediction.

For CSV uploads, the label column should contain the class name or category to predict. Feature columns should contain compatible numeric or categorical values.

---

## Français

### Fonction de l'application

Ce projet est un prototype interactif Streamlit permettant d'apprendre le fonctionnement de la classification par forêt aléatoire et de créer des modèles explicables.

L'application comprend :

- **Accueil :** permet de choisir entre une démonstration guidée ou la création d'un modèle.
- **Fonctionnement :** permet d'examiner un arbre de décision et de suivre une prédiction à travers ses questions et ses nœuds finaux. Elle montre également comment plusieurs arbres votent dans une forêt aléatoire.
- **Chargement des données :** charge les jeux de données Iris ou Wine intégrés à scikit-learn, ou téléverse un fichier CSV. Elle affiche les données et permet de choisir le pourcentage d'entraînement ainsi qu'une séparation stratifiée.
- **Entraînement :** sélectionne la colonne cible, configure les paramètres de la forêt aléatoire et entraîne un `RandomForestClassifier` avec scikit-learn.
- **Test :** réalise des évaluations sur les données de test : matrice de confusion, précision globale, rappel, courbes ROC et DET. Elle calcule aussi les valeurs SHAP afin d'expliquer les contributions des variables.
- **Prédiction :** crée un ensemble personnalisé de valeurs et affiche le vote de chaque arbre, la classe prédite, ainsi que le chemin de décision utilisé par un arbre.

Les données téléversées, les ensembles séparés, le modèle entraîné, les variables sélectionnées et les résultats sont conservés dans `st.session_state`. Le modèle prédéfini utilisé dans la démonstration est chargé depuis `clf.pkl`, avec les données d'exemple présentes dans `data/mini_for_walkthrough.csv`.

### Prérequis

- Python 3.11
- `pip`

### Installation

Depuis le dossier du projet, créez et activez un environnement virtuel :

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
```

Installez les dépendances :

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Lancer l'application

Avec l'environnement virtuel actif, exécutez :

```bash
python -m streamlit run index.py
```

Ouvrez dans votre navigateur l'adresse locale affichée par Streamlit, généralement `http://localhost:8501`.

Pour arrêter l'application, appuyez sur `Ctrl+C` dans le terminal.

### Utilisation

1. Ouvrez **Accueil**.
2. Choisissez **How a random forest works** pour explorer le modèle prédéfini et les données d'exemple.
3. Choisissez **Create your own random forest** pour :
   - Charger un jeu de données intégré ou téléverser un fichier CSV.
   - Séparer les données en ensembles d'entraînement et de test.
   - Sélectionner la colonne cible et entraîner le modèle.
   - Exécuter les évaluations et afficher les explications SHAP.
   - Saisir ou générer des valeurs de variables pour effectuer une prédiction.

Pour un fichier CSV, la colonne cible doit contenir le nom ou la catégorie à prédire. Les autres colonnes doivent contenir des valeurs numériques ou catégorielles compatibles.