# Classification d'Images avec CNN et Streamlit

Ce projet propose une application Streamlit permettant de classer des images à l’aide d’un réseau de neurones convolutif (CNN) construit avec TensorFlow/Keras. L’application offre une interface intuitive pour l’entraînement, l’évaluation et la prédiction à partir d’un modèle de classification d’images.

## Fonctionnalités

- Chargement des jeux de données d’entraînement et de test à partir de fichiers ZIP.
- Construction et entraînement d’un modèle CNN.
- Sauvegarde et chargement des modèles aux formats `.keras` et `.h5`.
- Affichage de l’historique d’entraînement (précision, perte).
- Évaluation complète du modèle :
  - Matrice de confusion
  - Rapport de classification
  - Courbes ROC et Precision-Recall (pour les cas binaires)
- Prédiction sur une image individuelle (upload ou caméra).
- Visualisation des probabilités par classe.

## Structure du projet

├── app.py # Code principal de l'application Streamlit
├── saved_models/ # Dossier de sauvegarde des modèles (.keras ou .h5)
├── training_history/ # Historique des entraînements au format JSON
├── data/
│ ├── train/ # Données d'entraînement extraites
│ └── test/ # Données de test extraites


## Pré-requis

Ce projet nécessite Python 3.7+ et les bibliothèques suivantes :

- streamlit  
- tensorflow  
- numpy  
- pandas  
- pillow  
- matplotlib  
- seaborn  
- scikit-learn

L’installation des dépendances peut se faire avec pip :
pip install streamlit tensorflow numpy pandas pillow matplotlib seaborn scikit-learn

## Démarrage

1. Placer votre projet dans un dossier dédié.
2. Créez un environnement virtuel (recommandé).
3. Installer les dépendances.
4. Lancer l’application :
streamlit run app.py



L’interface s’ouvrira automatiquement dans votre navigateur à l’adresse `http://localhost:8501`.

## Format attendu des données

Les fichiers ZIP fournis à l’application doivent respecter la structure suivante :

train.zip
├── classe_1/
│ ├── image1.jpg
│ └── image2.jpg
├── classe_2/
│ ├── image1.jpg
│ └── image2.jpg

markdown
Copier le code

Chaque dossier représente une classe, et contient les images correspondantes.

## Sauvegarde et chargement de modèles

Les modèles sont sauvegardés dans le dossier `saved_models/` au format `.keras` ou `.h5`. L’utilisateur peut :

- Entraîner un nouveau modèle et le sauvegarder.
- Charger un modèle existant depuis la barre latérale.
- Utiliser un modèle `.h5` importé manuellement dans le dossier `saved_models`.

## Évaluation

Une fois le modèle entraîné ou chargé, l’évaluation peut être lancée sur les données de test. Elle inclut :

- La précision globale et la perte.
- Le rapport complet (précision, rappel, f1-score) par classe.
- Une matrice de confusion.
- Les courbes ROC et Precision-Recall si le problème est binaire.
- Un tableau des prédictions détaillées.

## Prédiction individuelle

L’utilisateur peut charger une image (ou utiliser la caméra) et obtenir :

- Le nom de la classe prédite.
- Le pourcentage de confiance.
- Un graphique montrant les probabilités pour chaque classe.

## Auteurs et crédits

Développé par le groupe 4.  
Contact : elmaniora1234@gmail.com

