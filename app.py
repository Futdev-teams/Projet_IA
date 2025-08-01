


import streamlit as st
import os
import shutil
import zipfile
from PIL import Image, UnidentifiedImageError
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from io import BytesIO
import time
import json
import gc
tf.keras.backend.clear_session()
gc.collect()
import pandas as pd


# CONFIGURATION STREAMLIT

st.set_page_config(
    page_title="Classification d'Images CNN",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CONSTANTES


MODEL_DIR = "saved_models"
HISTORY_DIR = "training_history"
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
TRAIN_DIR = "data/train"
TEST_DIR = "data/test"

# Création des répertoires si nécessaire
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)


# UTILITAIRES


def initialize_session_state():
    """Initialise les variables de session."""
    defaults = {
        'model_loaded': False,
        'data_loaded': False,
        'training_done': False,
        'class_names': [],
        'current_model': None,
        'current_model_name': None,
        'history': None
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

def get_saved_models():
    """Liste les modèles déjà sauvegardés (.keras et .h5)."""
    return [f for f in os.listdir(MODEL_DIR) if f.endswith(('.keras', '.h5'))]


def get_model_history(model_name):
    """Charge l'historique d'entraînement."""
    history_file = os.path.join(HISTORY_DIR, f"{os.path.splitext(model_name)[0]}_history.json")
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            return json.load(f)
    return None

def save_model_history(model_name, history):
    """Sauvegarde l'historique d'entraînement."""
    history_file = os.path.join(HISTORY_DIR, f"{os.path.splitext(model_name)[0]}_history.json")
    with open(history_file, 'w') as f:
        json.dump(history.history, f)

def plot_training_history(history):
    """Affiche les courbes d'entraînement."""
    if not history:
        return None
    
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    
    ax[0].plot(history.get('accuracy', []), label='Train Accuracy')
    ax[0].plot(history.get('val_accuracy', []), label='Validation Accuracy')
    ax[0].set_title('Accuracy')
    ax[0].legend(loc='lower right')

    ax[1].plot(history.get('loss', []), label='Train Loss')
    ax[1].plot(history.get('val_loss', []), label='Validation Loss')
    ax[1].set_title('Loss')
    ax[1].legend(loc='upper right')

    return fig

@st.cache_resource
def load_model(model_path):
    """Charge un modèle sauvegardé."""
    try:
        return tf.keras.models.load_model(model_path)
    except Exception as e:
        st.error(f"Erreur de chargement : {str(e)}")
        return None

def safe_delete_dir(path):
    """Supprime un dossier de manière sécurisée."""
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)
        time.sleep(0.5)

def extract_zip(zip_file, dest_path):
    """Extrait un fichier ZIP dans le dossier choisi."""
    safe_delete_dir(dest_path)
    os.makedirs(dest_path, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_file, 'r') as z:
            z.extractall(dest_path)
        classes = [d for d in os.listdir(dest_path) if os.path.isdir(os.path.join(dest_path, d))]
        return len(classes) >= 2
    except Exception as e:
        st.error(f"Erreur lors de l'extraction : {str(e)}")
        return False

def validate_image(uploaded_file):
    """Charge une image de manière sécurisée."""
    try:
        img = Image.open(BytesIO(uploaded_file.read()))
        return img.convert('RGB')
    except Exception as e:
        st.error(f"Image invalide : {str(e)}")
        return None

def preprocess_image(img):
    """Prépare l'image pour la prédiction."""
    try:
        img = img.resize(IMAGE_SIZE)
        img_array = np.array(img) / 255.0
        return np.expand_dims(img_array, axis=0) if img_array.shape[-1] == 3 else None
    except Exception as e:
        st.error(f"Erreur de prétraitement : {str(e)}")
        return None

def build_cnn_model(num_classes):
    """Construit un modèle CNN."""
    model = tf.keras.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Conv2D(32, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(64, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=optimizers.Adam(0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def save_model(model, model_name, history=None):
    """Sauvegarde un modèle et son historique au format choisi."""
    if not (model_name.endswith('.keras') or model_name.endswith('.h5')):
        model_name += '.keras'  # par défaut

    model_path = os.path.join(MODEL_DIR, model_name)
    model.save(model_path)

    if history:
        save_model_history(model_name, history)

    return model_path



# INITIALISATION


initialize_session_state()


# SIDEBAR


with st.sidebar:
    st.header("Configuration")

    st.subheader("Modèle")
    saved_models = get_saved_models()
    if saved_models:
        selected_model = st.selectbox("Choisir un modèle existant :", saved_models)
        if st.button("Charger le modèle sélectionné"):
            model = load_model(os.path.join(MODEL_DIR, selected_model))
            if model:
                st.session_state.update({
                    'current_model': model,
                    'current_model_name': selected_model,
                    'model_loaded': True
                })
                st.success(f"Modèle {selected_model} chargé avec succès.")
                history = get_model_history(selected_model)
                if history:
                    fig = plot_training_history(history)
                    if fig:
                        st.pyplot(fig)
    else:
        st.info("Aucun modèle sauvegardé disponible.")

    st.subheader("Données")
    if st.button("Réinitialiser les données"):
        safe_delete_dir(TRAIN_DIR)
        safe_delete_dir(TEST_DIR)
        st.session_state.data_loaded = False
        st.rerun()

    st.subheader("Statut")
    if st.session_state.model_loaded:
        st.success(f"Modèle chargé : {st.session_state.current_model_name}")
    else:
        st.warning("Aucun modèle chargé.")
    
    if st.session_state.data_loaded:
        st.success("Données d'entraînement chargées.")
    else:
        st.warning("Données non chargées.")


# TABS PRINCIPAUX


tab1, tab2, tab3 = st.tabs([
    "Entraînement",
    "Évaluation",
    "Prédiction"
])


# TAB ENTRAINEMENT


with tab1:
    st.header("Chargement des données")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Données d'entraînement")
        train_zip = st.file_uploader("Fichier ZIP (train)", type="zip")
        if train_zip and st.button("Extraire données d'entraînement"):
            if extract_zip(train_zip, TRAIN_DIR):
                st.session_state.update({
                    'data_loaded': True,
                    'class_names': os.listdir(TRAIN_DIR)
                })
                st.success(f"Données extraites. Classes : {', '.join(st.session_state.class_names)}")

    with col2:
        st.subheader("Données de test")
        test_zip = st.file_uploader("Fichier ZIP (test)", type="zip")
        if test_zip and st.button("Extraire données de test"):
            if extract_zip(test_zip, TEST_DIR):
                st.success("Données de test extraites.")

    st.header("Entraînement du modèle")

    if st.session_state.data_loaded:
        model_name = st.text_input("Nom du modèle à sauvegarder", "mon_modele")
        
        if st.button("Lancer l'entraînement"):
            with st.spinner("Entraînement en cours..."):
                try:
                    train_datagen = ImageDataGenerator(
                        rescale=1./255,
                        validation_split=0.2,
                        rotation_range=20,
                        zoom_range=0.2,
                        horizontal_flip=True
                    )
                    train_gen = train_datagen.flow_from_directory(
                        TRAIN_DIR,
                        target_size=IMAGE_SIZE,
                        batch_size=BATCH_SIZE,
                        class_mode='categorical',
                        subset='training'
                    )
                    val_gen = train_datagen.flow_from_directory(
                        TRAIN_DIR,
                        target_size=IMAGE_SIZE,
                        batch_size=BATCH_SIZE,
                        class_mode='categorical',
                        subset='validation'
                    )
                    model = build_cnn_model(train_gen.num_classes)
                    history = model.fit(
                        train_gen,
                        validation_data=val_gen,
                        epochs = st.slider("Nombre d'épochs", 1, 100, 15),
                        verbose=1
                    )
                    model_path = save_model(model, model_name, history)
                    st.session_state.update({
                        'current_model': model,
                        'current_model_name': model_name,
                        'model_loaded': True,
                        'training_done': True,
                        'history': history.history
                    })
                    st.success(f"Modèle entraîné et sauvegardé : {model_path}")
                    fig = plot_training_history(history.history)
                    if fig:
                        st.pyplot(fig)
                except Exception as e:
                    st.error(f"Erreur durant l'entraînement : {str(e)}")
    else:
        st.warning("Veuillez charger des données avant d'entraîner un modèle.")


# TAB EVALUATION

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve

with tab2:
    st.header("Évaluation du modèle")

    TEST_DATA_DIR = os.path.join(TEST_DIR, "test")

    def is_valid_dataset_folder(folder):
        """
        Vérifie que le dossier contient au moins une classe avec une image
        """
        if not os.path.exists(folder):
            return False
        for class_dir in os.listdir(folder):
            class_path = os.path.join(folder, class_dir)
            if os.path.isdir(class_path):
                images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                if images:
                    return True
        return False

    if st.session_state.model_loaded:
        if is_valid_dataset_folder(TEST_DATA_DIR):
            if st.button("Évaluer le modèle sur les données de test"):
                with st.spinner("Évaluation en cours..."):
                    try:
                        tf.keras.backend.clear_session()
                        gc.collect()

                        test_datagen = ImageDataGenerator(rescale=1./255)

                        num_classes = st.session_state.current_model.output_shape[-1]
                        class_mode = 'binary' if num_classes == 1 else 'categorical'

                        test_gen = test_datagen.flow_from_directory(
                            TEST_DATA_DIR,
                            target_size=IMAGE_SIZE,
                            batch_size=BATCH_SIZE,
                            class_mode=class_mode,
                            shuffle=False
                        )

                        if not st.session_state.class_names:
                            st.session_state.class_names = list(test_gen.class_indices.keys())

                        # Évaluation brute
                        results = st.session_state.current_model.evaluate(test_gen, verbose=0)
                        st.success(f"Précision : {results[1]*100:.2f}% | Perte : {results[0]:.4f}")

                        # Prédictions
                        preds = st.session_state.current_model.predict(test_gen, verbose=0)

                        if class_mode == 'binary':
                            y_pred = (preds > 0.5).astype(int).flatten()
                            y_prob = preds.flatten()
                        else:
                            y_pred = np.argmax(preds, axis=1)
                            y_prob = preds

                        y_true = test_gen.classes

                        # Rapport de classification
                        report = classification_report(
                            y_true,
                            y_pred,
                            target_names=st.session_state.class_names,
                            output_dict=True
                        )
                        st.subheader("Rapport de classification")
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df.style.format({
                            "precision": "{:.2f}",
                            "recall": "{:.2f}",
                            "f1-score": "{:.2f}"
                        }))

                        # Matrice de confusion
                        cm = confusion_matrix(y_true, y_pred)
                        fig, ax = plt.subplots(figsize=(6, 4))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                                    xticklabels=st.session_state.class_names,
                                    yticklabels=st.session_state.class_names,
                                    ax=ax)
                        ax.set_xlabel("Prédictions")
                        ax.set_ylabel("Réel")
                        ax.set_title("Matrice de confusion")
                        st.pyplot(fig)

                        # Courbes ROC et Precision-Recall
                        if class_mode == 'binary':
                            fpr, tpr, thresholds = roc_curve(y_true, y_prob)
                            roc_auc = auc(fpr, tpr)

                            fig_roc, ax_roc = plt.subplots()
                            ax_roc.plot(fpr, tpr, color='darkorange',
                                        lw=2, label='AUC = %0.2f' % roc_auc)
                            ax_roc.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                            ax_roc.set_xlim([0.0, 1.0])
                            ax_roc.set_ylim([0.0, 1.05])
                            ax_roc.set_xlabel('Taux de faux positifs')
                            ax_roc.set_ylabel('Taux de vrais positifs')
                            ax_roc.set_title('Courbe ROC')
                            ax_roc.legend(loc="lower right")
                            st.pyplot(fig_roc)

                            # Courbe Precision-Recall
                            precision, recall, _ = precision_recall_curve(y_true, y_prob)
                            fig_pr, ax_pr = plt.subplots()
                            ax_pr.plot(recall, precision, lw=2, color='purple')
                            ax_pr.set_xlabel('Recall')
                            ax_pr.set_ylabel('Precision')
                            ax_pr.set_title('Courbe Precision-Recall')
                            st.pyplot(fig_pr)

                        else:
                            st.info("Courbes ROC et PR non générées pour le multi-classe (one-vs-all non implémenté).")

                        # Tableau des prédictions
                        df_preds = pd.DataFrame({
                            "Fichier": test_gen.filenames,
                            "Vrai label": [st.session_state.class_names[idx] for idx in y_true],
                            "Prédiction": [st.session_state.class_names[idx] for idx in y_pred]
                        })
                        st.subheader("Prédictions détaillées")
                        st.dataframe(df_preds)

                    except Exception as e:
                        st.error(f"Erreur durant l'évaluation : {str(e)}")
        else:
            st.warning("Le dossier 'data/test/test/' ne contient pas de classes valides avec des images.")
    else:
        st.warning("Veuillez charger ou entraîner un modèle.")


# TAB PREDICTION

with tab3:
    st.header("Prédiction sur une image")

    choix_source = st.radio(
        "Choisissez votre source d'image :",
        ["Uploader une image", "Utiliser la caméra"]
    )

    img_bytes = None

    if choix_source == "Uploader une image":
        uploaded_file = st.file_uploader("Uploader une image", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            img_bytes = uploaded_file.read()

    elif choix_source == "Utiliser la caméra":
        camera_file = st.camera_input("Prendre une photo")
        if camera_file:
            img_bytes = camera_file.getvalue()

    if img_bytes:
        try:
            img = Image.open(BytesIO(img_bytes)).convert("RGB")
            st.image(img, caption="Image sélectionnée", width=300)

            if st.session_state.model_loaded:
                if st.button("Prédire l'image"):
                    img_array = preprocess_image(img)
                    if img_array is not None:
                        try:
                            preds = st.session_state.current_model.predict(img_array)[0]
                            pred_index = np.argmax(preds)
                            confidence = preds[pred_index]

                            seuil = 0.50

                            if confidence < seuil:
                                st.warning("Je ne reconnais pas cet objet (confiance trop faible).")
                            else:
                                if st.session_state.class_names and len(st.session_state.class_names) > pred_index:
                                    class_name = st.session_state.class_names[pred_index]
                                else:
                                    class_name = f"Classe {pred_index}"

                                st.success(f"Prédiction : {class_name} ({confidence*100:.2f}%)")

                            # Bar chart des probabilités
                            st.subheader("Probabilités par classe")
                            if st.session_state.class_names:
                                prob_df = pd.DataFrame({
                                    "Classe": st.session_state.class_names,
                                    "Probabilité": preds
                                }).sort_values("Probabilité", ascending=False)

                                st.bar_chart(prob_df.set_index("Classe"))
                            else:
                                prob_df = pd.DataFrame({
                                    "Classe": [f"Classe {i}" for i in range(len(preds))],
                                    "Probabilité": preds
                                }).sort_values("Probabilité", ascending=False)

                                st.bar_chart(prob_df.set_index("Classe"))

                        except Exception as e:
                            st.error(f"Erreur durant la prédiction : {str(e)}")
            else:
                st.warning("Veuillez charger ou entraîner un modèle avant de prédire.")

        except Exception as e:
            st.error(f"Image invalide : {str(e)}")
