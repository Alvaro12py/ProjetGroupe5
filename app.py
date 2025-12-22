# app_streamlit.py
import streamlit as st
import numpy as np
import librosa
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# 1. Titre et description
# -----------------------
st.set_page_config(page_title="Projet SER Groupe 5", layout="wide")
st.title("Projet de reconnaissance des émotions (Groupe 5)")
st.write("""
Application de reconnaissance d'émotions à partir de fichiers audio.
Le modèle utilisé est un CNN + LSTM entraîné sur RAVDESS, TESS et SAVEE.
""")

# -----------------------
# 2. Charger le modèle et artefacts
# -----------------------
@st.cache_resource
def load_artifacts():
    model = load_model("cnn_lstm_ser.h5")
    scaler = joblib.load("scaler_mfcc_deltas.pkl")
    le = joblib.load("label_encoder.pkl")
    # Config par défaut si ser_config.json absent
    cfg = {"sr": 16000, "n_mfcc": 40, "max_len": 200}
    return model, scaler, le, cfg

model, scaler, le, cfg = load_artifacts()
observed_emotions = le.classes_

SR = cfg["sr"]
N_MFCC = cfg["n_mfcc"]
MAX_LEN = cfg["max_len"]

# -----------------------
# 3. Fonctions MFCC + padding
# -----------------------
def compute_mfcc_deltas(y, sr=SR, n_mfcc=N_MFCC):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    stacked = np.vstack([mfcc, delta, delta2])
    return stacked

def pad_or_truncate(arr, max_len=MAX_LEN):
    n_feats, T = arr.shape
    if T >= max_len:
        return arr[:, :max_len]
    else:
        pad_width = max_len - T
        return np.hstack([arr, np.zeros((n_feats, pad_width), dtype=arr.dtype)])

# -----------------------
# 4. Téléversement audio
# -----------------------
st.header("Testez votre audio")
uploaded_file = st.file_uploader("Choisir un fichier WAV", type="wav")

if uploaded_file:
    y, sr = librosa.load(uploaded_file, sr=SR)
    stacked = compute_mfcc_deltas(y, sr=sr)
    stacked_p = pad_or_truncate(stacked, MAX_LEN)
    X_input = stacked_p.T  # (timesteps, features)

    # Normalisation avec scaler
    X_input_scaled = scaler.transform(X_input).reshape(1, X_input.shape[0], X_input.shape[1])

    # Prédiction
    pred_probs = model.predict(X_input_scaled)
    pred_class = np.argmax(pred_probs, axis=1)[0]
    pred_emotion = le.inverse_transform([pred_class])[0]

    st.success(f"Émotion prédite : **{pred_emotion}**")

    # Afficher les probabilités par classe
    probs = pred_probs.flatten()
    st.subheader("Probabilités par classe")
    st.table({cls: float(prob) for cls, prob in zip(observed_emotions, probs)})

    st.bar_chart(probs, use_container_width=True)
else:
    st.info("Veuillez téléverser un fichier audio pour tester la prédiction.")

# -----------------------
# 5. Performances du modèle (jeu de test)
# -----------------------
st.header("Performances du modèle")
st.write("Classification report et matrice de confusion sur le jeu de test :")

@st.cache_data
def load_test_data():
    X_test = np.load("X_test_scaled.npy")
    y_test_enc = np.load("y_test_enc.npy")
    return X_test, y_test_enc

try:
    X_test_scaled, y_test_enc = load_test_data()
    y_pred_probs = model.predict(X_test_scaled)
    y_pred = np.argmax(y_pred_probs, axis=1)

    report = classification_report(y_test_enc, y_pred, target_names=observed_emotions, output_dict=True)
    st.subheader("Classification Report")
    st.json(report)

    cm = confusion_matrix(y_test_enc, y_pred)
    fig, ax = plt.subplots(figsize=(7,6))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=observed_emotions,
                yticklabels=observed_emotions,
                cmap='Blues', ax=ax)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    st.pyplot(fig)
except Exception:
    st.warning("Jeu de test non trouvé ou non disponible. Seul le test en direct est possible.")

# -----------------------
# 6. Procédure étape par étape
# -----------------------
st.header("Procédure de reconnaissance")
st.write("""
1. Chargement du fichier audio.
2. Extraction des MFCC + deltas.
3. Padding ou tronquage pour uniformiser les séquences.
4. Standardisation avec le scaler pré-entrainé.
5. Prédiction avec le modèle CNN+LSTM.
6. Affichage de l'émotion prédite et probabilités.
""")
st.markdown("---")
st.write("© Groupe 5 - Projet de reconnaissance des émotions")