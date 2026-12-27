import os
import numpy as np
import joblib
import tensorflow as tf

# Model directory
MODEL_DIR = "models"

# Load trained models
autoencoder = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "autoencoder.keras")
)

xgb_model = joblib.load(
    os.path.join(MODEL_DIR, "xgboost_model.pkl")
)

scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)

threshold = joblib.load(
    os.path.join(MODEL_DIR, "anomaly_threshold.pkl")
)

feature_columns = joblib.load(
    os.path.join(MODEL_DIR, "feature_columns.pkl")
)

# Attack class mapping
CLASS_NAMES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack - Brute Force",
    "Web Attack - SQL Injection",
    "Web Attack - XSS"
]


def detect_intrusion(data):

    # Ensure correct feature order
    data = data[feature_columns]

    # XGBoost prediction (raw features)
    xgb_prediction = int(xgb_model.predict(data)[0])

    # Autoencoder prediction (scaled features)
    scaled_data = scaler.transform(data)

    reconstructed = autoencoder.predict(
        scaled_data,
        verbose=0
    )

    reconstruction_error = float(
        np.mean(np.square(scaled_data - reconstructed))
    )

    anomaly_detected = reconstruction_error > threshold

    # Hybrid decision
    if xgb_prediction != 0:

        final_status = "KNOWN ATTACK"
        attack_type = CLASS_NAMES[xgb_prediction]

    elif anomaly_detected:

        final_status = "UNKNOWN / SUSPICIOUS"
        attack_type = "Potential Unknown Attack"

    else:

        final_status = "BENIGN"
        attack_type = "Normal Traffic"

    return {
        "xgboost_prediction": CLASS_NAMES[xgb_prediction],
        "anomaly_score": reconstruction_error,
        "anomaly_detected": bool(anomaly_detected),
        "final_status": final_status,
        "attack_type": attack_type
    }