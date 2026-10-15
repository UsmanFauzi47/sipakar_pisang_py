from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image
import json
import os

app = Flask(__name__)

# ── Config ────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'sipakar-model-v3-finetuned.keras')
CLASS_PATH = os.path.join(os.path.dirname(__file__), 'sipakar-class-indices-v3.json')
IMG_SIZE = 224

NOT_BANANA_THRESHOLD = 0.5
SYMPTOM_THRESHOLD = 0.15

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, 'r') as f:
    class_indices = json.load(f)

# Mapping folder name ke disease code
FOLDER_TO_DISEASE = {
    'bacterial-wilt':  'P4',
    'black-sigatoka':  'P1',
    'fusarium-wilt':   'P3',
    'healthy-leaf':    'P5',
    'insect-pest':     'P7',
    'yellow-sigatoka': 'P2',
}

# UPDATED: Sinkron dengan Knowledge Base (semua gejala CF > 0.2)
DISEASE_TO_SYMPTOMS = {
    'P1': ['G1', 'G2', 'G3', 'G7'],   # Black Sigatoka (4 gejala)
    'P2': ['G1', 'G3', 'G4', 'G7'],   # Yellow Sigatoka (4 gejala)
    'P3': ['G4', 'G5', 'G6'],          # Fusarium Wilt (3 gejala)
    'P4': ['G4', 'G5', 'G6'],          # Bacterial Wilt (3 gejala)
    'P5': ['G8'],                       # Healthy Leaf (1 gejala)
    'P7': ['G6', 'G9', 'G10'],          # Insect Pest (3 gejala)
}

print("Model loaded! Siap menerima request.")
print(f"Classes: {class_indices}")


def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'message': 'SiPakar Python API v3 running',
        'model': 'EfficientNetB0 fine-tuned v3',
        'classes': list(class_indices.values()),
    })


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file      = request.files['image']
    filename  = 'temp_' + file.filename
    temp_path = os.path.join('temp', filename)

    os.makedirs('temp', exist_ok=True)
    file.save(temp_path)

    try:
        img_array   = preprocess_image(temp_path)
        predictions = model.predict(img_array, verbose=0)[0]

        # Mapping index ke folder name
        ml_raw = {}
        for idx, prob in enumerate(predictions):
            folder_name = class_indices[str(idx)]
            ml_raw[folder_name] = float(round(prob, 4))

        # Mapping folder name ke disease code (tanpa not_banana)
        ml_probabilities = {}
        for folder, prob in ml_raw.items():
            if folder in FOLDER_TO_DISEASE:
                disease_code = FOLDER_TO_DISEASE[folder]
                ml_probabilities[disease_code] = prob

        # Top prediction
        top_folder = max(ml_raw, key=ml_raw.get)
        top_prob   = ml_raw[top_folder]

        # ── Handle not_banana ──────────────────────
        if top_folder == 'not_banana' and top_prob >= NOT_BANANA_THRESHOLD:
            return jsonify({
                'success':          False,
                'rejected':         True,
                'reason':           'not_banana',
                'message':          'Gambar terdeteksi bukan daun pisang.',
                'ml_probabilities': ml_probabilities,
                'top_detected':     top_folder,
                'top_confidence':   top_prob,
            }), 200

        top_disease = FOLDER_TO_DISEASE.get(top_folder)

        # ── Detect gejala dari SEMUA penyakit yang prob > threshold ──
        symptoms   = {f'G{i}': False for i in range(1, 11)}
        confidence = {f'G{i}': 0.0 for i in range(1, 11)}

        for disease_code, prob in ml_probabilities.items():
            if prob >= SYMPTOM_THRESHOLD and disease_code in DISEASE_TO_SYMPTOMS:
                for symptom_code in DISEASE_TO_SYMPTOMS[disease_code]:
                    symptoms[symptom_code] = True
                    if prob > confidence[symptom_code]:
                        confidence[symptom_code] = round(prob, 4)

        detected = [k for k, v in symptoms.items() if v]

        return jsonify({
            'success':          True,
            'rejected':         False,
            'top_disease':      top_disease,
            'top_confidence':   top_prob,
            'ml_probabilities': ml_probabilities,
            'symptoms':         symptoms,
            'confidence':       confidence,
            'detected':         detected,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == '__main__':
    app.run(debug=True, port=5000)