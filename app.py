import os
from flask import Flask, request, render_template, jsonify
import tensorflow.keras.models
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np

app = Flask(__name__)
MODEL_PATH = "plant_disease_vgg16_final.h5"
IMG_SIZE = (224, 224)

try:
    model = tensorflow.keras.models.load_model(MODEL_PATH)
except Exception as ex:
    model = None
    print(f"Warning: Unable to load model from {MODEL_PATH}: {ex}")

CLASS_INDICES = {
    "Apple___Black_rot": 0,
    "Apple___Cedar_apple_rust": 1,
    # Add all other classes from your dataset mapping
}
INV_CLASS = {v: k for k, v in CLASS_INDICES.items()}

@app.route("/")
def index():
    return render_template("index.html")


def preprocess_image(image_path):
    img = load_img(image_path, target_size=IMG_SIZE)
    x = img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    return x


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    os.makedirs("tmp", exist_ok=True)
    tmp_path = os.path.join("tmp", file.filename)
    file.save(tmp_path)

    img_tensor = preprocess_image(tmp_path)
    preds = model.predict(img_tensor)[0]
    idx = int(np.argmax(preds))
    confidence = float(np.max(preds))
    label = INV_CLASS.get(idx, "Unknown")
    os.remove(tmp_path)

    pesticide_recommendations = {
        "Apple___Black_rot": "Apply copper fungicide and remove infected leaves promptly.",
        "Apple___Cedar_apple_rust": "Use sulfur sprays and avoid overhead watering.",
    }
    recommendation = pesticide_recommendations.get(label, "Use integrated pest management best practices.")

    return jsonify({
        "label": label,
        "confidence": round(confidence, 4),
        "recommendation": recommendation,
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
