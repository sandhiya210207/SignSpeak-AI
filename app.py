import os
import cv2
import joblib
import numpy as np
import mediapipe as mp
import pyttsx3
import csv
import io
import zipfile
from pathlib import Path

from database import (
    get_connection,
    get_history,
    clear_history,
    delete_record,
    search_history,
    get_dashboard_stats,
    get_letter_counts,
    get_recent_predictions
)

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_file,
    jsonify
)

from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "sign_model.pkl"
ZIP_PATH = MODEL_DIR / "sign_model.zip"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Extract trained model from ZIP if PKL is missing
if not MODEL_PATH.exists():

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            "Neither sign_model.pkl nor sign_model.zip was found in model folder."
        )

    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(MODEL_DIR)

# Find the actual extracted PKL file
if not MODEL_PATH.exists():

    extracted_model = next(
        MODEL_DIR.rglob("sign_model.pkl"),
        None
    )

    if extracted_model is None:
        raise FileNotFoundError(
            "sign_model.pkl was not found after extraction."
        )

    MODEL_PATH = extracted_model

# Load trained AI model
model = joblib.load(MODEL_PATH)

# Check model feature count
if model.n_features_in_ != 126:
    raise ValueError(
        "Model must contain 126 features. Please retrain the model."
    )

# MediaPipe hand detection
mp_hands = mp.solutions.hands


def speak_text(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)
    engine.say(text)
    engine.runAndWait()


# Extract features from one or two hands
def extract_hand_features(image):

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.3
    ) as hands:

        results = hands.process(image_rgb)

    if not results.multi_hand_landmarks:
        return None

    detected_hands = results.multi_hand_landmarks

    # Sort hands from left to right
    detected_hands = sorted(
        detected_hands,
        key=lambda hand: np.mean(
            [landmark.x for landmark in hand.landmark]
        )
    )

    features = []

    # Extract landmarks from both hands
    for hand in detected_hands[:2]:

        for landmark in hand.landmark:
            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    # Fill missing hand with zeros
    while len(features) < 126:
        features.extend([0.0] * 63)

    return np.array(
        [features],
        dtype=np.float32
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/history")
def history():

    records = get_history()

    return render_template(
        "history.html",
        history=records
    )


@app.route("/search-history", methods=["GET"])
def search_recognition_history():

    search_term = request.args.get(
        "search", ""
    ).strip()

    records = search_history(search_term)

    return render_template(
        "history.html",
        history=records,
        search_term=search_term
    )


@app.route("/download-history")
def download_history():

    records = get_history()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "ID",
        "Predicted Letter",
        "Created At"
    ])

    for record in records:
        writer.writerow([
            record["id"],
            record["predicted_letter"],
            record["created_at"]
        ])

    output.seek(0)

    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="recognition_history.csv"
    )


@app.route("/dashboard")
def dashboard():

    stats = get_dashboard_stats()
    letter_counts = get_letter_counts()
    recent_predictions = get_recent_predictions()

    with open("model/accuracy.txt", "r") as file:
        model_accuracy = file.read()

    return render_template(
        "dashboard.html",
        stats=stats,
        letter_counts=letter_counts,
        model_accuracy=model_accuracy,
        recent_predictions=recent_predictions
    )


@app.route("/clear-history", methods=["POST"])
def clear_recognition_history():

    clear_history()

    return redirect(url_for("history"))


@app.route("/delete-record/<int:record_id>", methods=["POST"])
def delete_recognition_record(record_id):

    delete_record(record_id)

    return redirect(url_for("history"))


# Image upload prediction - supports one or two hands
@app.route("/upload", methods=["POST"])
def upload():

    if "sign_image" not in request.files:
        return render_template(
            "index.html",
            result="Please select an image."
        )

    file = request.files["sign_image"]

    if file.filename == "":
        return render_template(
            "index.html",
            result="Please select an image."
        )

    allowed_extensions = {"png", "jpg", "jpeg"}

    extension = file.filename.rsplit(".", 1)[-1].lower()

    if extension not in allowed_extensions:
        return render_template(
            "index.html",
            result="Please upload a JPG or PNG image."
        )

    filename = secure_filename(file.filename)

    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    file.save(image_path)

    image = cv2.imread(image_path)

    if image is None:
        return render_template(
            "index.html",
            result="Unable to read the image."
        )

    # Resize large images
    height, width = image.shape[:2]

    max_dimension = 1000

    if max(height, width) > max_dimension:

        scale = max_dimension / max(height, width)

        new_width = int(width * scale)
        new_height = int(height * scale)

        image = cv2.resize(
            image,
            (new_width, new_height)
        )

    features = extract_hand_features(image)

    if features is None:
        return render_template(
            "index.html",
            result="No hand detected. Please try another image."
        )

    prediction = model.predict(features)[0]

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO recognition_history (predicted_letter)
        VALUES (%s)
        """,
        (str(prediction),)
    )

    connection.commit()

    cursor.close()
    connection.close()

    speak_text(str(prediction))

    return render_template(
        "index.html",
        prediction=prediction
    )


# Webcam prediction - supports one or two hands
@app.route("/predict-camera", methods=["POST"])
def predict_camera():

    if "camera_image" not in request.files:
        return jsonify({
            "error": "Camera image not received."
        }), 400

    file = request.files["camera_image"]

    image_bytes = np.frombuffer(
        file.read(),
        np.uint8
    )

    image = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        return jsonify({
            "error": "Unable to read camera image."
        }), 400

    features = extract_hand_features(image)

    if features is None:
        return jsonify({
            "error": "No hand detected. Try again."
        }), 400

    prediction = model.predict(features)[0]

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO recognition_history (predicted_letter)
        VALUES (%s)
        """,
        (str(prediction),)
    )

    connection.commit()

    cursor.close()
    connection.close()

    speak_text(str(prediction))

    return jsonify({
        "prediction": str(prediction)
    })


if __name__ == "__main__":
    app.run(debug=True)
