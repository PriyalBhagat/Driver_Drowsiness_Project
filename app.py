
import os
import uuid
import joblib
import numpy as np
import tensorflow as tf

from flask import (
    Flask, render_template, request,
    redirect, url_for, session
)
from werkzeug.utils import secure_filename
from PIL import Image
from skimage.feature import hog

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

CNN_PATH = os.path.join(
    BASE_DIR, "models", "best_drowsiness_cnn.keras"
)
SVM_PATH = os.path.join(
    BASE_DIR, "models", "hog_svm_model.joblib"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# Load both trained models
print("Loading CNN model...")
cnn_model = tf.keras.models.load_model(CNN_PATH)

print("Loading HOG + SVM model...")
svm_model = joblib.load(SVM_PATH)

print("Both models loaded successfully!")


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def predict_cnn(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((96, 96))

    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    score = float(
        np.asarray(
            cnn_model.predict(image_array, verbose=0)
        ).reshape(-1)[0]
    )

    print(f"CNN output score: {score:.4f}")

    # Assumes class 0 = Active and class 1 = Fatigue
    return "Fatigue" if score >= 0.5 else "Active"


def predict_hog_svm(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize((64, 64))
    image_array = np.array(image, dtype=np.uint8)

    features = hog(
        image_array,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    prediction = svm_model.predict(features.reshape(1, -1))[0]

    print(f"HOG + SVM output: {prediction}")

    # Assumes class 0 = Active and class 1 = Fatigue
    return "Fatigue" if prediction == 1 else "Active"


def clear_results():
    session.pop("cnn_result", None)
    session.pop("svm_result", None)
    session.pop("uploaded_image", None)



@app.route("/")
def index():
    # Show results only immediately after analysis
    if session.pop("show_results", False):
        cnn_result = session.get("cnn_result")
        svm_result = session.get("svm_result")
        uploaded_image = session.get("uploaded_image")
    else:
        # Fresh visit or refresh: clear previous results
        session.pop("cnn_result", None)
        session.pop("svm_result", None)
        session.pop("uploaded_image", None)

        cnn_result = None
        svm_result = None
        uploaded_image = None

    error = session.pop("error", None)

    return render_template(
        "index.html",
        cnn_result=cnn_result,
        svm_result=svm_result,
        uploaded_image=uploaded_image,
        error=error
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        session["error"] = "Please select an image first."
        return redirect(url_for("index"))

    file = request.files["image"]

    if not file or file.filename == "":
        session["error"] = "Please select an image first."
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        session["error"] = "Please upload a JPG, JPEG, or PNG image."
        return redirect(url_for("index"))

    original_name = secure_filename(file.filename)
    extension = original_name.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{extension}"
    image_path = os.path.join(UPLOAD_FOLDER, filename)

    try:
        file.save(image_path)

        # Validate the uploaded image
        with Image.open(image_path) as image:
            image.verify()

        # Predict with both models
        cnn_result = predict_cnn(image_path)
        svm_result = predict_hog_svm(image_path)

        # Save the new results for the homepage
        session["cnn_result"] = cnn_result
        session["svm_result"] = svm_result
        session["uploaded_image"] = filename
        session["show_results"] = True
        session.pop("error", None)

        return redirect(url_for("index"))
        print("CNN prediction:", cnn_result)
        print("HOG + SVM prediction:", svm_result)

    except Exception:
        if os.path.exists(image_path):
            os.remove(image_path)

        app.logger.exception("Prediction failed")

        clear_results()
        session["error"] = (
            "Prediction failed. Check the VS Code terminal for details."
        )

    return redirect(url_for("index"))


@app.route("/new-analysis", methods=["POST"])
def new_analysis():
    # Clear results only when the user explicitly starts again
    clear_results()
    session.pop("error", None)

    return redirect(url_for("index"))


@app.errorhandler(413)
def file_too_large(error):
    session["error"] = "Image is too large. Please upload an image under 10 MB."
    return redirect(url_for("index"))


@app.route("/insights")
def insights():
    return render_template("insights.html")

if __name__ == "__main__":
    app.run(debug=True)