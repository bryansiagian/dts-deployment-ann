from base64 import b64encode
from io import BytesIO
from pathlib import Path
from threading import Lock

from ai_edge_litert.interpreter import Interpreter
from flask import Flask, render_template, request
import numpy as np
from PIL import Image, UnidentifiedImageError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

model = Interpreter(
    model_path=str(Path(__file__).with_name("model.tflite")),
    num_threads=1,
)
model.allocate_tensors()
input_index = model.get_input_details()[0]["index"]
output_index = model.get_output_details()[0]["index"]
model_lock = Lock()


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return render_template("index.html", error="Pilih gambar terlebih dahulu."), 400

    try:
        with Image.open(upload.stream, formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 12_000_000:
                return render_template("index.html", error="Resolusi maksimal 12 megapiksel."), 400
            resized = image.convert("RGB").resize((256, 256), Image.Resampling.NEAREST)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return render_template("index.html", error="Unggah gambar JPEG, PNG, atau WebP yang valid."), 400

    pixels = np.asarray(resized, dtype=np.float32)[None, ...] / 255.0
    with model_lock:
        model.set_tensor(input_index, pixels)
        model.invoke()
        score = float(model.get_tensor(output_index)[0, 0])

    prediction = "Dog (Anjing)" if score > 0.5 else "Cat (Kucing)"
    preview = BytesIO()
    resized.save(preview, format="JPEG")
    return render_template(
        "index.html",
        prediction=prediction,
        preview=b64encode(preview.getvalue()).decode("ascii"),
    )


@app.errorhandler(413)
def upload_too_large(_error):
    return render_template("index.html", error="Ukuran total unggahan maksimal 4 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
