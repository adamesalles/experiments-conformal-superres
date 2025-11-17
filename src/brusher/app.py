# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# Flask web application for manual mask annotation and visualization

from flask import Flask, render_template, request, send_from_directory, jsonify
import os

app = Flask(__name__)
file_directory = os.path.dirname(os.path.abspath(__file__))

DATASET = "LIU4K_v2_train"
SUBDATASET = "Street"
ORIGINAL_DIR = os.path.join(file_directory, f"../datasets/{DATASET}/{SUBDATASET}")
GENERATED_DIR = os.path.join(
    file_directory, f"../output/{DATASET}/{SUBDATASET}/output_0"
)

MASK_DIR = os.path.join(file_directory, f"../masks/{DATASET}/{SUBDATASET}")


# Utility to find image pairs
def get_image_pairs():
    original_dir = ORIGINAL_DIR
    generated_dir = GENERATED_DIR
    pairs = []
    for root, _, files in os.walk(original_dir):
        for file in files:
            if file.endswith(".png"):
                rel_path = os.path.relpath(root, original_dir)
                original_path = os.path.join(rel_path, file)
                generated_path = os.path.join(rel_path, file)
                if os.path.exists(os.path.join(generated_dir, generated_path)):
                    pairs.append(original_path)
    return pairs


# Serve the main page
@app.route("/")
def index():
    return render_template("index.html")


# Serve images
@app.route("/original/<path:subpath>")
def serve_original(subpath):
    return send_from_directory(ORIGINAL_DIR, subpath)


@app.route("/generated/<path:subpath>")
def serve_generated(subpath):
    return send_from_directory(GENERATED_DIR, subpath)


# Get image pairs
image_pairs = get_image_pairs()


@app.route("/get-next-pair", methods=["POST"])
def get_next_pair():
    current_index = request.json.get("current_index", -1)
    next_index = current_index + 1
    if next_index < len(image_pairs):
        next_pair = {
            "index": next_index,
            "original": image_pairs[next_index],
            "generated": image_pairs[next_index],
        }
        return jsonify(next_pair)
    return jsonify({"status": "finished"})


# Save mask and return next pair
@app.route("/save-mask/<path:subpath>", methods=["POST"])
def save_mask(subpath):
    data = request.files["mask"]
    mask_path = os.path.join(MASK_DIR, subpath)
    os.makedirs(os.path.dirname(mask_path), exist_ok=True)
    with open(mask_path, "wb") as f:
        f.write(data.read())
    # Get next pair
    current_index = int(request.args.get("current_index", -1))
    next_index = current_index + 1
    if next_index < len(image_pairs):
        next_pair = {
            "index": next_index,
            "original": image_pairs[next_index],
            "generated": image_pairs[next_index],
        }
        return jsonify(next_pair)
    return jsonify({"status": "finished"})


if __name__ == "__main__":
    app.run(debug=True)
