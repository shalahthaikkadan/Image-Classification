# Image Classification (ResNet50)

Image classification project built with TensorFlow/Keras (ResNet50 transfer learning + fine-tuning) and served via a Flask REST API.

## Project Structure

- `splitdata.py` — Splits raw class folders from `data/` into `dataa/train/` and `dataa/val/` (80/20 split).
- `train.py` — Two-stage ResNet50 transfer learning and fine-tuning script; saves `model.h5` and `class_names.json`.
- `predict.py` — CLI script to run inference on a single image (defaults to `image.jpg`).
- `app.py` — Flask REST API exposing `/` and `/predict` endpoints.
- `class_names.json` — Trained class label list (`["Bike", "Car"]`).
- `image.jpg` — Sample test image.

> **Note:** Dataset folders (`data/`, `dataa/`) and trained model weights (`*.h5`, `*.pth`) are excluded via `.gitignore` due to GitHub file size limits.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare Dataset (optional if `dataa/` already exists)
Place images inside `data/<class_name>/` and run:
```bash
python splitdata.py
```

### 2. Train Model
Requires a TensorFlow-compatible GPU:
```bash
python train.py
```
This generates `model.h5` and `class_names.json`.

### 3. Predict on a Single Image
```bash
python predict.py
# or pass a custom image path:
python predict.py path/to/image.jpg
```

### 4. Run Flask API
```bash
python app.py
```
Then send a `POST` request with form-data key `image` to `http://127.0.0.1:5000/predict`.
