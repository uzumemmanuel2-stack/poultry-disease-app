# Poultry Disease Classifier

A prototype app for identifying diseases in poultry birds (layers and broilers) from images.

## What this project includes

- `app.py`: Streamlit-based web UI for uploading poultry images and getting a prediction.
- `train.py`: Training pipeline skeleton using PyTorch and a simple CNN.
- `model.py`: Model definition and prediction helper.
- `utils.py`: Data-loading and image preprocessing utilities.
- `requirements.txt`: Python dependencies.
- `data/README.md`: Dataset structure guidance.

## Supported classes

This scaffold uses example classes that are common for poultry disease detection. You should replace or extend them based on your dataset.

- Healthy
- Coccidiosis
- Newcastle disease
- Marek's disease
- Infectious bronchitis
- Avian influenza

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Prepare your dataset under `data/` as described in `data/README.md`.
4. Train a model:

```bash
python train.py --data-dir data --epochs 10 --batch-size 16
```

5. Run the app:

```bash
streamlit run app.py
```

## Notes

- This is a starting point. Real poultry disease classification requires high-quality labeled images and careful validation.
- Collect samples for each disease and healthy birds, with good lighting and bird-level context.
- If you want, I can also add a Flask API version or a mobile-friendly interface.
