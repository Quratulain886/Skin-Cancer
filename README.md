# Skin Cancer Image Classification (Educational Demo)

## Files
- `skin_cancer.py`: Streamlit application.
- `requirements.txt`: Python dependencies.
- `class_names.json`: Output class order used by the notebook.
- `skin_cancer_model.keras`: **You must download this trained model from Kaggle and add it here.**

## Run locally
1. Download `skin_cancer_model.keras` from Kaggle's `/kaggle/working/` output.
2. Put it in this same folder.
3. Install dependencies: `pip install -r requirements.txt`
4. Start the app: `streamlit run skin_cancer.py`

## Model format note
The supplied notebook builds and saves a TensorFlow/Keras EfficientNetB0 model as
`skin_cancer_model.keras`. It does not train a PyTorch/YOLO model. Therefore,
`best.pt` is not a valid model file for this project and must not be created by
renaming the `.keras` file. The Streamlit app above loads the `.keras` file.

## Important evaluation limitation
The notebook's recorded validation report shows zero support for several classes,
so its evaluation pipeline/class-label handling needs to be checked before
presenting its metrics as reliable. The app is an educational demo, not a
medical diagnostic tool.
