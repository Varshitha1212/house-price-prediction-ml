Predicting House Prices Using Machine Learning

Overview
This project builds a regression model to predict house prices (using the California Housing dataset) and provides a simple command-line workflow to train and make predictions.

What's included
- End-to-end training pipeline using scikit-learn Pipelines
- Data loading (auto-download via scikit-learn)
- Train/val/test split and evaluation (MAE, RMSE, R²)
- Model persistence to `models/`
- CLI for training and prediction
- Ready-to-run on Windows PowerShell

Quickstart (Windows PowerShell)
1) Create and activate a virtual environment and install dependencies:
```powershell
cd C:\Users\LENOVO\prediction
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements.txt
```

2) Train a model (Random Forest by default shown below):
```powershell
.\.venv\Scripts\python -m src.train --model rf
```
This will:
- Download the California Housing dataset
- Train a model with a preprocessing pipeline
- Print metrics
- Save the trained model to `models/` and metrics to `artifacts/`

3) Make predictions on a CSV file:
```powershell
# Create a sample CSV with the expected columns
@"
MedInc,HouseAge,AveRooms,AveBedrms,Population,AveOccup,Latitude,Longitude
8.3252,41.0,6.9841,1.0238,322.0,2.5556,37.88,-122.23
"@ | Out-File -Encoding ASCII sample_inputs.csv

.\.venv\Scripts\python -m src.predict --model-path models/rf_california.joblib --input-csv sample_inputs.csv --output-csv predictions.csv
```
Your predictions will be written to `predictions.csv`.

Project structure
```
prediction/
  artifacts/
  models/
  src/
    __init__.py
    data_loader.py
    model_pipeline.py
    train.py
    predict.py
  requirements.txt
  README.md
```

Models
- linear: Ridge regression
- rf: Random Forest regressor

Training options
```powershell
.\.venv\Scripts\python -m src.train \
  --model rf \
  --test-size 0.2 \
  --val-size 0.1 \
  --random-state 42 \
  --n-estimators 300 \
  --max-depth 20
```

Notes
- The dataset is numeric-only; the pipeline includes robust numeric preprocessing (imputation + scaling) and is ready to be extended with categorical transformations if you switch datasets.
- If you prefer the Ames Housing (Kaggle/OpenML) dataset, you can extend `data_loader.py` with a new loader and minor preprocessing for categorical features.


