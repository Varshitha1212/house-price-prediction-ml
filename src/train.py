from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .data_loader import get_feature_target_matrices
from .model_pipeline import ModelConfig, build_pipeline


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train a house price prediction model")
	parser.add_argument("--model", choices=["linear", "rf"], default="rf")
	parser.add_argument("--test-size", type=float, default=0.2)
	parser.add_argument("--val-size", type=float, default=0.1)
	parser.add_argument("--random-state", type=int, default=42)
	# RandomForest params
	parser.add_argument("--n-estimators", type=int, default=300)
	parser.add_argument("--max-depth", type=int, default=None)
	# Linear params
	parser.add_argument("--alpha", type=float, default=1.0)
	parser.add_argument("--output-name", type=str, default=None, help="Optional custom model filename stem")
	return parser.parse_args()


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
	mae = float(mean_absolute_error(y_true, y_pred))
	rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
	r2 = float(r2_score(y_true, y_pred))
	return {"mae": mae, "rmse": rmse, "r2": r2}


def main() -> None:
	args = parse_args()
	X, y, feature_names, target_name = get_feature_target_matrices()

	# Split train/val/test
	X_temp, X_test, y_temp, y_test = train_test_split(
		X, y, test_size=args.test_size, random_state=args.random_state
	)
	val_size_rel = args.val_size / (1.0 - args.test_size)
	X_train, X_val, y_train, y_val = train_test_split(
		X_temp, y_temp, test_size=val_size_rel, random_state=args.random_state
	)

	config = ModelConfig(
		model_type=args.model,
		n_estimators=args.n_estimators,
		max_depth=args.max_depth,
		random_state=args.random_state,
		alpha=args.alpha,
	)
	pipe = build_pipeline(numeric_features=feature_names, config=config)
	pipe.fit(X_train, y_train)

	# Evaluate
	val_pred = pipe.predict(X_val)
	val_metrics = evaluate_regression(y_val.to_numpy(), val_pred)
	test_pred = pipe.predict(X_test)
	test_metrics = evaluate_regression(y_test.to_numpy(), test_pred)

	artifacts_dir = Path("artifacts")
	models_dir = Path("models")
	artifacts_dir.mkdir(parents=True, exist_ok=True)
	models_dir.mkdir(parents=True, exist_ok=True)

	model_stem = args.output_name or f"{args.model}_california"
	model_path = models_dir / f"{model_stem}.joblib"
	metrics_path = artifacts_dir / f"{model_stem}_metrics.json"

	joblib.dump(pipe, model_path)
	with metrics_path.open("w", encoding="utf-8") as f:
		json.dump({"val": val_metrics, "test": test_metrics}, f, indent=2)

	print("Model saved to:", model_path)
	print("Metrics saved to:", metrics_path)
	print("Validation:", val_metrics)
	print("Test:", test_metrics)


if __name__ == "__main__":
	main()


