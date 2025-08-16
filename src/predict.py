from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Run predictions with a trained model")
	parser.add_argument("--model-path", type=str, required=True)
	parser.add_argument("--input-csv", type=str, required=True)
	parser.add_argument("--output-csv", type=str, required=True)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	model_path = Path(args.model_path)
	input_path = Path(args.input_csv)
	output_path = Path(args.output_csv)

	if not model_path.exists():
		raise FileNotFoundError(f"Model not found: {model_path}")
	if not input_path.exists():
		raise FileNotFoundError(f"Input CSV not found: {input_path}")

	model = joblib.load(model_path)
	data = pd.read_csv(input_path)
	preds = model.predict(data)
	result = data.copy()
	result["prediction"] = preds
	output_path.parent.mkdir(parents=True, exist_ok=True)
	result.to_csv(output_path, index=False)
	print(f"Predictions written to: {output_path}")


if __name__ == "__main__":
	main()


