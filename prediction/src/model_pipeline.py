from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor


@dataclass
class ModelConfig:
	model_type: str = "rf"  # "linear" or "rf"
	n_estimators: int = 300
	max_depth: Optional[int] = None
	random_state: int = 42
	alpha: float = 1.0  # for Ridge


def build_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
	numeric_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("scaler", StandardScaler()),
		]
	)
	preprocessor = ColumnTransformer(
		transformers=[
			("num", numeric_transformer, numeric_features),
		]
	)
	return preprocessor


def build_model(config: ModelConfig):
	if config.model_type == "linear":
		return Ridge(alpha=config.alpha, random_state=config.random_state)
	elif config.model_type == "rf":
		return RandomForestRegressor(
			n_estimators=config.n_estimators,
			max_depth=config.max_depth,
			random_state=config.random_state,
			n_jobs=-1,
		)
	else:
		raise ValueError(f"Unsupported model_type: {config.model_type}")


def build_pipeline(numeric_features: list[str], config: Optional[ModelConfig] = None) -> Pipeline:
	if config is None:
		config = ModelConfig()
	preprocessor = build_preprocessor(numeric_features)
	model = build_model(config)
	return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


