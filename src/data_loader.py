from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.datasets import fetch_california_housing


@dataclass
class CaliforniaHousingData:
	features: pd.DataFrame
	target: pd.Series
	feature_names: list[str]
	target_name: str


def load_california_housing(as_frame: bool = True) -> CaliforniaHousingData:
	"""Load the California Housing dataset.

	Returns a dataclass with features, target, and metadata.
	"""
	dataset = fetch_california_housing(as_frame=as_frame)
	frame: pd.DataFrame = dataset.frame
	features = frame.drop(columns=["MedHouseVal"])  # type: ignore[arg-type]
	target = frame["MedHouseVal"]
	feature_names = list(features.columns)
	return CaliforniaHousingData(
		features=features,
		target=target,
		feature_names=feature_names,
		target_name="MedHouseVal",
	)


def get_feature_target_matrices() -> Tuple[pd.DataFrame, pd.Series, list[str], str]:
	data = load_california_housing(as_frame=True)
	return data.features, data.target, data.feature_names, data.target_name


