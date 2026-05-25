import ast
import pickle
import gzip
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "cars.csv"
PIPELINE_PATH = BASE_DIR / "pipeline.pkl.gz"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    for col in ["Unnamed: 0", "car_name"]:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    return df


def load_pipeline():
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError("pipeline.pkl not found. Train and save the pipeline first.")

    with gzip.open(PIPELINE_PATH, "rb") as f:
        return pickle.load(f)


def unique_sorted(series: pd.Series) -> list[str]:
    if series is None or series.empty:
        return []
    return sorted(series.dropna().astype(str).unique().tolist())


def get_filtered_df(frame: pd.DataFrame, brand: str, model_name: str) -> pd.DataFrame:
    filtered = frame[
        (frame["brand"].astype(str) == str(brand))
        & (frame["model"].astype(str) == str(model_name))
    ].copy()

    if filtered.empty:
        filtered = frame[frame["brand"].astype(str) == str(brand)].copy()

    if filtered.empty:
        filtered = frame.copy()

    return filtered


def num_bounds(series: pd.Series) -> tuple[float, float, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return 0.0, 0.0, 0.0
    return float(s.min()), float(s.median()), float(s.max())


def int_number_input(label: str, min_v: float, default_v: float, max_v: float, step: int = 1):
    min_i = int(round(min_v))
    default_i = int(round(default_v))
    max_i = int(round(max_v))

    if max_i < min_i:
        max_i = min_i
    if default_i < min_i:
        default_i = min_i
    if default_i > max_i:
        default_i = max_i

    return min_i, default_i, max_i


def float_number_input(label: str, min_v: float, default_v: float, max_v: float, step: float = 0.1):
    min_f = float(min_v)
    default_f = float(default_v)
    max_f = float(max_v)

    if max_f < min_f:
        max_f = min_f
    if default_f < min_f:
        default_f = min_f
    if default_f > max_f:
        default_f = max_f

    return min_f, default_f, max_f


def parse_list_like(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            return [value]
    return [str(value)]


def build_input_frame(
    brand: str,
    model_name: str,
    vehicle_age: int,
    km_driven: int,
    seller_type: str,
    fuel_type: str,
    transmission_type: str,
    mileage: float,
    engine: float,
    max_power: float,
    seats: int,
) -> pd.DataFrame:
    input_df = pd.DataFrame(
        [{
            "brand": brand,
            "model": model_name,
            "vehicle_age": vehicle_age,
            "km_driven": km_driven,
            "seller_type": seller_type,
            "fuel_type": fuel_type,
            "transmission_type": transmission_type,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats,
        }]
    )

    input_df["km_per_year"] = input_df["km_driven"] / (input_df["vehicle_age"] + 1)
    input_df["power_to_engine"] = input_df["max_power"] / input_df["engine"].replace(0, np.nan)
    input_df["power_to_engine"] = input_df["power_to_engine"].fillna(0)

    return input_df


def predict_price(pipeline, input_df: pd.DataFrame) -> float:
    pred_log = pipeline.predict(input_df)[0]
    pred_price = float(np.expm1(pred_log))
    return max(0.0, pred_price)