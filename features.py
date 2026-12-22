import numpy as np, pandas as pd
from data_generator import PLATFORMS, CITIES

COLS = ["platform", "city", "hour", "rain", "traffic", "festival", "batch", "items",
        "distance_km", "traffic_x_rain", "peak"]

def build(df):
    x = df.copy()
    x["traffic_x_rain"] = x.traffic * x.rain
    x["peak"] = x.hour.isin([8, 9, 10, 12, 13, 18, 19, 20, 21]).astype(int)
    x["platform"] = pd.Categorical(x.platform, categories=list(PLATFORMS))
    x["city"] = pd.Categorical(x.city, categories=list(CITIES))
    return x[COLS]

REASONS = {"Rain": ["rain", "traffic_x_rain"], "Traffic": ["traffic"],
           "Batching": ["batch"], "Festival": ["festival"], "Rush hour": ["peak", "hour"],
           "Distance": ["distance_km"], "App type and items": ["platform", "items"], "City": ["city"]}
