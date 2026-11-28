import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def regression_metrics(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)  # rental counts cannot be negative
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def compare_models(models, data):
    rows = []
    for m in models:
        for split in ("val", "test"):
            res = regression_metrics(data[f"y_{split}"], m.predict(data[f"X_{split}"]))
            rows.append({"model": m.name, "split": split, **res})
    return pd.DataFrame(rows).round(3)