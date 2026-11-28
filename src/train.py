import itertools
import pandas as pd
from .evaluate import regression_metrics


def grid_search(model_cls, grid, data):
    """Fit every combination on train, pick the best by validation RMSE."""
    keys = list(grid)
    rows = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        model = model_cls(**params).fit(data["X_train"], data["y_train"])
        rmse = regression_metrics(data["y_val"], model.predict(data["X_val"]))["RMSE"]
        rows.append({**params, "val_RMSE": rmse})
    results = pd.DataFrame(rows).sort_values("val_RMSE").reset_index(drop=True)
    best = results.iloc[0].drop("val_RMSE").to_dict()
    # restore integer types lost in the DataFrame round trip
    best = {k: (int(v) if isinstance(v, float) and v.is_integer() and k != "learning_rate" else v)
            for k, v in best.items()}
    return best, results