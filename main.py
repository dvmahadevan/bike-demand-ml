import matplotlib
matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data_loader import BikeDataLoader
from src.preprocessing import Preprocessor
from src.evaluate import compare_models, regression_metrics
from src.train import grid_search
from src.visualize import pred_vs_actual, rmse_by_hour
from src.models.ridge import RidgeScratch, RidgeSklearn
from src.models.tree_models import RandomForestModel, GradientBoostingModel
from src.models.mlp import MLPModel


def clean_params(params):
    """grid_search returns NaN for max_depth=None after a DataFrame round trip."""
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in params.items()}


def seed_runs(make_model, data, n):
    rows = []
    for s in range(n):
        m = make_model(s)
        m.fit(data["X_train"], data["y_train"])
        rows.append(regression_metrics(data["y_test"], m.predict(data["X_test"])))
    return pd.DataFrame(rows)


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    Path("results").mkdir(exist_ok=True)

    # 1. data
    df = BikeDataLoader(cfg["data_path"]).load()
    prep = Preprocessor()
    data = prep.fit_transform(df)
    X_te, y_te = data["X_test"], data["y_test"]
    print("splits:", {k: v.shape for k, v in data.items() if k.startswith("X")})

    # 2. baseline: scratch vs sklearn ridge
    scratch = RidgeScratch(**cfg["ridge"]).fit(data["X_train"], data["y_train"])
    ridge = RidgeSklearn(alpha=cfg["ridge"]["alpha"]).fit(data["X_train"], data["y_train"])
    gap = np.abs(scratch.predict(X_te) - ridge.predict(X_te)).max()
    print(f"Ridge scratch vs sklearn, max prediction gap: {gap:.4f}")

    # 3. tune tree models on the validation set
    rf_best, rf_grid_results = grid_search(RandomForestModel, cfg["random_forest_grid"], data)
    gb_best, gb_grid_results = grid_search(GradientBoostingModel, cfg["gradient_boosting_grid"], data)
    rf_best, gb_best = clean_params(rf_best), clean_params(gb_best)
    print("best RF:", rf_best, "| best GB:", gb_best)
    rf_grid_results.to_csv("results/rf_grid.csv", index=False)
    gb_grid_results.to_csv("results/gb_grid.csv", index=False)

    # 4. final models
    rf = RandomForestModel(**rf_best).fit(data["X_train"], data["y_train"])
    gb = GradientBoostingModel(**gb_best).fit(data["X_train"], data["y_train"])
    mlp_cfg = dict(cfg["mlp"], hidden=tuple(cfg["mlp"]["hidden"]))
    mlp = MLPModel(**mlp_cfg).fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    models = [ridge, rf, gb, mlp]

    # 5. comparison table, bias, plots
    table = compare_models(models, data)
    table.to_csv("results/model_comparison.csv", index=False)
    print(table)
    for split in ("val", "test"):
        bias = {m.name: round(float(np.mean(np.clip(m.predict(data[f"X_{split}"]), 0, None)
                                             - data[f"y_{split}"])), 1) for m in models}
        print(f"mean error (pred - actual), {split}:", bias)

    pred_vs_actual(models, X_te, y_te, "results/pred_vs_actual.png")
    rmse_by_hour(models, X_te, y_te, prep.splits[2]["hr"].values, "results/rmse_by_hour.png")

    plt.figure(figsize=(7, 4))
    plt.plot(mlp.train_losses, label="train")
    plt.plot(mlp.val_losses, label="validation")
    plt.xlabel("epoch"); plt.ylabel("MSE (standardized target)")
    plt.title("MLP training curves"); plt.legend(); plt.tight_layout()
    plt.savefig("results/mlp_loss_curves.png", dpi=200)
    plt.close()

    # 6. seed variability
    n = cfg["n_seeds"]
    rf_s = seed_runs(lambda s: RandomForestModel(**rf_best, random_state=s), data, n)
    gb_s = seed_runs(lambda s: GradientBoostingModel(**gb_best, random_state=s), data, n)
    mlp_s = seed_runs(lambda s: _mlp(mlp_cfg, s, data), data, n)
    r = regression_metrics(y_te, ridge.predict(X_te))
    summary = pd.DataFrame({
        "model": ["Ridge", "Random Forest", "Gradient Boosting", "MLP (PyTorch)"],
        "test_RMSE_mean": [r["RMSE"], rf_s["RMSE"].mean(), gb_s["RMSE"].mean(), mlp_s["RMSE"].mean()],
        "test_RMSE_std": [0.0, rf_s["RMSE"].std(), gb_s["RMSE"].std(), mlp_s["RMSE"].std()],
        "test_R2_mean": [r["R2"], rf_s["R2"].mean(), gb_s["R2"].mean(), mlp_s["R2"].mean()],
    }).round(3)
    summary.to_csv("results/model_comparison_seeds.csv", index=False)
    print(summary)


class _mlp(MLPModel):
    """MLP that early-stops on the validation set during seed runs."""
    def __new__(cls, cfg, seed, data):
        obj = MLPModel(**dict(cfg, seed=seed))
        orig_fit = obj.fit
        obj.fit = lambda X, y: orig_fit(X, y, data["X_val"], data["y_val"])
        return obj


if __name__ == "__main__":
    main()