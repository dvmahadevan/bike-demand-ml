import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def pred_vs_actual(models, X, y, path):
    fig, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 4),
                             sharex=True, sharey=True)
    for ax, m in zip(axes, models):
        p = np.clip(m.predict(X), 0, None)
        ax.scatter(y, p, s=4, alpha=0.3)
        lim = [0, max(y.max(), p.max())]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(m.name)
        ax.set_xlabel("actual")
    axes[0].set_ylabel("predicted")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.show()


def rmse_by_hour(models, X, y, hours, path):
    plt.figure(figsize=(8, 4.5))
    for m in models:
        p = np.clip(m.predict(X), 0, None)
        err = pd.Series((p - y) ** 2).groupby(hours).mean() ** 0.5
        plt.plot(err.index, err.values, marker="o", label=m.name)
    plt.xlabel("hour of day")
    plt.ylabel("test RMSE")
    plt.title("Test error by hour of day")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.show()