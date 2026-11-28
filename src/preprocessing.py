import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class Preprocessor:
    CATEGORIES = {"season": [1, 2, 3, 4],
                  "weekday": list(range(7)),
                  "weathersit": [1, 2, 3, 4]}
    NUMERIC = ["temp", "atemp", "hum", "windspeed"]
    BINARY = ["yr", "holiday", "workingday"]
    TARGET = "cnt"

    def __init__(self, train_frac=0.70, val_frac=0.15):
        self.train_frac = train_frac
        self.val_frac = val_frac
        self.scaler = StandardScaler()
        self.feature_names = None
        self.splits = None

    def split(self, df):
        df = df.sort_values("instant").reset_index(drop=True)
        n = len(df)
        i_train = int(n * self.train_frac)
        i_val = int(n * (self.train_frac + self.val_frac))
        return df.iloc[:i_train], df.iloc[i_train:i_val], df.iloc[i_val:]

    def _build_features(self, df):
        X = pd.DataFrame(index=df.index)
        X["hr_sin"] = np.sin(2 * np.pi * df["hr"] / 24)
        X["hr_cos"] = np.cos(2 * np.pi * df["hr"] / 24)
        X["mnth_sin"] = np.sin(2 * np.pi * (df["mnth"] - 1) / 12)
        X["mnth_cos"] = np.cos(2 * np.pi * (df["mnth"] - 1) / 12)
        for c in self.BINARY + self.NUMERIC:
            X[c] = df[c]
        for col, levels in self.CATEGORIES.items():
            for lvl in levels[1:]:  # first level is the reference category
                X[f"{col}_{lvl}"] = (df[col] == lvl).astype(int)
        return X

    def fit_transform(self, df):
        train, val, test = self.split(df)
        self.splits = (train, val, test)
        X_tr, X_va, X_te = (self._build_features(d) for d in (train, val, test))
        self.feature_names = list(X_tr.columns)
        return {
            "X_train": self.scaler.fit_transform(X_tr),
            "X_val": self.scaler.transform(X_va),
            "X_test": self.scaler.transform(X_te),
            "y_train": train[self.TARGET].values.astype(float),
            "y_val": val[self.TARGET].values.astype(float),
            "y_test": test[self.TARGET].values.astype(float),
        }