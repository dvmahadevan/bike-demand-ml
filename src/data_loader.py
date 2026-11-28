from pathlib import Path
import pandas as pd


class BikeDataLoader:
    def __init__(self, path="data/hour.csv"):
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.path)
        return df