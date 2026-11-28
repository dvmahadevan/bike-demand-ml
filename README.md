# Bike Sharing Demand Prediction: Linear, Tree-Based and Neural Models

Final project for the Machine Learning course. The goal is to predict hourly bike rental counts
from weather and calendar features and compare four model families.

## Dataset
UCI Bike Sharing Dataset (Fanaee-T and Gama, 2013), hourly file `hour.csv`
(17,379 rows, Washington DC, 2011 to 2012).
Download: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
Place `hour.csv` in the `data/` folder.

## Models
1. Ridge regression (baseline), with a from-scratch gradient descent implementation checked against scikit-learn
2. Random Forest (bagging)
3. Gradient Boosting (boosting)
4. MLP in PyTorch (neural network)

## Setup and run
```
pip install -r requirements.txt
python main.py
```
`main.py` runs the full pipeline: loading, preprocessing, tuning on the validation set, training,
evaluation, and plots. Hyperparameters are in `config.yaml`. Outputs are saved to `results/`.
Runtime is a few minutes on a laptop CPU.

## Project structure
```
main.py                  runs the whole pipeline
config.yaml              hyperparameters and grids
src/data_loader.py       data loading
src/preprocessing.py     chronological split, feature engineering, scaling
src/models/              BaseModel, Ridge, tree models, MLP
src/train.py             validation grid search
src/evaluate.py          metrics (RMSE, MAE, R2) and comparison table
src/visualize.py         plots
results/                 tables and figures
```

## Method summary
Chronological 70/15/15 train/validation/test split. Hour and month use sine/cosine encoding,
categorical variables are one-hot encoded, and features are standardized using training statistics only.
`casual` and `registered` are dropped because they sum to the target.

## Results (test set, mean over 5 seeds)
| Model | RMSE | R2 |
|---|---|---|
| Ridge | 160.3 | 0.445 |
| Random Forest | 97.3 | 0.796 |
| Gradient Boosting | 80.0 | 0.862 |
| MLP (PyTorch) | 84.5 | 0.846 |

## References
Fanaee-T, H. and Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge.
Progress in Artificial Intelligence. Software: NumPy, pandas, scikit-learn, PyTorch, matplotlib, seaborn.