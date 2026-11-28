import copy
import numpy as np
import torch
import torch.nn as nn
from .base_model import BaseModel


class MLPModel(BaseModel):
    """Feed-forward network: Linear -> ReLU -> Dropout blocks, trained with
    Adam on MSE. Early stopping on validation loss. Target is standardized
    during training and converted back at prediction time."""
    name = "MLP (PyTorch)"

    def __init__(self, hidden=(128, 64), lr=1e-3, weight_decay=1e-4, dropout=0.1,
                 epochs=200, batch_size=128, patience=20, seed=42):
        self.hidden, self.lr, self.weight_decay = hidden, lr, weight_decay
        self.dropout, self.epochs, self.batch_size = dropout, epochs, batch_size
        self.patience, self.seed = patience, seed
        self.train_losses, self.val_losses = [], []

    def _build(self, d):
        layers, prev = [], d
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.y_mean, self.y_std = y.mean(), y.std()
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32).unsqueeze(1)
        if X_val is not None:
            Xv = torch.tensor(X_val, dtype=torch.float32)
            yv = torch.tensor((y_val - self.y_mean) / self.y_std, dtype=torch.float32).unsqueeze(1)

        self.net = self._build(X.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        best_val, best_state, wait = float("inf"), None, 0
        self.train_losses, self.val_losses = [], []

        for epoch in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xt))
            running = 0.0
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                running += loss.item() * len(idx)
            self.train_losses.append(running / len(Xt))

            if X_val is not None:
                self.net.eval()
                with torch.no_grad():
                    val_loss = loss_fn(self.net(Xv), yv).item()
                self.val_losses.append(val_loss)
                if val_loss < best_val - 1e-5:
                    best_val, best_state, wait = val_loss, copy.deepcopy(self.net.state_dict()), 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(X, dtype=torch.float32)).numpy().ravel()
        return out * self.y_std + self.y_mean