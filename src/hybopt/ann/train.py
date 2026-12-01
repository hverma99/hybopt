"""
Train dense ReLU/tanh regression networks with PyTorch.
"""

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from hybopt.ann.checks import positive_int
from hybopt.ann.data import DataModule


@dataclass
class TrainSettings:
    lr: float = 3e-3
    batch_size: int = 64
    epochs: int = 1000
    patience: int = 100

    def __post_init__(self):
        lr_ok = isinstance(self.lr, (int, float)) and not isinstance(self.lr, bool)
        if not lr_ok or not np.isfinite(self.lr) or self.lr < 0:
            raise ValueError(f"lr must be a non-negative number, got {self.lr!r}")
        self.batch_size = positive_int(self.batch_size, "batch_size")
        self.epochs = positive_int(self.epochs, "epochs")
        self.patience = positive_int(self.patience, "patience")


def evaluate(model: nn.Module, loader: torch.utils.data.DataLoader, loss_fn) -> float:
    """
    Average loss of ``model`` over all batches of ``loader``.
    """
    model.eval()

    total, n = 0.0, 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            total += loss_fn(model(x_batch), y_batch).item() * len(x_batch)
            n += len(x_batch)

    return total / n


def train_network(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    settings: TrainSettings,
) -> list[dict]:
    """
    Train ``model`` with Adam on MSE, with early stopping on the validation loss.

    Parameters
    ----------
    model : torch.nn.Module
        The ANN, trained in place.
    train_loader, val_loader : torch.utils.data.DataLoader
        Training and validation batches.
    settings : TrainSettings
        Learning rate, batch size, epochs and patience.

    Returns
    -------
    history : list of dict
        Per epoch: {"epoch", "train_mse", "val_mse"} on normalized outputs.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.lr)
    loss_fn = nn.MSELoss()

    best_val, best_epoch = np.inf, 0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(1, settings.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x_batch)
            n += len(x_batch)

        val_loss = evaluate(model, val_loader, loss_fn)
        history.append({"epoch": epoch, "train_mse": total / n, "val_mse": val_loss})

        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= settings.patience:
            break

    model.load_state_dict(best_state)

    return history


def error_metrics(raw_model: nn.Module, dm: DataModule) -> dict:
    """
    Errors of ``raw_model`` on each split, in raw output units.

    ``raw_model`` must be the float64 model from ``fold_normalization``; the trained (float32,
    normalized) model is rejected with a dtype error instead of giving errors in the wrong units.

    Returns
    -------
    dict
        ``{split: {"rmse", "max_abs_err", "rel_rmse", "per_output": {name: {"rmse", ...}}}}``.
        rel_rmse is the RMSE divided by the std of y on that split. The combined values pool all
        outputs (rel_rmse as the root mean square over outputs); with one output they equal the
        per-output values.
    """
    metrics = {}
    for name in ("train", "val", "test"):
        x, y = dm.x[dm.idx[name]], dm.y[dm.idx[name]]
        with torch.no_grad():
            y_pred = raw_model(torch.tensor(x, dtype=torch.float64)).numpy()
        err = y_pred - y

        rmse = np.sqrt(np.mean(err**2, axis=0))
        max_abs_err = np.max(np.abs(err), axis=0)
        std = np.std(y, axis=0)
        rel_rmse = np.divide(rmse, std, out=np.full_like(rmse, np.nan), where=std > 0)

        metrics[name] = {
            "rmse": float(np.sqrt(np.mean(err**2))),
            "max_abs_err": float(max_abs_err.max()),
            "rel_rmse": float(np.sqrt(np.mean(rel_rmse**2))),
            "per_output": {
                output: {
                    "rmse": float(rmse[k]),
                    "max_abs_err": float(max_abs_err[k]),
                    "rel_rmse": float(rel_rmse[k]),
                }
                for k, output in enumerate(dm.output_names)
            },
        }
    return metrics
