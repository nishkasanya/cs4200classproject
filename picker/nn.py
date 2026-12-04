"""Neural-network regressor (scikit-learn MLP, one pass per epoch) with live train/val loss."""
import copy
import numpy as np
from sklearn.neural_network import MLPRegressor


def parse_layers(text):
    try:
        sizes = tuple(int(x) for x in text.replace(' ', '').split(',') if x)
    except ValueError:
        raise ValueError('Hidden layers must be comma-separated integers, e.g. 64,32')
    if not sizes or any(not 1 <= s <= 1024 for s in sizes) or len(sizes) > 6:
        raise ValueError('Use 1–6 hidden layers of 1–1024 units.')
    return sizes


class Net:
    """Targets are standardized with TRAIN statistics; losses are MSE in those units
    (1.0 = no better than always predicting the training mean)."""

    def __init__(self, layers, lr, seed=42):
        self.model = MLPRegressor(hidden_layer_sizes=layers, activation='relu', solver='adam',
                                  learning_rate_init=lr, batch_size=256, alpha=1e-4, random_state=seed)
        self.ymean = 0.0
        self.ystd = 1.0
        self.history = []
        self.best_epoch = None

    def fit(self, xtr, ytr, xva, yva, epochs, on_epoch=None, cancel=None):
        self.ymean, self.ystd = float(np.mean(ytr)), float(np.std(ytr)) or 1.0
        ytr_s, yva_s = (ytr - self.ymean) / self.ystd, (yva - self.ymean) / self.ystd
        rng = np.random.default_rng(0)
        best, best_model = np.inf, None
        for epoch in range(1, epochs + 1):
            if cancel is not None and cancel.is_set():
                break
            idx = rng.permutation(len(xtr))
            self.model.partial_fit(xtr[idx], ytr_s[idx])
            tl = float(np.mean((self.model.predict(xtr) - ytr_s) ** 2))
            vl = float(np.mean((self.model.predict(xva) - yva_s) ** 2))
            self.history.append((epoch, tl, vl))
            if vl < best:
                best, best_model, self.best_epoch = vl, copy.deepcopy(self.model), epoch
            if on_epoch:
                on_epoch(epoch, tl, vl)
        if best_model is not None:
            self.model = best_model        # keep the best-validation checkpoint
        return self

    def predict(self, x):
        return self.model.predict(x) * self.ystd + self.ymean
