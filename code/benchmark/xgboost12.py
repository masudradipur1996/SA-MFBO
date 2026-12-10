"""XGBoost hyperparameter tuning (d = 12). The fidelity is the fraction of
boosting rounds, and the charged cost equals that fraction:
    two-level:   fractions {0.10, 1.00}          10 / 100 trees
    three-level: fractions {0.10, sqrt(0.1), 1}  10 / 32 / 100 trees

fmax = 0.9754 is the best 3-fold cross-validation accuracy from an offline
500-point random search with coordinate refinement at 100 trees.

The file is named xgboost12.py so that `import xgboost` resolves to the
installed package.
"""
from __future__ import annotations
import numpy as np
import torch
from .base import Benchmark, TAG_LOW, TAG_MID, TAG_TARGET

_XGB_CACHE = {}
FRACTIONS = {TAG_LOW: 0.10, TAG_MID: 0.1 ** 0.5, TAG_TARGET: 1.0}


def _breast_cancer():
    if "d" not in _XGB_CACHE:
        from sklearn.datasets import load_breast_cancer
        from sklearn.model_selection import StratifiedKFold
        X, y = load_breast_cancer(return_X_y=True)
        _XGB_CACHE["d"] = (X, y, list(StratifiedKFold(3, shuffle=True,
                                                      random_state=0).split(X, y)))
    return _XGB_CACHE["d"]


class XGBoost12(Benchmark):
    """12 continuous XGBoost hyperparameters (log-scaled where noted):
      0 log10 learning_rate [-3,0]; 1 max_depth [1,12] (rounded);
      2 min_child_weight [0,10]; 3-6 subsample/colsample_* [0.3,1];
      7 log10 reg_alpha [-4,1]; 8 log10 reg_lambda [-4,1]; 9 gamma [0,5];
      10 max_delta_step [0,5]; 11 log10 scale_pos_weight [-1,1].
    """
    name = "XGBoost12"
    ndim = 12
    fmax = 0.9754
    noise_sd = 0.0  # deterministic given the fixed folds

    COSTS = {
        "2level": {TAG_LOW: FRACTIONS[TAG_LOW], TAG_TARGET: 1.0},
        "3level": {t: f for t, f in FRACTIONS.items()},
    }

    @property
    def bounds(self):
        lo = [-3, 1, 0, 0.3, 0.3, 0.3, 0.3, -4, -4, 0, 0, -1]
        hi = [0, 12, 10, 1.0, 1.0, 1.0, 1.0, 1, 1, 5, 5, 1]
        return torch.tensor([lo, hi], dtype=torch.double)

    def _score_one(self, row, frac):
        import xgboost as xgb
        X, y, folds = _breast_cancer()
        lo, hi = self.bounds.numpy()  # clip values that leave the box by floating-point error
        row = np.clip(row, lo, hi)
        p = row.tolist()
        n_trees = max(5, int(round(100 * frac)))
        clf = xgb.XGBClassifier(
            n_estimators=n_trees, learning_rate=10 ** p[0],
            max_depth=int(round(p[1])), min_child_weight=p[2],
            subsample=p[3], colsample_bytree=p[4], colsample_bylevel=p[5],
            colsample_bynode=p[6], reg_alpha=10 ** p[7], reg_lambda=10 ** p[8],
            gamma=p[9], max_delta_step=p[10], scale_pos_weight=10 ** p[11],
            tree_method="hist", device="cpu", n_jobs=1, verbosity=0, random_state=0)
        accs = []
        for tr, te in folds:
            clf.fit(X[tr], y[tr])
            accs.append(clf.score(X[te], y[te]))
        return float(np.mean(accs))

    def _level_value(self, x, tag):
        frac = FRACTIONS[min(FRACTIONS, key=lambda t: abs(t - float(tag)))]
        x2 = x.reshape(-1, self.ndim)
        vals = [self._score_one(x2[i].detach().cpu().numpy(), frac)
                for i in range(x2.shape[0])]
        return torch.tensor(vals, dtype=torch.double).reshape(x.shape[:-1])
