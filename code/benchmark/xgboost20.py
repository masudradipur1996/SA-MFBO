"""XGBoost hyperparameter tuning (d = 20) on the scikit-learn digits dataset
(1797 x 64, 10 classes).

A resource fraction f controls both the training-data subset and the
number of boosting rounds (400 * f), so compute scales as f^2 and the
charged cost is f^2:
    two-level:   f = {sqrt(0.1), 1.0}          costs {0.1, 1.0}
    three-level: f = {sqrt(0.1), 0.1^0.25, 1}  costs {0.1, sqrt(0.1), 1.0}

fmax = 1.0 is the accuracy upper bound, so the logged regret equals
1 - cross-validation accuracy.

Search space (log10-scaled where noted):
   0 lr [-3,0]; 1 max_depth [1,14]; 2 min_child_weight [0,20];
   3-6 subsample/colsample_* [0.3,1]; 7 reg_alpha [-5,2]; 8 reg_lambda
   [-5,2]; 9 gamma [0,10]; 10 max_delta_step [0,10]; 11 max_leaves [0,64];
   12 log2 max_bin [5,10]; 13 booster dart/gbtree (>=0.5); 14 grow_policy
   lossguide/depthwise (>=0.5); 15 rate_drop [0,0.6]; 16 skip_drop [0,0.6];
   17 one_drop (>=0.5); 18 normalize_type forest/tree (>=0.5);
   19 logit base_score [-1,1].
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
from .base import Benchmark, TAG_LOW, TAG_MID, TAG_TARGET

FRACTIONS = {TAG_LOW: 0.1 ** 0.5, TAG_MID: 0.1 ** 0.25, TAG_TARGET: 1.0}


@lru_cache(maxsize=1)
def _digits_folds():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import StratifiedKFold
    X, y = load_digits(return_X_y=True)
    cv = StratifiedKFold(3, shuffle=True, random_state=12345)
    folds = []
    for fold_id, (tr, te) in enumerate(cv.split(X, y)):
        rng = np.random.default_rng(8801 + fold_id)
        order = tr.copy()
        rng.shuffle(order)  # fixed order, so that a fraction f is a nested subset
        folds.append((order, te))
    return X.astype(np.float32), y.astype(np.int64), folds


class XGBoost20(Benchmark):
    name = "XGBoost20"
    ndim = 20
    fmax = 1.0  # accuracy upper bound: regret = 1 - cross-validation accuracy
    noise_sd = 0.0  # deterministic given the fixed folds and subsets

    COSTS = {
        "2level": {TAG_LOW: FRACTIONS[TAG_LOW] ** 2, TAG_TARGET: 1.0},
        "3level": {t: f ** 2 for t, f in FRACTIONS.items()},
    }

    @property
    def bounds(self):
        lo = [-3, 1, 0, .3, .3, .3, .3, -5, -5, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, -1]
        hi = [0, 14, 20, 1.0, 1.0, 1.0, 1.0, 2, 2, 10, 10, 64, 10, 1, 1, .6, .6, 1, 1, 1]
        return torch.tensor([lo, hi], dtype=torch.double)

    def _score_one(self, row: np.ndarray, frac: float) -> float:
        import xgboost as xgb
        X, y, folds = _digits_folds()
        lo, hi = self.bounds.numpy()  # clip values that leave the box by floating-point error
        row = np.clip(row, lo, hi)
        p = row.tolist()
        n_estimators = max(10, int(round(400 * frac)))
        booster = "dart" if p[13] >= 0.5 else "gbtree"
        clf = xgb.XGBClassifier(
            objective="multi:softprob", num_class=10, eval_metric="mlogloss",
            n_estimators=n_estimators, learning_rate=10 ** p[0],
            max_depth=int(round(p[1])), min_child_weight=p[2],
            subsample=p[3], colsample_bytree=p[4], colsample_bylevel=p[5],
            colsample_bynode=p[6], reg_alpha=10 ** p[7], reg_lambda=10 ** p[8],
            gamma=p[9], max_delta_step=p[10], max_leaves=int(round(p[11])),
            max_bin=int(round(2 ** p[12])), booster=booster,
            grow_policy="lossguide" if p[14] >= 0.5 else "depthwise",
            rate_drop=p[15] if booster == "dart" else 0.0,
            skip_drop=p[16] if booster == "dart" else 0.0,
            one_drop=bool(p[17] >= 0.5),
            normalize_type="forest" if p[18] >= 0.5 else "tree",
            base_score=float(1 / (1 + np.exp(-p[19]))),
            tree_method="hist", device="cpu", n_jobs=1, verbosity=0, random_state=17,
        )
        scores = []
        for train_order, test_idx in folds:
            n_train = max(100, int(round(len(train_order) * frac)))
            clf.fit(X[train_order[:n_train]], y[train_order[:n_train]])
            scores.append(float(clf.score(X[test_idx], y[test_idx])))
        return float(np.mean(scores))

    def _level_value(self, x, tag):
        frac = FRACTIONS[min(FRACTIONS, key=lambda t: abs(t - float(tag)))]
        x2 = x.reshape(-1, self.ndim)
        vals = [self._score_one(x2[i].detach().cpu().numpy(), frac)
                for i in range(x2.shape[0])]
        return torch.tensor(vals, dtype=torch.double).reshape(x.shape[:-1])
