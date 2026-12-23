"""Topluluk yardımcıları (adım 10): kat dışı (out-of-fold) tahminler, ağırlıklı oylama ve yığma.

Tasarım (hafta 12–13):
1. Her üyenin tüm eğitim kümesindeki kat dışı tahmini, ortak 5 katla bir kez hesaplanır: her parçanın
   tahmini, o parçanın katını görmeyen bir modelden gelir.
2. Oylama ağırlıkları ve yığmanın düzey-1 modeli (negatif olmayan doğrusal regresyon) bu kat dışı
   tahminlerden öğrenilir.
3. Topluluğun ÇD skoru: her katta ağırlıklar/düzey-1 model yalnızca **diğer katların** kat dışı
   tahminleriyle öğrenilir ve o katta ölçülür. Böylece tüm modeller aynı 5 katta karşılaştırılır.
   (scikit-learn'ün StackingRegressor'ı iç katmanlara şarkı gruplarını iletmediği için kullanılmaz.)
"""
import json
import time
from itertools import product

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_predict

import soundata as sd


def oof_predictions(members, X, y, groups, n_splits=5):
    """Her üyenin kat dışı tahmini (sütunlar = üyeler) ve üye başına süre."""
    cols, times = [], []
    for _, m in members:
        t0 = time.perf_counter()
        cols.append(cross_val_predict(clone(m), X, y, groups=groups, cv=sd.cv_folds(n_splits)))
        times.append(time.perf_counter() - t0)
    return np.column_stack(cols), times


def vote_weights(O, y, max_w=3):
    """Küçük tam sayı ağırlıklar ızgarası: kat dışı RMSE'yi en düşük yapan ağırlıklar."""
    best, best_w = np.inf, None
    for w in product(range(max_w + 1), repeat=O.shape[1]):
        if sum(w) == 0:
            continue
        r = root_mean_squared_error(y, O @ np.array(w) / sum(w))
        if r < best:
            best, best_w = r, w
    return np.array(best_w, float) / sum(best_w)


def stack_weights(O, y):
    """Düzey-1 model: negatif olmayan doğrusal regresyon (katsayılar, sabit)."""
    lr = LinearRegression(positive=True).fit(O, y)
    return lr.coef_, float(lr.intercept_)


def blend_cv(O, y, groups, method, name, n_splits=5, member_time=0.0):
    """Topluluğun aynı 5 kattaki ÇD satırı (sd.cv_summary ile aynı biçim)."""
    y = np.asarray(y); scores = {"mae": [], "rmse": [], "r2": []}
    for tr, va in sd.cv_folds(n_splits).split(O, y, groups):
        if method == "voting":
            w, b = vote_weights(O[tr], y[tr]), 0.0
        else:
            w, b = stack_weights(O[tr], y[tr])
        p = np.clip(b + O[va] @ w, 0, 100)
        scores["mae"].append(mean_absolute_error(y[va], p))
        scores["rmse"].append(root_mean_squared_error(y[va], p))
        scores["r2"].append(r2_score(y[va], p))
    row = {"model": name, "öznitelik kümesi": "üyelerin kümeleri"}
    for m, s in scores.items():
        s = np.array(s); row[f"{m}_mean"], row[f"{m}_sd"] = s.mean(), s.std()
        row[f"{m}_folds"] = json.dumps([round(float(v), 5) for v in s])
    row["train_rmse"] = np.nan
    row["fit_time_s"] = member_time
    return row


class Blend(BaseEstimator, RegressorMixin):
    """Sabit ağırlıklı topluluk: üyeler tüm eğitim kümesinde yeniden eğitilir, tahmin = sabit + Σ ağırlık·tahmin.

    Oylama: ağırlıklar toplamı 1, sabit 0. Yığma: düzey-1 doğrusal modelin katsayıları ve sabiti.
    """

    def __init__(self, members, weights, intercept=0.0):
        self.members = members
        self.weights = weights
        self.intercept = intercept

    def fit(self, X, y, groups=None):
        self.fitted_ = [clone(m).fit(X, y) for _, m in self.members]
        return self

    def predict(self, X):
        return self.intercept + np.column_stack([m.predict(X) for m in self.fitted_]) @ np.asarray(self.weights, float)
