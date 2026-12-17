"""Topluluk yardımcıları (adım 10): şarkıya göre gruplu kat dışı (out-of-fold) tahminler ve yığma.

scikit-learn'ün StackingRegressor'ı iç katmanlara `groups` iletmez; aynı şarkının kopyaları
iç katmanlarda iki tarafa düşebilir. Bu yüzden yığmayı GroupKFold ile kendimiz kuruyoruz.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict

import soundata as sd


def oof_predictions(members, X, y, groups, n_splits=5):
    """Her üyenin kat dışı tahmini: sütunlar = üyeler."""
    return np.column_stack([cross_val_predict(clone(m), X, y, groups=groups, cv=sd.cv_folds(n_splits))
                            for _, m in members])


class GroupStackingRegressor(BaseEstimator, RegressorMixin):
    """Düzey 0: üyeler; düzey 1: negatif olmayan doğrusal birleştirici, kat dışı tahminlerle eğitilir."""

    def __init__(self, members, final_estimator=None, n_splits=5):
        self.members = members
        self.final_estimator = final_estimator
        self.n_splits = n_splits

    def fit(self, X, y, groups):
        oof = oof_predictions(self.members, X, y, groups, self.n_splits)
        self.final_ = clone(self.final_estimator or LinearRegression(positive=True)).fit(oof, y)
        self.fitted_ = [clone(m).fit(X, y) for _, m in self.members]
        return self

    def predict(self, X):
        return self.final_.predict(np.column_stack([m.predict(X) for m in self.fitted_]))


class WeightedAverage(BaseEstimator, RegressorMixin):
    """Ağırlıklı (yumuşak) oylama: üyelerin tahminlerinin ağırlıklı ortalaması."""

    def __init__(self, members, weights):
        self.members = members
        self.weights = weights

    def fit(self, X, y, groups=None):
        self.fitted_ = [clone(m).fit(X, y) for _, m in self.members]
        return self

    def predict(self, X):
        w = np.asarray(self.weights, float)
        return np.column_stack([m.predict(X) for m in self.fitted_]) @ w / w.sum()
