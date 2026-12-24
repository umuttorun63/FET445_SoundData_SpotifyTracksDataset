"""Ortak öznitelik türetme, üyelerin öznitelik seçicileri ve model ailelerine göre ön işleme (adım 5, 6, 8).

Her modelin pipeline'ı aynı sırayı izler:

    fe (ortak türetme) → select (üyenin seçicisi ya da hiçbiri) → pre (aileye göre ön işleme) → model

| Adım                  | Doğrusal (Ridge, Lasso)        | k-NN                               | Ağaçlar (karar ağacı, RF, bagging) | Gradyan artırma (LightGBM)   |
|-----------------------|--------------------------------|------------------------------------|------------------------------------|------------------------------|
| Eksik sayısal değer   | medyan + eksiklik göstergesi   | medyan                             | medyan + eksiklik göstergesi       | NaN bırakılır (doğal destek) |
| Ölçekleme             | standartlaştırma               | standartlaştırma (uzaklık)         | gerekmez                           | gerekmez                     |
| track_genre (113 tür) | one-hot                        | TargetEncoder + standartlaştırma   | TargetEncoder (çapraz uydurma)     | one-hot                      |
| key, time_signature   | one-hot                        | one-hot                            | one-hot                            | one-hot                      |

Sütun listeleri dinamiktir: seçici bir özniteliği çıkardıysa ön işleme onu atlar.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeRegressor

import soundata as sd

ENGINEERED = ["duration_min", "dance_x_energy", "acoustic_minus_energy",
              "is_instrumental", "is_live", "is_speech"]
NUM_FE = [c for c in sd.NUMERIC if c != "duration_ms"] + ENGINEERED
FE_FEATURES = NUM_FE + sd.CATEGORICAL + sd.BINARY          # ortak öznitelik kümesi: 20 öznitelik
NUM_ALL = sd.NUMERIC + ENGINEERED


# ------------------------------------------------------------ ortak türetme
def add_features(X):
    """Satır bazlı türetilmiş öznitelikler: başka satıra bakmaz, bu yüzden sızıntı yapmaz."""
    X = X.copy()
    X["duration_min"] = X["duration_ms"] / 60_000
    X["dance_x_energy"] = X["danceability"] * X["energy"]
    X["acoustic_minus_energy"] = X["acousticness"] - X["energy"]
    X["is_instrumental"] = (X["instrumentalness"] > 0.5).astype(int)
    X["is_live"] = (X["liveness"] > 0.8).astype(int)
    X["is_speech"] = (X["speechiness"] > 0.66).astype(int)
    return X


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Ortak türetme adımı: 15 ham öznitelikten 20 öznitelikli ortak kümeyi üretir (duration_ms → duration_min)."""

    def fit(self, X, y=None):
        self.names_ = list(FE_FEATURES)
        return self

    def transform(self, X):
        return add_features(X)[FE_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(FE_FEATURES, dtype=object)


class Present:
    """ColumnTransformer için dinamik sütun listesi: yalnızca girdide bulunan sütunlar."""

    def __init__(self, cols):
        self.cols = list(cols)

    def __call__(self, X):
        return [c for c in self.cols if c in X.columns]


# ------------------------------------------------------- üyelerin seçicileri
def _encode_for_selection(X, y):
    """Seçicilerin kendi içinde kullandığı basit kodlama: sayısal → medyan, kategorik → eğitim katmanında
    ortalama hedefe göre sıralı kod. Yalnızca seçicinin içinde, yalnızca o katmanın verisiyle öğrenilir."""
    Z = pd.DataFrame(index=X.index)
    y = pd.Series(np.asarray(y), index=X.index)
    for c in X.columns:
        if c in sd.CATEGORICAL:
            order = y.groupby(X[c].astype(str)).mean().rank(method="first")
            Z[c] = X[c].astype(str).map(order).fillna(0).to_numpy()
        else:
            Z[c] = X[c].fillna(X[c].median()).to_numpy()
    return Z


class Eta2Selector(BaseEstimator, TransformerMixin):
    """Umut'un seçim yolu — FİLTRE: korelasyon oranı η² (tek yönlü ANOVA'nın açıkladığı varyans payı).

    Kategorik ve ikili öznitelikler kendi kategorileriyle, sayısal öznitelikler 20 eşit dilime ayrılarak
    gruplanır; böylece doğrusal olmayan ilişkiler de yakalanır ve 113 seviyeli tür tek bir öznitelik olarak
    puanlanır. En yüksek η²'ye sahip k öznitelik tutulur. Her katmanda yalnızca eğitim kısmından öğrenilir.
    """

    def __init__(self, k=10, n_bins=20):
        self.k = k
        self.n_bins = n_bins

    def fit(self, X, y):
        y = np.asarray(y, float); tot = ((y - y.mean()) ** 2).sum(); scores = {}
        for c in X.columns:
            x = X[c]
            if c in sd.CATEGORICAL or x.nunique() <= self.n_bins:
                g = x.astype(str)
            else:
                g = pd.qcut(x.rank(method="first"), self.n_bins, labels=False).astype(str).where(x.notna(), "nan")
            m = pd.Series(y, index=X.index).groupby(g.to_numpy()).agg(["mean", "size"])
            scores[c] = float((m["size"] * (m["mean"] - y.mean()) ** 2).sum() / tot)
        self.scores_ = pd.Series(scores).sort_values(ascending=False)
        k = len(self.scores_) if self.k in (None, "all") else min(int(self.k), len(self.scores_))
        keep = set(self.scores_.index[:k])
        self.selected_ = [c for c in X.columns if c in keep]
        return self

    def transform(self, X):
        return X[self.selected_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.selected_, dtype=object)


class RFESelector(BaseEstimator, TransformerMixin):
    """Onur'un seçim yolu — SARMALAYICI: özyinelemeli öznitelik eleme (RFE).

    Bir regresyon ağacı eğitilir, en önemsiz öznitelik atılır ve k öznitelik kalana kadar tekrarlanır
    (hafta 4). Her katmanda yalnızca eğitim kısmından öğrenilir.
    """

    def __init__(self, k=10, max_depth=10, min_samples_leaf=20):
        self.k = k
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        Z = _encode_for_selection(X, y)
        k = Z.shape[1] if self.k in (None, "all") else min(int(self.k), Z.shape[1])
        tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                     random_state=sd.RANDOM_STATE)
        rfe = RFE(tree, n_features_to_select=k, step=1).fit(Z, y)
        self.ranking_ = pd.Series(rfe.ranking_, index=Z.columns).sort_values()
        self.selected_ = [c for c, s in zip(Z.columns, rfe.support_) if s]
        return self

    def transform(self, X):
        return X[self.selected_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.selected_, dtype=object)


# ----------------------------------------------------- aileye göre ön işleme
def target_encoder():
    """Sürümden bağımsız, tekrarlanabilir TargetEncoder (iç çapraz uydurma karıştırmalı ve tohumlu)."""
    import sklearn
    from sklearn.model_selection import KFold
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 9):
        return TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=sd.RANDOM_STATE))
    return TargetEncoder(target_type="continuous", shuffle=True, random_state=sd.RANDOM_STATE)


def _onehot():
    return make_pipeline(SimpleImputer(strategy="most_frequent"),
                         OneHotEncoder(handle_unknown="ignore", sparse_output=False))


def columns(family, genre="target"):
    """Aileye göre ön işleme (yalnızca sütun dönüşümleri; türetme ve seçim öncesinde yapılır)."""
    if family == "linear":
        parts = [("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
                  Present(NUM_ALL)),
                 ("cat", _onehot(), Present(sd.CATEGORICAL))]
    elif family == "knn":
        parts = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), Present(NUM_ALL)),
                 ("genre", make_pipeline(target_encoder(), StandardScaler()), Present(["track_genre"])),
                 ("cat", _onehot(), Present(["key", "time_signature"]))]
    elif family == "tree":
        parts = [("num", SimpleImputer(strategy="median", add_indicator=True), Present(NUM_ALL))]
        if genre == "target":
            parts += [("genre", target_encoder(), Present(["track_genre"])),
                      ("cat", _onehot(), Present(["key", "time_signature"]))]
        else:
            parts += [("cat", _onehot(), Present(sd.CATEGORICAL))]
    elif family == "boost":
        parts = [("num", "passthrough", Present(NUM_ALL)),
                 ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), Present(sd.CATEGORICAL))]
    else:
        raise ValueError(family)
    parts.append(("bin", "passthrough", Present(sd.BINARY)))
    ct = ColumnTransformer(parts, verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


def _wrap(ct, engineered):
    return Pipeline([("fe", FeatureAdder()), ("ct", ct)]) if engineered else ct


def pre_linear(engineered=True):
    """Ridge / Lasso / k-NN: medyan + gösterge, standartlaştırma, tüm kategoriler one-hot."""
    return _wrap(columns("linear"), engineered)


def pre_knn(engineered=True):
    """k-NN: sayısallar ve tür kodu standartlaştırılır; tür 113 seyrek sütun yerine tek, ölçekli TargetEncoder sütunu."""
    return _wrap(columns("knn"), engineered)


def pre_tree(engineered=True, genre="target"):
    """Karar ağacı / Random Forest / Bagging: ölçekleme yok; tür TargetEncoder ile tek sütun (ya da one-hot)."""
    return _wrap(columns("tree", genre), engineered)


def pre_boost(engineered=True):
    """LightGBM: eksik değerler NaN kalır (model kendisi ele alır), ölçekleme yok, kategoriler one-hot."""
    return _wrap(columns("boost"), engineered)
