"""Öznitelik mühendisliği ve model ailelerine göre ön işleme pipeline'ları (adım 5).

Hafta 12'deki gibi her model ailesi kendi hazırlığını alır:

| Adım                  | Doğrusal (Ridge, Lasso)          | Ağaçlar (karar ağacı, RF)      | Gradyan artırma (LightGBM)   |
|-----------------------|----------------------------------|--------------------------------|------------------------------|
| Eksik sayısal değer   | medyan + eksiklik göstergesi     | medyan + eksiklik göstergesi   | NaN bırakılır (doğal destek) |
| Ölçekleme             | standartlaştırma                 | gerekmez                       | gerekmez                     |
| track_genre (114 tür) | one-hot                          | TargetEncoder (çapraz uydurma) | one-hot                      |
| key, time_signature   | one-hot                          | one-hot                        | one-hot                      |
| Türetilmiş öznitelik  | evet                             | evet                           | evet                         |
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

import soundata as sd

ENGINEERED = ["duration_min", "dance_x_energy", "acoustic_minus_energy",
              "is_instrumental", "is_live", "is_speech"]
NUM_FE = [c for c in sd.NUMERIC if c != "duration_ms"] + ENGINEERED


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


def _fe_names(transformer, names):
    return list(names) + ENGINEERED


def _onehot(cols):
    return make_pipeline(SimpleImputer(strategy="most_frequent"),
                         OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cols


def _wrap(ct, engineered):
    ct.set_output(transform="pandas")
    if not engineered:
        return ct
    return make_pipeline(FunctionTransformer(add_features, feature_names_out=_fe_names), ct)


def pre_linear(engineered=True):
    """Ridge / Lasso: medyan + gösterge, standartlaştırma, tüm kategoriler one-hot."""
    num = NUM_FE if engineered else sd.NUMERIC
    ct = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", *_onehot(sd.CATEGORICAL)),
        ("bin", "passthrough", sd.BINARY)], verbose_feature_names_out=False)
    return _wrap(ct, engineered)


def pre_tree(engineered=True, genre="target"):
    """Karar ağacı / Random Forest: ölçekleme yok; tür TargetEncoder ile tek sütun (ya da one-hot)."""
    num = NUM_FE if engineered else sd.NUMERIC
    parts = [("num", SimpleImputer(strategy="median", add_indicator=True), num)]
    if genre == "target":
        parts += [("genre", TargetEncoder(target_type="continuous", random_state=sd.RANDOM_STATE), ["track_genre"]),
                  ("cat", *_onehot(["key", "time_signature"]))]
    else:
        parts += [("cat", *_onehot(sd.CATEGORICAL))]
    parts.append(("bin", "passthrough", sd.BINARY))
    return _wrap(ColumnTransformer(parts, verbose_feature_names_out=False), engineered)


def pre_boost(engineered=True):
    """LightGBM: eksik değerler NaN kalır (model kendisi ele alır), ölçekleme yok, kategoriler one-hot."""
    num = NUM_FE if engineered else sd.NUMERIC
    ct = ColumnTransformer([("num", "passthrough", num),
                            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), sd.CATEGORICAL),
                            ("bin", "passthrough", sd.BINARY)], verbose_feature_names_out=False)
    return _wrap(ct, engineered)
