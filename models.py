"""Tüm modellerin ortak tanımı: her model tek bir pipeline'dır.

    fe (ortak türetme) → select (üyenin seçicisi ya da hiçbiri) → pre (aileye göre ön işleme) → model

Hocanın ölçütlerine göre her üye kendi yolunu izler: kukla → en az 2 temel → en az 2 topluluk modeli,
ve kendi seçim tekniğiyle kendi öznitelik alt kümesi (tüm öznitelikler ortak referanstır).

| Model          | Sahibi | Adım | Tür       | Ön işleme |
|----------------|--------|------|-----------|-----------|
| dummy          | ortak  | 4    | kukla     | doğrusal  |
| ridge, lasso   | Umut   | 7    | temel     | doğrusal  |
| lightgbm       | Umut   | 9    | topluluk  | boost     |
| bagging        | Umut   | 9    | topluluk  | ağaç      |
| decision_tree  | Onur   | 8    | temel     | ağaç      |
| knn            | Onur   | 8    | temel     | k-NN      |
| random_forest  | Onur   | 10   | topluluk  | ağaç      |
| voting, stacking | Onur | 10   | topluluk  | üyelerinki |
"""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

import preprocess as pp
import soundata as sd

MODEL_LABELS = {"dummy": "Temel model (ortalama)", "ridge": "Ridge Regresyon", "lasso": "Lasso Regresyon",
                "decision_tree": "Karar Ağacı", "knn": "k-NN Regresyon", "random_forest": "Random Forest",
                "bagging": "Bagging (ağaç torbalama)", "lightgbm": "LightGBM",
                "voting": "Oylama (ağırlıklı ortalama)", "stacking": "Yığma (stacking)"}
OWNER = {"dummy": "ortak", "ridge": "Umut", "lasso": "Umut", "lightgbm": "Umut", "bagging": "Umut",
         "decision_tree": "Onur", "knn": "Onur", "random_forest": "Onur", "voting": "Onur", "stacking": "Onur"}
KIND = {"dummy": "kukla", "ridge": "temel", "lasso": "temel", "decision_tree": "temel", "knn": "temel",
        "lightgbm": "topluluk", "bagging": "topluluk", "random_forest": "topluluk", "voting": "topluluk",
        "stacking": "topluluk"}
# basitten karmaşığa (hafta 13: istatistiksel olarak berabere olanlardan en basitini seç)
SIMPLICITY = [MODEL_LABELS[m] for m in ["dummy", "ridge", "lasso", "decision_tree", "knn", "bagging",
                                         "random_forest", "lightgbm", "voting", "stacking"]]
ALL_FEATURES = "tüm öznitelikler"
SUBSET_LABEL = {"umut": "Umut alt kümesi (η² filtresi)", "onur": "Onur alt kümesi (RFE)"}


def _estimator(name):
    if name == "dummy":
        return "linear", DummyRegressor(strategy="mean")
    if name == "ridge":
        return "linear", Ridge()
    if name == "lasso":
        return "linear", Lasso(max_iter=5000)
    if name == "knn":
        return "knn", KNeighborsRegressor(n_jobs=-1)
    if name == "decision_tree":
        return "tree", DecisionTreeRegressor(random_state=sd.RANDOM_STATE)
    if name == "random_forest":
        return "tree", RandomForestRegressor(random_state=sd.RANDOM_STATE, n_jobs=-1)
    if name == "bagging":
        return "tree", BaggingRegressor(estimator=DecisionTreeRegressor(random_state=sd.RANDOM_STATE),
                                        n_estimators=100, random_state=sd.RANDOM_STATE, n_jobs=-1)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return "boost", LGBMRegressor(random_state=sd.RANDOM_STATE, verbose=-1, n_jobs=-1)
    raise ValueError(f"bilinmeyen model: {name}")


def make_selector(member, k=None):
    """Üyenin seçicisi. k verilmezse adım 6 / 8'de kaydedilen değer (results/feature_selection_<üye>.json)."""
    if k is None:
        k = sd.load_json(f"feature_selection_{member}.json", {}).get("k", "all")
    if member == "umut":
        return pp.Eta2Selector(k=k)
    if member == "onur":
        return pp.RFESelector(k=k)
    raise ValueError(member)


def make_model(name, params=None, subset=None, k=None):
    """Pipeline([fe, select, pre, model]). Hiperparametreler "model__" önekiyle verilir, ör. {"model__alpha": 10}.

    subset: None (tüm öznitelikler) | "umut" | "onur".
    """
    family, est = _estimator(name)
    sel = make_selector(subset, k) if subset else "passthrough"
    model = Pipeline([("fe", pp.FeatureAdder()), ("select", sel), ("pre", pp.columns(family)), ("model", est)])
    if params:
        model.set_params(**params)
    return model


def make_tuned(name, subset=None):
    """Kaydedilmiş en iyi parametrelerle model (yoksa varsayılan), istenirse üyenin öznitelik alt kümesiyle."""
    return make_model(name, sd.load_best_params().get(name), subset=subset)


def subset_label(subset):
    return SUBSET_LABEL[subset] if subset else ALL_FEATURES
