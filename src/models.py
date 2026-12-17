"""Tüm modellerin ortak tanımı (ön işleme + model tek pipeline).

Her üye kendi modelini kendi adımında ayarlar ve seçtiği hiperparametreleri
soundata.save_best_params ile kaydeder; karşılaştırma adımı (11) modelleri buradan,
aynı ön işlemeyle yeniden kurar.

| Model          | Sahibi | Adım | Ön işleme   |
|----------------|--------|------|-------------|
| dummy          | Onur   | 4    | pre_linear  |
| ridge, lasso   | Umut   | 7    | pre_linear  |
| decision_tree  | Onur   | 8    | pre_tree    |
| random_forest  | Onur   | 8    | pre_tree    |
| lightgbm       | Umut   | 9    | pre_boost   |
| voting, stacking | Onur | 10   | üyelerinki  |
"""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

import preprocess as pp
import soundata as sd

MODEL_LABELS = {"dummy": "Temel model (ortalama)", "ridge": "Ridge Regresyon", "lasso": "Lasso Regresyon",
                "decision_tree": "Karar Ağacı", "random_forest": "Random Forest", "lightgbm": "LightGBM",
                "voting": "Oylama (VotingRegressor)", "stacking": "Yığma (StackingRegressor)"}


def _estimator(name):
    if name == "dummy":
        return pp.pre_linear(), DummyRegressor(strategy="mean")
    if name == "ridge":
        return pp.pre_linear(), Ridge()
    if name == "lasso":
        return pp.pre_linear(), Lasso(max_iter=5000)
    if name == "decision_tree":
        return pp.pre_tree(), DecisionTreeRegressor(random_state=sd.RANDOM_STATE)
    if name == "random_forest":
        return pp.pre_tree(), RandomForestRegressor(random_state=sd.RANDOM_STATE, n_jobs=-1)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return pp.pre_boost(), LGBMRegressor(random_state=sd.RANDOM_STATE, verbose=-1, n_jobs=-1)
    raise ValueError(f"bilinmeyen model: {name}")


def make_model(name, params=None, selector=None):
    """Pipeline([("pre", ön işleme), ("select", seçici — isteğe bağlı), ("model", model)]).

    Hiperparametre adları "model__" önekiyle verilir, ör. {"model__alpha": 10}.
    """
    pre, est = _estimator(name)
    steps = [("pre", pre)] + ([("select", selector)] if selector is not None else []) + [("model", est)]
    model = Pipeline(steps)
    if params:
        model.set_params(**params)
    return model


def make_selector():
    """Adım 6'nın kararı (results/feature_selection.json): seçici ya da None."""
    fs = sd.load_json("feature_selection.json", {})
    if not fs.get("use"):
        return None, []
    if fs["method"] == "mi":
        from functools import partial
        from sklearn.feature_selection import SelectKBest, mutual_info_regression
        sel = SelectKBest(partial(mutual_info_regression, random_state=sd.RANDOM_STATE), k=fs["k"])
    else:
        from sklearn.feature_selection import SelectFromModel
        sel = SelectFromModel(Lasso(alpha=fs["alpha"], max_iter=5000))
    return sel, fs.get("models", [])


def make_tuned(name):
    """Kaydedilmiş en iyi parametrelerle model (yoksa varsayılan) + adım 6'da seçildiyse öznitelik seçici."""
    sel, apply_to = make_selector()
    return make_model(name, sd.load_best_params().get(name), selector=sel if name in apply_to else None)
