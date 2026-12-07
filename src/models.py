"""Dört modelin ortak tanımı. Her üye kendi modelini burada değiştirmez;
seçtiği hiperparametreleri soundata.save_best_params ile kaydeder ve
karşılaştırma notebook'u modelleri buradan yeniden kurar."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import make_pipeline

import soundata as sd


def make_model(name, params=None):
    if name == "dummy":
        model = make_pipeline(sd.build_preprocessor(), DummyRegressor(strategy="mean"))
    elif name == "ridge":
        model = make_pipeline(sd.build_preprocessor(scale=True, genre="onehot"), Ridge())
    elif name == "decision_tree":
        model = make_pipeline(sd.build_fe_preprocessor(scale=False, genre="target"),
                              DecisionTreeRegressor(random_state=sd.RANDOM_STATE))
    elif name == "random_forest":
        model = make_pipeline(sd.build_fe_preprocessor(scale=False, genre="target"),
                              RandomForestRegressor(n_estimators=300, n_jobs=-1,
                                                    random_state=sd.RANDOM_STATE))
    elif name == "lightgbm":
        from lightgbm import LGBMRegressor
        model = make_pipeline(sd.build_preprocessor(scale=False, genre="onehot"),
                              LGBMRegressor(random_state=sd.RANDOM_STATE, verbose=-1))
    else:
        raise ValueError(name)
    if params:
        model.set_params(**params)
    return model


MODEL_LABELS = {"dummy": "Temel model (ortalama)", "ridge": "Ridge Regresyon", "decision_tree": "Karar Ağacı",
                "random_forest": "Random Forest", "lightgbm": "LightGBM"}
