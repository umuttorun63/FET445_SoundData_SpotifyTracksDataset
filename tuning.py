"""Hiperparametre arama yardımcıları (hafta 11–12): GridSearchCV ve Optuna.

Büyük veri stratejisi (hafta 12): arama, eğitim kümesinden alınan gruplu ayarlama
örnekleminde (sd.load_tuning_sample) 3 katlı GroupKFold ile yapılır; seçilen ayarlarla
model tüm eğitim kümesinde 5 katlı ÇD ile yeniden değerlendirilir, test yalnızca adım 11'de.
"""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV

import soundata as sd


def grid_search(model, param_grid, X, y, groups, n_splits=3, n_jobs=-1):
    """GridSearchCV (ölçüt RMSE) ve süre. Dönüş: (arama nesnesi, özet sözlük)."""
    t0 = time.perf_counter()
    gs = GridSearchCV(model, param_grid, cv=sd.cv_folds(n_splits),
                      scoring="neg_root_mean_squared_error", n_jobs=n_jobs).fit(X, y, groups=groups)
    return gs, {"yöntem": "grid", "deneme": len(gs.cv_results_["params"]),
                "cv_rmse": -gs.best_score_, "süre_dk": (time.perf_counter() - t0) / 60,
                "params": gs.best_params_}


def optuna_search(make, space, X, y, groups, n_trials=30, n_splits=3, seed=sd.RANDOM_STATE):
    """Optuna (TPE örnekleyici + MedianPruner), hafta 12'deki gibi.

    make(params) -> model;  space(trial) -> params sözlüğü.
    Her katmandan sonra o ana kadarki ortalama RMSE raporlanır; açıkça kötü denemeler budanır.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = list(sd.cv_folds(n_splits).split(X, y, groups))

    def objective(trial):
        params = space(trial)
        scores = []
        for step, (tr, va) in enumerate(folds):
            m = clone(make(params)).fit(X.iloc[tr], y.iloc[tr])
            scores.append(root_mean_squared_error(y.iloc[va], m.predict(X.iloc[va])))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    t0 = time.perf_counter()
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    study.optimize(objective, n_trials=n_trials)
    states = study.trials_dataframe()["state"]
    return study, {"yöntem": "optuna", "deneme": len(study.trials),
                   "budanan": int((states == "PRUNED").sum()),
                   "cv_rmse": study.best_value, "süre_dk": (time.perf_counter() - t0) / 60,
                   "params": study.best_params}


def search_table(rows):
    """Arama özetlerini tablo olarak gösterir."""
    df = pd.DataFrame(rows)
    return df[[c for c in ["model", "yöntem", "deneme", "budanan", "cv_rmse", "süre_dk", "params"] if c in df]]
