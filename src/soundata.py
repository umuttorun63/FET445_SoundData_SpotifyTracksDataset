"""SoundData — FET445 ortak kod: veri, bölme, çapraz doğrulama, metrikler, sonuç kaydı.

Tüm notebook'lar bu modülü kullanır. Böylece temizlik, gruplu bölme, katmanlar ve
metrikler her yerde aynıdır; iki üyenin sonuçları doğrudan karşılaştırılabilir ve
test kümesine hiçbir adımda sızıntı olmaz.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataset.csv"
SPLIT_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

TARGET = "popularity"
ID_COLS = ["track_id", "artists", "album_name", "track_name"]     # girdi değil
NUMERIC = ["duration_ms", "danceability", "energy", "loudness", "speechiness",
           "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
CATEGORICAL = ["track_genre", "key", "time_signature"]
BINARY = ["explicit", "mode"]
FEATURES = NUMERIC + CATEGORICAL + BINARY
N_TUNE = 20_000          # ayarlama örneklemi (hafta 12: örneklemde ara, tüm eğitimde yeniden eğit)


# --------------------------------------------------------------------- veri
def load_raw(path=DATA_PATH):
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def song_key(df):
    """Aynı şarkının farklı kayıtlarını (yeniden yayın, derleme) tek grupta toplar."""
    a = df["artists"].fillna("").str.lower().str.strip()
    t = df["track_name"].fillna("").str.lower().str.strip()
    return a + " || " + t


def clean(df):
    """Temizlik. İkinci dönüş değeri her adımda kalan satır sayısını gösteren günlüktür.

    Kural: aynı track_id birden fazla tür altında geçiyorsa ilk satır (ilk tür
    etiketi) tutulur; popülerlik aynı parçanın tüm kopyalarında aynıdır.
    Geçersiz değerler (tempo = 0, time_signature = 0) eksik sayılır ve pipeline
    içinde doldurulur.
    """
    log = [("ham veri", len(df))]
    d = df.dropna(subset=["artists", "track_name"]).copy()
    log.append(("sanatçısı/adı eksik satırlar çıkarıldı", len(d)))
    d = d.drop_duplicates(subset="track_id", keep="first")
    log.append(("track_id tekilleştirildi (ilk tür tutuldu)", len(d)))

    d["explicit"] = d["explicit"].astype(int)
    d["tempo"] = d["tempo"].where(d["tempo"] > 0)
    d["time_signature"] = d["time_signature"].where(d["time_signature"] > 0)
    d["song"] = song_key(d)
    return d.reset_index(drop=True), pd.DataFrame(log, columns=["adım", "satır"])


def make_split(d, test_size=0.2, seed=RANDOM_STATE):
    """Sanatçı + şarkı adına göre gruplu %80/%20 bölme ve kayıt (yalnızca adım 3'te, bir kez)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(d, groups=d["song"]))
    train, test = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
    assert not set(train["song"]) & set(test["song"]), "aynı şarkı iki tarafta!"
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(SPLIT_DIR / "train.csv", index=False)
    test.to_csv(SPLIT_DIR / "test.csv", index=False)
    return train, test


def load_train():
    """Model geliştirme için tek giriş noktası: test kümesini DÖNDÜRMEZ."""
    tr = pd.read_csv(SPLIT_DIR / "train.csv")
    return tr[FEATURES], tr[TARGET], tr["song"]


def load_tuning_sample(n=N_TUNE, seed=RANDOM_STATE):
    """Eğitim kümesinden şarkıya göre gruplu, sabit bir ayarlama örneklemi (hiperparametre aramaları için)."""
    X, y, g = load_train()
    if len(X) <= n:
        return X, y, g
    gss = GroupShuffleSplit(n_splits=1, train_size=n / len(X), random_state=seed)
    idx, _ = next(gss.split(X, groups=g))
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True), g.iloc[idx].reset_index(drop=True)


def load_test():
    """Yalnızca adım 11'de, bir kez çağrılır."""
    te = pd.read_csv(SPLIT_DIR / "test.csv")
    return te[FEATURES], te[TARGET], te


# ------------------------------------------------------------ değerlendirme
def cv_folds(n_splits=5):
    """Herkesin kullandığı katmanlar; fit/cross_validate çağrılarında groups=song verin."""
    return GroupKFold(n_splits=n_splits)


SCORING = {"mae": "neg_mean_absolute_error",
           "rmse": "neg_root_mean_squared_error",
           "r2": "r2"}


def metrics(y_true, y_pred):
    """Test kümesi metrikleri. Tahminler 0–100 aralığına kırpılır (popülerlik bu aralıkta)."""
    p = np.clip(y_pred, 0, 100)
    y_true = np.asarray(y_true)
    nz = y_true > 0
    return {"MAE": mean_absolute_error(y_true, p),
            "RMSE": root_mean_squared_error(y_true, p),
            "R2": r2_score(y_true, p),
            "MAE (popülerlik > 0)": mean_absolute_error(y_true[nz], p[nz]),
            "MAE (popülerlik = 0)": mean_absolute_error(y_true[~nz], p[~nz]) if (~nz).any() else np.nan}


def cv_summary(model, X, y, groups, name, n_splits=5, n_jobs=-1):
    """Aynı katmanlarda MAE, RMSE, R² için ortalama ± standart sapma (bir satır)."""
    res = cross_validate(model, X, y, groups=groups, cv=cv_folds(n_splits),
                         scoring=SCORING, n_jobs=n_jobs, return_train_score=True)
    row = {"model": name}
    for m in SCORING:
        s = res[f"test_{m}"] * (1 if m == "r2" else -1)
        row[f"{m}_mean"], row[f"{m}_sd"] = s.mean(), s.std()
    tr = res["train_rmse"] * -1
    row["train_rmse"] = tr.mean()
    row["fit_time_s"] = res["fit_time"].mean()
    return row


def save_results(rows, filename):
    """Sonuç satırlarını results/<filename> olarak kaydeder (ortak biçim)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / filename, index=False)


def load_results(pattern="cv_*.csv"):
    files = sorted(RESULTS_DIR.glob(pattern))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def _jsonable(v):
    return v.item() if hasattr(v, "item") else v


def save_best_params(model_name, params):
    """Seçilen hiperparametreleri results/best_params_<model>.json olarak kaydeder (dosyalar çakışmaz)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"best_params_{model_name}.json").write_text(
        json.dumps({k: _jsonable(v) for k, v in params.items()}, indent=2, ensure_ascii=False), encoding="utf-8")


def load_best_params():
    """results/best_params_*.json dosyalarını {model: parametreler} olarak birleştirir."""
    return {f.stem.replace("best_params_", ""): json.loads(f.read_text(encoding="utf-8"))
            for f in sorted(RESULTS_DIR.glob("best_params_*.json"))}


def save_json(obj, filename):
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / filename).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_jsonable),
                                        encoding="utf-8")


def load_json(filename, default=None):
    f = RESULTS_DIR / filename
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else default
