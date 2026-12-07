"""SoundData — FET445 ortak kod.

Tüm notebook'lar bu modülü kullanır: aynı temizlik, aynı gruplu bölme,
aynı çapraz doğrulama katmanları ve aynı ön işleme. Böylece iki üyenin
sonuçları doğrudan karşılaştırılabilir ve test kümesine sızıntı olmaz.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataset.csv"
SPLIT_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

TARGET = "popularity"
ID_COLS = ["track_id", "artists", "album_name", "track_name"]   # girdi değil
NUMERIC = ["duration_ms", "danceability", "energy", "loudness", "speechiness",
           "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
CATEGORICAL = ["track_genre", "key", "time_signature"]
BINARY = ["explicit", "mode"]
FEATURES = NUMERIC + CATEGORICAL + BINARY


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
    etiketi) tutulur. Popülerlik aynı parçanın tüm kopyalarında aynıdır.
    """
    log = [("ham veri", len(df))]
    d = df.dropna(subset=["artists", "track_name"]).copy()
    log.append(("sanatçısı/adı eksik satırlar çıkarıldı", len(d)))
    d = d.drop_duplicates(subset="track_id", keep="first")
    log.append(("track_id tekilleştirildi (ilk tür tutuldu)", len(d)))

    d["explicit"] = d["explicit"].astype(int)
    d.loc[d["tempo"] <= 0, "tempo"] = np.nan                    # 0 BPM geçersiz
    d.loc[d["time_signature"] == 0, "time_signature"] = np.nan  # geçersiz ölçü
    d["song"] = song_key(d)
    return d.reset_index(drop=True), pd.DataFrame(log, columns=["adım", "satır"])


def make_split(d, test_size=0.2, seed=RANDOM_STATE):
    """Sanatçı + şarkı adına göre gruplu %80/%20 bölme ve kayıt (yalnızca bir kez)."""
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


def load_test():
    """Yalnızca son karşılaştırma notebook'unda, bir kez çağrılır."""
    te = pd.read_csv(SPLIT_DIR / "test.csv")
    return te[FEATURES], te[TARGET], te


# ------------------------------------------------------------ ön işleme
def cv_folds(n_splits=5):
    """Herkesin kullandığı katmanlar (fit/cross_validate çağrılarında groups=song verin)."""
    return GroupKFold(n_splits=n_splits)


def build_preprocessor(scale=True, genre="onehot"):
    """Eksik değer, ölçekleme ve kodlama; her eğitim katmanında yeniden öğrenilir.

    genre="onehot": track_genre one-hot kodlanır (Ridge için).
    genre="target": track_genre TargetEncoder ile tek sütuna indirilir (ağaçlar için hızlı).
    """
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore"))
    if genre == "onehot":
        parts = [("cat", cat, CATEGORICAL)]
    else:
        from sklearn.preprocessing import TargetEncoder
        parts = [("genre", TargetEncoder(random_state=RANDOM_STATE), ["track_genre"]),
                 ("cat", cat, ["key", "time_signature"])]
    return ColumnTransformer([("num", make_pipeline(*num_steps), NUMERIC), *parts,
                              ("bin", "passthrough", BINARY)])


# ---------------------------------------------------- öznitelik mühendisliği
def add_features(X):
    """Satır bazlı türetilmiş öznitelikler (başka satıra bakmaz → sızıntı yok)."""
    X = X.copy()
    X["duration_min"] = X["duration_ms"] / 60_000
    X["dance_x_energy"] = X["danceability"] * X["energy"]
    X["acoustic_minus_energy"] = X["acousticness"] - X["energy"]
    X["is_instrumental"] = (X["instrumentalness"] > 0.5).astype(int)
    X["is_live"] = (X["liveness"] > 0.8).astype(int)
    X["is_speech"] = (X["speechiness"] > 0.66).astype(int)
    return X


ENGINEERED = ["duration_min", "dance_x_energy", "acoustic_minus_energy",
              "is_instrumental", "is_live", "is_speech"]


def build_fe_preprocessor(scale=False, genre="target"):
    """add_features + ön işleme: türetilmiş sütunlar sayısal bloğa eklenir."""
    num_cols = [c for c in NUMERIC if c != "duration_ms"] + ENGINEERED
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore"))
    if genre == "onehot":
        parts = [("cat", cat, CATEGORICAL)]
    else:
        from sklearn.preprocessing import TargetEncoder
        parts = [("genre", TargetEncoder(random_state=RANDOM_STATE), ["track_genre"]),
                 ("cat", cat, ["key", "time_signature"])]
    ct = ColumnTransformer([("num", make_pipeline(*num_steps), num_cols), *parts,
                            ("bin", "passthrough", BINARY)])
    return make_pipeline(FunctionTransformer(add_features), ct)


# ------------------------------------------------------------- değerlendirme
SCORING = {"mae": "neg_mean_absolute_error",
           "rmse": "neg_root_mean_squared_error",
           "r2": "r2"}


def cv_summary(model, X, y, groups, name, n_splits=5):
    """Aynı katmanlarda MAE, RMSE, R² için ortalama ± standart sapma."""
    res = cross_validate(model, X, y, groups=groups, cv=cv_folds(n_splits),
                         scoring=SCORING, n_jobs=-1)
    row = {"model": name}
    for m in SCORING:
        s = res[f"test_{m}"] * (-1 if m != "r2" else 1)
        row[f"{m}_mean"], row[f"{m}_sd"] = s.mean(), s.std()
    row["fit_time_s"] = res["fit_time"].mean()
    return row


def save_results(rows, filename):
    """Sonuç satırlarını results/<filename>.csv olarak kaydeder (ortak biçim)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / filename, index=False)


def save_best_params(model_name, params):
    """Seçilen hiperparametreleri results/best_params_<model>.json olarak kaydeder.

    Her model ayrı dosyaya yazılır; böylece iki üyenin yüklediği dosyalar çakışmaz.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    clean = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
    (RESULTS_DIR / f"best_params_{model_name}.json").write_text(
        json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")


def load_best_params():
    """results/best_params_*.json dosyalarını {model: parametreler} olarak birleştirir."""
    out = {}
    for f in sorted(RESULTS_DIR.glob("best_params_*.json")):
        out[f.stem.replace("best_params_", "")] = json.loads(f.read_text(encoding="utf-8"))
    return out
