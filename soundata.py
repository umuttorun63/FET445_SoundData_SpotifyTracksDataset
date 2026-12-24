"""SoundData — FET445 ortak kod: veri, bölme, çapraz doğrulama, metrikler, sonuç tabloları.

Tüm notebook'lar bu modülü kullanır. Böylece temizlik, katmanlı ve gruplu bölme, katlar,
metrikler ve sonuç tabloları her yerde aynıdır; iki üyenin sonuçları doğrudan
karşılaştırılabilir ve test kümesine hiçbir adımda sızıntı olmaz (ortak değerlendirme protokolü).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_validate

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
N_TUNE = 20_000          # ayarlama örneklemi (hafta 12: örneklemde ara, tüm eğitimde yeniden değerlendir)
N_BINS = 10              # katmanlama için popülerlik dilimi sayısı
BASELINE = "Temel model (ortalama)"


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
    etiketi) tutulur. Geçersiz değerler (tempo = 0, time_signature = 0) eksik sayılır
    ve pipeline içinde doldurulur. Hiçbir kural veriden bir istatistik öğrenmez.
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


# ------------------------------------------------------- katmanlı + gruplu
def popularity_bins(y, n_bins=N_BINS):
    """Popülerliği eşit büyüklükte dilimlere ayırır (katmanlama etiketi)."""
    r = pd.Series(np.asarray(y)).rank(method="first")
    return pd.qcut(r, n_bins, labels=False).to_numpy()


_FOLD_CACHE = {}


class StratifiedGroupKFoldReg(StratifiedGroupKFold):
    """Regresyon için katmanlı ve gruplu k kat.

    Katmanlama popülerlik dilimlerine göre (her katta benzer hedef dağılımı), gruplama
    şarkıya göre (aynı şarkının kopyaları hep aynı katta). Aynı veri için katlar bir kez
    hesaplanıp önbellekte tutulur: her model tam olarak aynı katlarda değerlendirilir.
    """

    def split(self, X, y=None, groups=None):
        g = np.asarray(groups, dtype=str)
        key = (self.n_splits, self.shuffle, self.random_state, len(g),
               int(pd.util.hash_array(g).sum() % (2 ** 61)), float(np.asarray(y, float).sum()))
        if key not in _FOLD_CACHE:
            _FOLD_CACHE[key] = list(super().split(X, popularity_bins(y), g))
        yield from _FOLD_CACHE[key]


def cv_folds(n_splits=5):
    """Herkesin kullandığı katlar; fit/cross_validate çağrılarında groups=song verin."""
    return StratifiedGroupKFoldReg(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def split_data(d, n_splits=5, seed=RANDOM_STATE):
    """Katmanlı ve gruplu %80/%20 bölme (kaydetmeden): 5 katın ilki test kümesidir."""
    tr, te = next(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                  .split(d, popularity_bins(d[TARGET]), d["song"]))
    train, test = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
    assert not set(train["song"]) & set(test["song"]), "aynı şarkı iki tarafta!"
    return train, test


def make_split(d):
    """Bölmeyi yapar ve kaydeder (adım 3). Hangi parçanın hangi kümede olduğu depoda da saklanır."""
    train, test = split_data(d)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(SPLIT_DIR / "train.csv", index=False)
    test.to_csv(SPLIT_DIR / "test.csv", index=False)
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.concat([train[["track_id"]].assign(küme="eğitim"), test[["track_id"]].assign(küme="test")]) \
        .to_csv(RESULTS_DIR / "split_track_ids.csv", index=False)
    return train, test


def ensure_split():
    """Bölme dosyaları yoksa (adım 3 bu bilgisayarda çalışmadıysa) aynı bölmeyi yeniden üretir."""
    if not (SPLIT_DIR / "train.csv").exists():
        make_split(clean(load_raw())[0])


def load_train():
    """Model geliştirme için tek giriş noktası: test kümesini DÖNDÜRMEZ."""
    ensure_split()
    tr = pd.read_csv(SPLIT_DIR / "train.csv")
    return tr[FEATURES], tr[TARGET], tr["song"]


def load_train_frame():
    """Eğitim kümesinin tamamı (kimlik sütunları dahil): EDA kontrolleri ve sızıntı deneyleri için."""
    ensure_split()
    return pd.read_csv(SPLIT_DIR / "train.csv")


def load_tuning_sample(n=N_TUNE, seed=RANDOM_STATE):
    """Eğitim kümesinden şarkıya göre gruplu, sabit bir ayarlama örneklemi (hiperparametre aramaları için)."""
    X, y, g = load_train()
    if len(X) <= n:
        return X, y, g
    gss = GroupShuffleSplit(n_splits=1, train_size=n / len(X), random_state=seed)
    idx, _ = next(gss.split(X, groups=g))
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True), g.iloc[idx].reset_index(drop=True)


def load_test():
    """Yalnızca her üyenin son değerlendirmesinde (adım 9 ve 10), bir kez çağrılır."""
    ensure_split()
    te = pd.read_csv(SPLIT_DIR / "test.csv")
    return te[FEATURES], te[TARGET], te


# ------------------------------------------------------------ değerlendirme
SCORING = {"mae": "neg_mean_absolute_error",
           "rmse": "neg_root_mean_squared_error",
           "r2": "r2"}
METRICS = ["mae", "rmse", "r2"]


def metrics(y_true, y_pred):
    """Test metrikleri. Tahminler 0–100 aralığına kırpılır (popülerlik bu aralıkta)."""
    p = np.clip(y_pred, 0, 100)
    y_true = np.asarray(y_true)
    nz = y_true > 0
    return {"MAE": mean_absolute_error(y_true, p),
            "RMSE": root_mean_squared_error(y_true, p),
            "R2": r2_score(y_true, p),
            "MAE (popülerlik > 0)": mean_absolute_error(y_true[nz], p[nz]),
            "MAE (popülerlik = 0)": mean_absolute_error(y_true[~nz], p[~nz]) if (~nz).any() else np.nan}


def feature_counts(model, X, y, n=10_000):
    """(seçilen ham öznitelik sayısı, modele giren sütun sayısı) — ilk n satırda bir kez uydurularak."""
    steps = dict(model.steps)
    if "pre" not in steps:
        return np.nan, np.nan
    idx = np.random.default_rng(0).choice(len(X), min(n, len(X)), replace=False)
    head = model[:-1].fit(X.iloc[idx], y.iloc[idx])
    sel = steps.get("select")
    n_raw = len(sel.selected_) if hasattr(sel, "selected_") else len(steps["fe"].names_) if "fe" in steps else len(FEATURES)
    return n_raw, head.transform(X.iloc[:5]).shape[1]


def cv_summary(model, X, y, groups, name, subset="tüm öznitelikler", n_splits=5, n_jobs=-1):
    """Aynı katlarda MAE, RMSE, R² için ortalama ± standart sapma ve kat skorları (bir satır)."""
    res = cross_validate(model, X, y, groups=groups, cv=cv_folds(n_splits),
                         scoring=SCORING, n_jobs=n_jobs, return_train_score=True)
    row = {"model": name, "öznitelik kümesi": subset}
    for m in METRICS:
        s = res[f"test_{m}"] * (1 if m == "r2" else -1)
        row[f"{m}_mean"], row[f"{m}_sd"] = s.mean(), s.std()
        row[f"{m}_folds"] = json.dumps([round(float(v), 5) for v in s])
    row["train_rmse"] = (-res["train_rmse"]).mean()
    row["fit_time_s"] = res["fit_time"].mean()
    row["öznitelik sayısı"], row["sütun sayısı"] = feature_counts(model, X, y)
    return row


def fold_scores(row, metric="rmse"):
    return np.array(json.loads(row[f"{metric}_folds"]))


def save_results(rows, filename):
    """Sonuç satırlarını results/<filename> olarak kaydeder (ortak biçim)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / filename, index=False)


def load_results(pattern="cv_*.csv"):
    files = sorted(RESULTS_DIR.glob(pattern))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


# ------------------------------------------------- karşılaştırma ve test
def corrected_t(d, n_train, n_test):
    """Düzeltilmiş eşli t-testi (Nadeau ve Bengio, 2003; hafta 13).

    d: aynı katlardaki fark (ör. RMSE_B − RMSE_A; pozitif = A daha iyi). Katların eğitim
    kümeleri örtüştüğü için saf testin varyansı (1/k + n_test/n_train) çarpanıyla düzeltilir.
    """
    d = np.asarray(d, float); k = len(d); mean, var = d.mean(), d.var(ddof=1)
    t_naive = mean / np.sqrt(var / k) if var > 0 else np.inf
    t_corr = mean / np.sqrt((1 / k + n_test / n_train) * var) if var > 0 else np.inf
    return {"ort. fark": mean, "kazandığı kat": int((d > 0).sum()), "k": k,
            "saf p": 2 * stats.t.sf(abs(t_naive), df=k - 1),
            "düzeltilmiş p": 2 * stats.t.sf(abs(t_corr), df=k - 1)}


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=11, level=0.95):
    """Test metrikleri için bootstrap güven aralığı (hafta 13: 'bir kez test et, aralıkla raporla')."""
    y_true = np.asarray(y_true); p = np.clip(np.asarray(y_pred), 0, 100)
    rng = np.random.default_rng(seed); n = len(y_true); out = {"MAE": [], "RMSE": [], "R2": []}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        out["MAE"].append(mean_absolute_error(y_true[i], p[i]))
        out["RMSE"].append(root_mean_squared_error(y_true[i], p[i]))
        out["R2"].append(r2_score(y_true[i], p[i]))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {m: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for m, v in out.items()}


def evaluate_on_test(models, member):
    """Son modelleri tüm eğitim kümesinde eğitir ve test kümesinde BİR KEZ değerlendirir.

    models: {etiket: (pipeline, öznitelik kümesi)}. Sonuçlar results/test_<üye>.csv,
    tahminler results/test_preds_<üye>.csv dosyasına yazılır; adım 11 bunları okur, testi yeniden kullanmaz.
    """
    X, y, groups = load_train()
    Xte, yte, te = load_test()
    rows, preds = [], {"track_id": te["track_id"], TARGET: yte}
    for label, (model, subset) in models.items():
        t0 = time.perf_counter()
        model.fit(X, y, groups=groups) if hasattr(model, "members") else model.fit(X, y)
        p = model.predict(Xte)
        rows.append({"model": label, "öznitelik kümesi": subset, **metrics(yte, p),
                     "eğitim süresi (sn)": time.perf_counter() - t0})
        preds[label] = np.clip(p, 0, 100)
    save_results(rows, f"test_{member}.csv")
    pd.DataFrame(preds).to_csv(RESULTS_DIR / f"test_preds_{member}.csv", index=False)
    return pd.DataFrame(rows)


def result_table(cv_rows, test=None, baseline=BASELINE):
    """Hocanın istediği tek tablo: model, öznitelik kümesi (sayı), her ölçüt için ÇD ort ± ss,
    test skoru, eğitim süresi, eğitim–ÇD farkı. Her ölçütte en iyi değer ★ ile işaretlenir."""
    cv = pd.DataFrame(cv_rows).reset_index(drop=True)
    out = pd.DataFrame({"model": cv["model"]})
    cnt = cv.get("öznitelik sayısı", pd.Series([np.nan] * len(cv)))
    out["öznitelik kümesi (sayı)"] = [f"{s} ({int(c)})" if pd.notna(c) else s for s, c in zip(cv["öznitelik kümesi"], cnt)]
    best = {"mae": cv["mae_mean"].min(), "rmse": cv["rmse_mean"].min(), "r2": cv["r2_mean"].max()}
    for m, lab in [("mae", "ÇD MAE"), ("rmse", "ÇD RMSE"), ("r2", "ÇD R²")]:
        out[lab] = [f"{a:.3f} ± {b:.3f}" + (" ★" if np.isclose(a, best[m]) else "")
                    for a, b in zip(cv[f"{m}_mean"], cv[f"{m}_sd"])]
    out["eğitim RMSE"] = cv["train_rmse"].round(3)
    out["ÇD − eğitim RMSE"] = (cv["rmse_mean"] - cv["train_rmse"]).round(3)
    if baseline in set(cv["model"]):
        b = cv.loc[cv["model"] == baseline, "rmse_mean"].iloc[0]
        out["kuklaya göre RMSE kazancı %"] = ((1 - cv["rmse_mean"] / b) * 100).round(1)
    out["eğitim süresi (sn)"] = cv["fit_time_s"].round(2)
    if test is not None:
        t = pd.DataFrame(test).set_index(["model", "öznitelik kümesi"])
        tb = {"MAE": t["MAE"].min(), "RMSE": t["RMSE"].min(), "R2": t["R2"].max()}
        for m, lab in [("MAE", "test MAE"), ("RMSE", "test RMSE"), ("R2", "test R²")]:
            out[lab] = [(f"{t.loc[(mm, ss), m]:.3f}" + (" ★" if np.isclose(t.loc[(mm, ss), m], tb[m]) else ""))
                        if (mm, ss) in t.index else "—" for mm, ss in zip(cv["model"], cv["öznitelik kümesi"])]
    return out


def pick_simplest(rows, order):
    """Hafta 13: en iyi ÇD RMSE'ye düzeltilmiş t-testiyle istatistiksel olarak berabere olanlardan
    en basitini seçer. order: basitten karmaşığa model adları. Dönüş: (seçilen satır, tablo)."""
    df = pd.DataFrame(rows).reset_index(drop=True)
    best = df.loc[df["rmse_mean"].idxmin()]
    n_tr = 4 / 5; n_te = 1 / 5
    tests = []
    for _, r in df.iterrows():
        res = corrected_t(fold_scores(r) - fold_scores(best), n_tr, n_te) if r.name != best.name else \
            {"ort. fark": 0.0, "düzeltilmiş p": 1.0}
        tests.append({"model": r["model"], "öznitelik kümesi": r["öznitelik kümesi"], "ÇD RMSE": r["rmse_mean"],
                      "en iyiden fark": res["ort. fark"], "düzeltilmiş p": res["düzeltilmiş p"],
                      "berabere": res["düzeltilmiş p"] >= 0.05})
    t = pd.DataFrame(tests)
    rank = {m: i for i, m in enumerate(order)}
    tied = t[t["berabere"]].assign(_r=lambda x: x["model"].map(rank).fillna(99),
                                   _s=lambda x: (x["öznitelik kümesi"] == "tüm öznitelikler").astype(int))
    chosen = tied.sort_values(["_r", "_s", "ÇD RMSE"]).iloc[0]
    return df[(df["model"] == chosen["model"]) & (df["öznitelik kümesi"] == chosen["öznitelik kümesi"])].iloc[0], t


def choose_subset(rows, model, subset, full="tüm öznitelikler"):
    """Bir modelin tüm öznitelikler ve üye alt kümesi sürümlerinden birini seçer (hafta 13):
    alt küme daha iyiyse ya da düzeltilmiş t-testine göre berabereyse daha küçük olan alt küme seçilir."""
    df = pd.DataFrame(rows)
    r = df[df["model"] == model].set_index("öznitelik kümesi")
    a, s = r.loc[full], r.loc[subset]
    res = corrected_t(fold_scores(s) - fold_scores(a), 4, 1)       # pozitif: tüm öznitelikler daha iyi
    pick = subset if (s["rmse_mean"] <= a["rmse_mean"] or res["düzeltilmiş p"] >= 0.05) else full
    return pick, {"model": model, "tüm öznitelikler RMSE": a["rmse_mean"], "alt küme RMSE": s["rmse_mean"],
                  "fark (alt − tüm)": s["rmse_mean"] - a["rmse_mean"], "düzeltilmiş p": res["düzeltilmiş p"], "seçilen": pick}


# ------------------------------------------------------------- kayıt araçları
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
