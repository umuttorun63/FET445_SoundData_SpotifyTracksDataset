# 🎵 Spotify Tracks Dataset ile Popülerlik Skoru Tahmini (FET445)

Veri Madenciliği (FET445) dersi kapsamında hazırlanan bu projede, şarkıların ses özellikleri ve müzik türü kullanılarak Spotify'daki popülerlik skorunun (`popularity`, 0–100) **regresyon** yöntemleriyle tahmin edilmesi amaçlanmaktadır.

📄 **Proje önerisi:** [`docs/SoundData_FET445_ProjectOutline.pdf`](docs/SoundData_FET445_ProjectOutline.pdf)

## 👥 Ekip — SoundData

| Ad Soyad | Öğrenci Numarası | Adımlar (notebook) | Modeller |
|---|---|---|---|
| Umut Torun | 23040101063 | 1 · 2 · 6 · 7 · 9 | Ridge, Lasso, LightGBM |
| Onur Şengün | 23040101044 | 3 · 4 · 5 · 8 · 10 · 11 | Karar ağacı, Random Forest, oylama ve yığma |

Her üye farklı model ailesi üzerinde çalışır ve kendi yazdığı notebook'ları depoya kendi hesabından yükler. Ortak kod (`src/`) iki üyenin sonuçlarının aynı veri, aynı bölme ve aynı katmanlarla karşılaştırılabilmesini sağlar.

## 🎯 Araştırma Sorusu

> Bir şarkının ses özellikleri ve müzik türü kullanılarak, sanatçı bilinmeden, Spotify popülerlik skoru ne doğrulukla tahmin edilebilir?

**Başarı ölçütü:** temel modele (eğitim ortalaması) göre test kümesinde MAE ve RMSE'de en az %20 iyileşme.

## 📊 Veri Seti

- **Kaynak:** M. Pandya, [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset), Kaggle, 2022 (Spotify Web API ile 114 tür için tür aramalarıyla toplanmış)
- **Lisans:** Kaggle sayfasında belirtildiği gibi (CC0: Public Domain)
- **Boyut:** 114.000 satır × 20 sütun (+ satır numarası). Ham veride bir satır bir **(parça, tür)** eşleşmesidir; `track_id` tekilleştirildiğinde **89.740** parça kalır.
- **Hedef:** `popularity` (0–100 tam sayı); parçaların yaklaşık %10,5'i tam olarak 0'dır.
- **Öznitelikler (15):** sayısal (10) `duration_ms`, `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo` · kategorik (3) `track_genre`, `key`, `time_signature` · ikili (2) `explicit`, `mode`
- **Girdi olarak kullanılmayanlar:** `track_id`, `artists`, `album_name`, `track_name` — yalnızca tekrarları bulmak ve gruplu bölme için kullanılır (sanatçı bilgisi cevabı ezberletir, bkz. adım 2).
- Ayrıntılı veri sözlüğü: **adım 1**.

### Veriyi edinme
1. Kaggle sayfasından **Download** ile `dataset.csv` dosyasını indirin.
2. `data/dataset.csv` olarak kaydedin. Veri dosyası ve `data/processed/` depoya yüklenmez (`.gitignore`).

## ⚙️ Kurulum

```bash
git clone https://github.com/umuttorun63/FET445_SoundData_SpotifyTracksDataset.git
cd FET445_SoundData_SpotifyTracksDataset
python -m pip install -r requirements.txt        # numpy, pandas, scikit-learn, lightgbm, optuna, matplotlib, seaborn, jupyterlab
python -m jupyter lab
```
Google Colab'da çalışırken her notebook'un ilk hücresindeki Drive satırlarının başındaki `#` işaretini kaldırın.

## 🧭 Proje adımları (notebook'lar)

Notebook'lar **adım sırasıyla** çalıştırılır. Dosya adları yönergeye uygundur: `<AdSoyad>_<ÖğrenciNo>_SoundData_FET445_<adım>.ipynb`.

| Adım | Notebook | İçerik | Ders haftası | Çıktı |
|---|---|---|---|---|
| 1 | `UmutTorun_…_1` | Veri seti, kaynak, lisans, ayrıntılı veri sözlüğü | 1–2 | rapor §4 |
| 2 | `UmutTorun_…_2` | Keşifsel analiz ve veri tuzakları (tekrarlar, sızıntı, 0 yığılması) | 2 | rapor §5 |
| 3 | `OnurSengun_…_3` | Temizlik ve şarkıya göre gruplu train/test bölmesi (bir kez) | 3 | `data/processed/` |
| 4 | `OnurSengun_…_4` | Değerlendirme tasarımı, varsayılan modeller (**önce**) ve **kısmi sızıntı denetimi** (3 deney) | 3, 5–6 | `cv_before.csv`, `leakage_checks.csv` |
| 5 | `OnurSengun_…_5` | Öznitelik mühendisliği, model ailelerine göre ön işleme, ablasyon | 3 | `cv_ablation.csv` |
| 6 | `UmutTorun_…_6` | Öznitelik seçimi (filtre, gömülü) ve dürüst karşılaştırma | 4 | `feature_selection.json` |
| 7 | `UmutTorun_…_7` | Doğrusal modeller: Ridge ve Lasso | 8–9 | `cv_ridge_lasso.csv` |
| 8 | `OnurSengun_…_8` | Karar ağacı ve Random Forest (GridSearchCV + Optuna) | 11–12 | `cv_tree_rf.csv` |
| 9 | `UmutTorun_…_9` | LightGBM (erken durdurma, GridSearchCV + Optuna) | 12 | `cv_lightgbm.csv` |
| 10 | `OnurSengun_…_10` | Topluluk: ağırlıklı oylama ve yığma | 12 | `cv_ensemble.csv` |
| 11 | `OnurSengun_…_11` | Önce/sonra, tek seferlik test, hata analizi, permütasyon önemi | 12 | `test_results.csv`, rapor §9 |

Bağımlılıklar: adım 3 → 4, 5, 6, 7, 8, 9 · adım 7, 8, 9 → 10 → 11. Adım 1 ve 2 bağımsızdır.

## 🧱 Ortak kod (`src/`)

| Dosya | İçerik |
|---|---|
| `soundata.py` | veri yükleme, temizlik, gruplu bölme, ayarlama örneklemi, GroupKFold, metrikler, sonuç kaydı |
| `preprocess.py` | türetilmiş öznitelikler; model ailelerine göre ön işleme (`pre_linear`, `pre_tree`, `pre_boost`) |
| `models.py` | tüm modellerin pipeline tanımı (`make_model`, `make_tuned`) |
| `tuning.py` | GridSearchCV ve Optuna (TPE + MedianPruner) yardımcıları |
| `ensemble.py` | gruplu kat dışı tahminler, ağırlıklı oylama, gruplu yığma |

## ✅ Değerlendirme kuralları (sızıntısız)

- Test kümesi (%20) adım 3'te **sanatçı + şarkı adına göre gruplu** ayrılır (`GroupShuffleSplit`, `random_state=42`) ve yalnızca adım 11'de **bir kez** kullanılır.
- Model karşılaştırması: eğitim kümesinde **5 katlı GroupKFold**, ortalama ± standart sapma.
- Hiperparametre aramaları: eğitimden alınan 20.000 parçalık gruplu **ayarlama örnekleminde**, 3 katlı GroupKFold; seçilen ayarlar tüm eğitimde yeniden değerlendirilir.
- Doldurma, ölçekleme, kodlama ve öznitelik seçimi her zaman **pipeline içinde**, her katmanda yalnızca eğitim kısmından öğrenilir.
- **Kısmi sızıntı denetimi (adım 4):** rastgele ↔ gruplu bölme, tüm veriden ↔ katman içinde hesaplanan sanatçı ortalaması, tek başına "fazla iyi" öznitelik taraması. Beklenmedik bir skor sıçraması önce sızıntı şüphesi olarak incelenir.
- Metrikler: **MAE, RMSE (ana metrik), R²**; ayrıca popülerliği 0 olan ve olmayan parçalar için ayrı MAE.

## 📁 Depo yapısı

```
FET445_SoundData_SpotifyTracksDataset/
├── data/          # dataset.csv buraya konur (depoya yüklenmez)
├── docs/          # proje önerisi ve final raporu (PDF)
├── notebooks/     # 11 adımın notebook'ları
├── results/       # ÇD sonuçları, en iyi parametreler, test sonuçları (CSV/JSON)
├── src/           # ortak Python kodu
├── requirements.txt
└── README.md
```

## 📚 Kaynakça

1. M. Pandya, "Spotify Tracks Dataset," Kaggle, 2022. Erişim: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
2. F. Pedregosa vd., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, c. 12, ss. 2825–2830, 2011.
3. L. Breiman, "Random Forests," *Machine Learning*, c. 45, ss. 5–32, 2001.
4. G. Ke vd., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," *NeurIPS*, c. 30, ss. 3146–3154, 2017.
5. T. Akiba vd., "Optuna: A Next-generation Hyperparameter Optimization Framework," *KDD*, ss. 2623–2631, 2019.
6. D. H. Wolpert, "Stacked Generalization," *Neural Networks*, c. 5, sy. 2, ss. 241–259, 1992.
