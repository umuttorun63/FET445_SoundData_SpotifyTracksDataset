# 🎵 Spotify Tracks Dataset ile Popülerlik Skoru Tahmini (FET445)

Veri Madenciliği (FET445) dersi kapsamında hazırlanan bu projede, şarkıların ses özellikleri ve müzik türü kullanılarak Spotify'daki popülerlik skorunun (`popularity`, 0–100) **regresyon** yöntemleriyle tahmin edilmesi amaçlanmaktadır.

| Teslim | Dosya |
|---|---|
| Proje raporu | [`docs/OnurSengun_UmutTorun_23040101044_23040101063_SoundData_FET445_ProjectReport.pdf`](docs/OnurSengun_UmutTorun_23040101044_23040101063_SoundData_FET445_ProjectReport.pdf) |
| Sunum (PowerPoint) | [`docs/OnurSengun_UmutTorun_23040101044_23040101063_SoundData_FET445_Presentation.pptx`](docs/OnurSengun_UmutTorun_23040101044_23040101063_SoundData_FET445_Presentation.pptx) |
| Sunum videosu (MP4) | [`docs/OnurSengun_UmutTorun_23040101044_23040101063_SoundData_FET445_Presentation.mp4`](docs/OnurSengun_UmutTorun_23040101044_23040101063_SoundData_FET445_Presentation.mp4) |
| Sunum videosu (YouTube) | [https://youtu.be/ecTPd-FGet4](https://youtu.be/ecTPd-FGet4) |
| Proje önerisi | [`docs/OnurSengun_UmutTorun_23040101044_23040101063_SoundData_FET445_ProjectOutline.pdf`](docs/OnurSengun_UmutTorun_23040101044_23040101063_SoundData_FET445_ProjectOutline.pdf) |

## 👥 Ekip — SoundData

Ekip ortak bir veri temeli ve ortak bir değerlendirme protokolü kullanır; ardından her üye kendi modelleme yolunu izler (kukla → en az 2 temel → en az 2 topluluk modeli) ve kendi öznitelik seçim tekniğiyle kendi alt kümesini çıkarır. Tüm öznitelikler kümesi ortak referanstır.

| Ad Soyad | Öğrenci No | Notebook'lar | Öznitelik seçimi | Temel modeller | Topluluk modelleri |
|---|---|---|---|---|---|
| Umut Torun | 23040101063 | 1 · 2 · 6 · 7 · 9 | filtre: η² (korelasyon oranı) | Ridge, Lasso | LightGBM, Bagging |
| Onur Şengün | 23040101044 | 3 · 4 · 5 · 8 · 10 · 11 | sarmalayıcı: RFE | karar ağacı, k-NN | Random Forest, oylama, yığma |

Kukla model (eğitim ortalaması) ortaktır. Her üye kendi yazdığı notebook'ları depoya kendi hesabından yükler; ortak kod (`src/`) iki yolun aynı veri, aynı bölme ve aynı katlarla karşılaştırılabilmesini sağlar.

## 🎯 Araştırma Sorusu

> Bir şarkının ses özellikleri ve müzik türü kullanılarak, sanatçı bilinmeden, Spotify popülerlik skoru ne doğrulukla tahmin edilebilir?

**Başarı ölçütü:** kukla modele (eğitim ortalaması) göre test kümesinde MAE ve RMSE'de en az %20 iyileşme.

## 📊 Veri Seti

- **Kaynak:** M. Pandya, [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset), Kaggle, 2022 (Spotify Web API ile 114 tür için tür aramalarıyla toplanmış)
- **Lisans:** ODbL v1.0 (Kaggle sayfasında belirtildiği gibi)
- **Boyut:** 114.000 satır × 20 sütun (+ satır numarası). Ham veride bir satır bir **(parça, tür)** eşleşmesidir; `track_id` tekilleştirildiğinde **89.740** parça kalır.
- **Hedef:** `popularity` (0–100 tam sayı); parçaların %10,5'i tam olarak 0'dır.
- **Öznitelikler:** 15 ham (sayısal 10, kategorik 3, ikili 2) → ortak türetmeyle **20 öznitelik** (adım 5).
- **Dışarıda bırakılanlar:** `artists`, `album_name` (hedefi sızdırır: sanatçı/albüm popülerliği parça popülerliğinden türetilir), `track_id`, `track_name` (kimlik; yalnızca tekilleştirme ve gruplama için), dosyadaki satır numarası (toplanma sırasını taşır).
- Ayrıntılı veri sözlüğü: **adım 1**.

### Veriyi edinme
Veri dosyası depoda hazırdır: [`data/dataset.csv`](data/dataset.csv) (20 MB). Dosya, Kaggle sayfasındaki `dataset.csv` ile aynıdır ve ODbL v1.0 koşullarıyla, kaynağı belirtilerek paylaşılmıştır; yeniden indirmek isterseniz yukarıdaki Kaggle sayfasından **Download** ile indirip aynı yere koyun. Eğitim ve test dosyaları (`data/processed/`) ilk çalıştırmada aynı tohumla otomatik üretilir; hangi parçanın hangi kümede olduğu `results/split_track_ids.csv` dosyasındadır.

## ⚙️ Kurulum ve çalıştırma

```bash
git clone https://github.com/umuttorun63/FET445_SoundData_SpotifyTracksDataset.git
cd FET445_SoundData_SpotifyTracksDataset
python -m pip install -r requirements.txt
python -m jupyter lab          # ya da: python -m jupyter notebook
```
Notebook'ları `notebooks/` klasöründen, **adım sırasıyla** açıp **Kernel → Restart & Run All** ile çalıştırın. Google Colab'da çalıştırmak için depo klasörünü Drive'ınıza `MyDrive/FET445_SoundData_SpotifyTracksDataset` adıyla koyun; ilk hücre Drive'a kendisi bağlanır, kodda değişiklik gerekmez.

## 🧭 Proje adımları (notebook'lar)

Dosya adları proje yönergesindeki kurala uyar: her adda iki üyenin öğrenci numarası aynı sırayla yazılıdır. Notebook adı onu yazan üyenin adıyla başlar: `<AdSoyad>_23040101044_23040101063_SoundData_FET445_<adım>.ipynb`. Ortak dosyalar iki üyenin adıyla `docs/` klasöründedir.

| Adım | Notebook | İçerik | Ders haftası | Çıktı |
|---|---|---|---|---|
| 1 | `UmutTorun_…_1` | Veri seti, kaynak, lisans, veri sözlüğü (eksik %, rol, tahmin anı testi) | 1–2 | rapor §4 |
| 2 | `UmutTorun_…_2` | Keşifsel analiz ve veri tuzakları (tekrarlar, sızıntı, 0 yığılması) | 2 | rapor §5 |
| 3 | `OnurSengun_…_3` | Temizlik ve **katmanlı + gruplu** train/test bölmesi (bir kez) | 3, 13 | `data/processed/`, `split_track_ids.csv` |
| 4 | `OnurSengun_…_4` | Ortak protokol, ölçütler, kukla ve varsayılan modeller (**önce**), **kısmi sızıntı denetimi** (Deney A–D) | 3, 13 | `cv_before.csv`, `leakage_checks.csv` |
| 5 | `OnurSengun_…_5` | Ortak öznitelik türetme, model ailelerine göre ön işleme, ablasyon | 3 | `cv_ablation.csv` |
| 6 | `UmutTorun_…_6` | Umut'un seçim yolu: **filtre (η²)** | 4 | `feature_selection_umut.json` |
| 7 | `UmutTorun_…_7` | Umut'un temel modelleri: Ridge, Lasso | 9 | `cv_umut_base.csv` |
| 8 | `OnurSengun_…_8` | Onur'un seçim yolu: **sarmalayıcı (RFE)**; temel modeller: karar ağacı, k-NN | 4, 5, 11 | `feature_selection_onur.json`, `cv_onur_base.csv` |
| 9 | `UmutTorun_…_9` | Umut'un toplulukları: LightGBM (GridSearchCV + **Optuna**), Bagging; **Umut'un tablosu + test** | 11–12 | `cv_umut_ensemble.csv`, `test_umut.csv` |
| 10 | `OnurSengun_…_10` | Onur'un toplulukları: Random Forest (GridSearchCV + **Optuna**), oylama, yığma; **Onur'un tablosu + test** | 11–12 | `cv_onur_ensemble.csv`, `test_onur.csv` |
| 11 | `OnurSengun_…_11` | **Zorunlu ekip tablosu**, düzeltilmiş eşli t-testi, bootstrap aralığı, hata analizi (sürüm analizi dahil), permütasyon önemi, literatür | 13 | `team_table.csv`, `paired_tests.csv`, `environment.json` |

Bağımlılıklar: 3 → (4, 5, 6, 7, 8) · 6 → 7 → 9 · 8 → 10 · (9, 10) → 11. Adım 1 ve 2 bağımsızdır. Bölme dosyaları yoksa herhangi bir notebook bunları aynı tohumla otomatik üretir.

## 🧱 Ortak kod (`src/`)

| Dosya | İçerik |
|---|---|
| `soundata.py` | veri, temizlik, katmanlı ve gruplu bölme, ortak katlar, metrikler, sonuç tablosu, düzeltilmiş t-testi, bootstrap, tek seferlik test |
| `preprocess.py` | ortak öznitelik türetme; üyelerin seçicileri (`Eta2Selector`, `RFESelector`); aileye göre ön işleme |
| `models.py` | tüm modellerin pipeline tanımı: `fe → select → pre → model` (`make_model`, `make_tuned`) |
| `tuning.py` | GridSearchCV ve Optuna (TPE + MedianPruner) yardımcıları |
| `ensemble.py` | kat dışı tahminler, ağırlıklı oylama, yığma, aynı katlarda topluluk ÇD'si |

## ✅ Ortak değerlendirme protokolü (sızıntısız)

- **Bölme:** test kümesi (%20) adım 3'te **popülerlik dilimlerine göre katmanlı, şarkıya göre gruplu** ayrılır (`StratifiedGroupKFold`, `random_state=42`).
- **Test bir kez:** her üye yalnızca kendi yolunun sonunda (Umut adım 9, Onur adım 10), son modellerini testten önce seçip **bir kez** test eder; adım 11 kaydedilen test tahminlerini okur.
- **Karşılaştırma:** eğitim kümesinde **aynı 5 katlı katmanlı ve gruplu ÇD**; ortalama ± standart sapma ve kat skorları.
- **Ölçütler:** **RMSE (birincil)**, MAE, R²; ayrıca popülerliği 0 olan/olmayan parçalar için MAE. MAPE, popülerliği 0 olan parçalarda tanımsız olduğu için kullanılmaz.
- **Ayarlama:** 20.000 parçalık gruplu ayarlama örnekleminde, 3 katlı ÇD ile GridSearchCV ve Optuna; seçilen ayarlar tüm eğitimde yeniden değerlendirilir.
- **Pipeline:** türetme, öznitelik seçimi, doldurma, ölçekleme ve kodlama her katmanda yalnızca eğitim kısmından öğrenilir.
- **Seçim kuralı (hafta 13):** en iyiyle **düzeltilmiş eşli t-testine** (Nadeau ve Bengio) göre berabere olanlardan en basit model ve en küçük öznitelik kümesi; test skoru **bootstrap %95 aralığıyla** raporlanır.
- **Kısmi sızıntı denetimi (adım 4):** rastgele ↔ gruplu bölme; tüm veriden ↔ katman içinde sanatçı ve albüm ortalaması; tek başına "fazla iyi" öznitelik taraması; dosyadaki satır sırasının (tür aramasındaki gelme sırası) bilgi taşıyıp taşımadığı.

## 📈 Sonuçlar

Tüm modeller aynı 5 katlı katmanlı ve gruplu ÇD'de (eğitim kümesi, 71.792 parça) ve aynı test kümesinde (17.948 parça, bir kez) değerlendirildi. Ayrıntılar: `results/team_table.csv`, adım 9, 10 ve 11.

| Üye | Seçim yolu | Model | ÇD RMSE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|
| ortak | — | Kukla (ortalama) | 20,58 ± 0,01 | 17,23 | 20,57 | 0,000 |
| Umut | tüm öznitelikler | Ridge | 16,92 ± 0,08 | 12,12 | 16,93 | 0,323 |
| Umut | tüm öznitelikler | Lasso | 16,92 ± 0,08 | 12,10 | 16,93 | 0,323 |
| Umut | tüm öznitelikler | LightGBM | 16,56 ± 0,12 | 11,87 | 16,48 | 0,359 |
| Umut | tüm öznitelikler | Bagging | 16,61 ± 0,10 | 11,64 | 16,53 | 0,354 |
| Onur | RFE (5 öznitelik) | Karar ağacı | 17,00 ± 0,08 | 12,17 | 17,03 | 0,315 |
| Onur | RFE (5 öznitelik) | k-NN | 17,14 ± 0,09 | 12,30 | 17,06 | 0,312 |
| Onur | tüm öznitelikler | Random Forest | 16,62 ± 0,11 | 11,74 | 16,59 | 0,350 |
| Onur | üyelerinki | Oylama (RF + LightGBM) | 16,51 ± 0,11 | 11,77 | 16,46 | 0,360 |
| **Onur** | **üyelerinki** | **Yığma (RF + LightGBM)** | **16,47 ± 0,12** | **11,49** | **16,41** | **0,364** |

- **En iyi:** yığma — test RMSE 16,41 (%95 GA 16,18–16,63), MAE 11,49 (11,31–11,66). Kuklaya göre MAE %33,3, RMSE %20,2 iyileşme: **başarı ölçütü karşılandı** (RMSE'de sınırda).
- Yığma, en iyi tek model LightGBM'i aynı 5 katın 5'inde geçiyor (düzeltilmiş t-testi p = 0,002); ağaç toplulukları Ridge'den belirgin iyi (p < 0,001); RF ve Bagging, Ridge ve Lasso berabere.
- **Kısmi sızıntı denetimi (adım 4):** rastgele bölme R²'yi 0,25 → 0,33, tüm veriden sanatçı ortalaması 0,32 → 0,81, albüm ortalaması 0,88'e çıkarıyor; dosyadaki satır sırası (tür içi Spearman ρ medyanı −0,45) R²'yi 0,32 → 0,38'e çıkarıyor. Hiçbiri modellerde kullanılmadı.
- **Hatanın kaynağı:** birden fazla sürümü olan şarkılar test parçalarının %15'i ama toplam karesel hatanın %39'u (R² 0,01); tek sürümlü şarkılarda R² 0,45.
- **En belirleyici öznitelik:** tür (permütasyon önemi +5,6 RMSE); ses özniteliklerinin her biri ≤ +0,17.

## 📁 Depo yapısı

```
FET445_SoundData_SpotifyTracksDataset/
├── data/          # dataset.csv (veri seti)
├── docs/          # proje önerisi, final raporu (PDF), sunum (.pptx) ve sunum videosu (.mp4)
├── notebooks/     # 11 adımın notebook'ları
├── results/       # ÇD sonuçları, seçimler, en iyi parametreler, test sonuçları (CSV/JSON)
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
7. S. Jiang, "Predicting Music Popularity: A Machine Learning Approach Using Spotify Data," *MLSCM*, SciTePress, ss. 324–328, 2024.
8. M. Interiano vd., "Musical trends and predictability of success in contemporary songs in and out of the top charts," *Royal Society Open Science*, c. 5, sy. 5, 171274, 2018.
9. S. Kapoor ve A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, c. 4, sy. 9, 100804, 2023.
10. C. Nadeau ve Y. Bengio, "Inference for the generalization error," *Machine Learning*, c. 52, ss. 239–281, 2003.
