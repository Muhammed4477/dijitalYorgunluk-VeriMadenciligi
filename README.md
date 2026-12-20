# Dijital Yorgunluk Madenciliği: Sosyal Medya Alışkanlıkları ve Risk Analizörü

![Python](https://img.shields.io/badge/Python-3.11%2B-5B4CE6?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-TreeSHAP%20XAI-4F46E5?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-10B981?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-SaaS%20Dashboard-3B82F6?style=flat-square)
![Course](https://img.shields.io/badge/Ders-Veri%20Madencili%C4%9Fi-1F4E79?style=flat-square)
![Methodology](https://img.shields.io/badge/Methodology-CRISP--DM-1F4E79?style=flat-square)
![Tests](https://img.shields.io/badge/Pytest-11%2F11%20Passing-10B981?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-646B70?style=flat-square)

> **Akademik Bağlam:** Bu proje, **Üniversite Veri Madenciliği dersi** kapsamında geliştirilmiş uçtan uca bir veri madenciliği ve dijital denge uygulamasıdır.

Gerçek anket verisine (`n = 481`) dayanan, **CRISP-DM** metodolojisiyle uçtan uca geliştirilmiş ve **XGBoost + Exact TreeSHAP** destekli, günlük hayatta doğrudan kullanılabilir bir **Dijital Denge & Ekran Süresi Stüdyosu**dur. Kullanıcılar telefonlarındaki **iPhone Ekran Süresi / Android Dijital Denge** dakikalarını veya CSV/JSON kayıtlarını girerek:
- **Zihinsel Pil (Odak Pili)** skorunu ve **XGBoost yüksek yorgunluk riskini** anında görür,
- Yılda **kaç tam gününü ekranda geçirdiğini** ve günde 1,5–2 saat kısarak **kaç kitap / spor antrenmanı / dil seviyesi** kazanabileceğini hesaplar,
- Canlı **Exact TreeSHAP** ile kendisini en çok yoran alışkanlığı keşfeder,
- Uygulama süre bütçesini simüle edip **kişiselleştirilmiş 7 Günlük Detoks Planı** ile telefon takvimine eklenebilir **`.ics` Odak & Uyku Bloğu** indirir.

---

## Uygulama Önizlemesi

Gece Petrol Yeşili / Okyanus Turkuazı atmosferik gradyan, 3 katmanlı cam **Odak Pili** kartı, 24 saatlik dikey spektrum grafiği ve yüzen beyaz Bento kartlarıyla tasarlanan 5 bölümlü arayüz (`Panel`, `Ekran Süresi`, `Risk & Test`, `Detoks Planı`, `Bilim & XGBoost`):

![DijitalDenge Web Uygulaması](reports/figures/11_web_app_screenshot.png)

---

## İçindekiler

1. [Proje Amacı ve Günlük Hayata Katkısı](#proje-amacı-ve-günlük-hayata-katkısı)
2. [Veri Seti ve Kalite Denetimi](#veri-seti-ve-kalite-denetimi)
3. [CRISP-DM Mimarisi ve Veri Sızıntısı Koruması](#crisp-dm-mimarisi-ve-veri-sızıntısı-koruması)
4. [Keşifsel Veri Analizi (EDA) Bulguları](#keşifsel-veri-analizi-eda-bulguları)
5. [Modelleme Sonuçları (Sınıflandırma & Regresyon)](#modelleme-sonuçları-sınıflandırma--regresyon)
6. [K-Means Kullanıcı Segmentasyonu](#k-means-kullanıcı-segmentasyonu)
7. [FP-Growth Birliktelik Kuralları](#fp-growth-birliktelik-kuralları)
8. [Proje Klasör Yapısı](#proje-klasör-yapısı)
9. [Kurulum ve Çalıştırma](#kurulum-ve-çalıştırma)
10. [Akademik Kaynaklar ve Etik Not](#akademik-kaynaklar-ve-etik-not)

---

## Proje Amacı ve Günlük Hayata Katkısı

Modern günlük yaşamda ekran süresinin artması yalnızca "kaç saat telefon kullanıldığı" ile açıklanamamakta; **meşgulken bildirimle dikkat bölünmesi**, **amaçsız kaydırma**, **kullanmayınca huzursuzluk** ve **sosyal kıyaslama baskısı** odaklanma, uyku kalitesi ve zihinsel yorgunluk üzerinde birleşik bir etki yaratmaktadır.

Bu proje dört temel veri madenciliği görevini tek bir üretim mimarisinde birleştirir:
* **Sınıflandırma:** Kullanıcının Yüksek Dijital Yorgunluk grubuna girme olasılığını (`%`) tahmin eder.
* **Regresyon:** 1.0–5.0 ölçeğinde sürekli Dijital Yorgunluk Skorunu öngörür.
* **Kümeleme (K-Means):** Gözetimsiz öğrenmeyle 3 belirgin dijital kullanıcı personası çıkarır.
* **Birliktelik Kuralları (FP-Growth):** Hangi platform ve alışkanlık kombinasyonlarının yüksek yorgunluk ve odaklanma zorluğuyla birlikte görüldüğünü nicel olarak (`Support`, `Confidence`, `Lift`) ortaya koyar.

---

## Veri Seti ve Kalite Denetimi

* **Kaynak:** [Social Media and Mental Health Survey — Souvik Ahmed (Kaggle)](https://www.kaggle.com/datasets/souvikahmed071/social-media-and-mental-health)
* **Özellik:** Sentetik/yapay olmayan, gerçek katılımcılardan Google Forms üzerinden toplanmış **481 kayıt × 21 ham sütun**.
* **İndirme (Ham veri ve eğitilmiş modeller repoda gizlidir; yerel çalıştırma için Kaggle üzerinden indirin):**
  ```bash
  mkdir -p data/raw
  kaggle datasets download -d souvikahmed071/social-media-and-mental-health -p data/raw --unzip
  ```

### Ham Veri Kalite Denetiminde Tespit Edilen Sorunlar ve Çözümleri
| Bulgu | Detay | Uygulanan Sızıntısız Çözüm |
| :--- | :--- | :--- |
| **Tekrar eden kayıt** | `0` birebir kopya (`1` aynı saniye zaman damgası iki farklı kişiye ait) | Veri kaybı yaşanmaması için tüm benzersiz katılımcılar korundu. |
| **Yaş anomalileri** | Satır 256: `91` yaşında `University Student`; Satır 382: `26.7` yaş | `26.7 → 27` yuvarlandı; `91` yaşı `NaN` işaretlenerek **yalnızca eğitim katmanı medyanıyla** doldurulmak üzere `Pipeline`'a bırakıldı. |
| **Çift modlu yaş (IQR tuzağı)** | Klasik `1.5×IQR` üst sınırı (`33.5`) 82 gerçek yetişkini hatalı eliyor | Bimodal dağılım *(18–26 genç + 45–50 çalışan zirvesi)* korunarak 34–69 yaş arası gerçek katılımcılar silinmedi. |
| **Serbest metin cinsiyet kirliliği** | 7 dağınık/boşluklu kayıt (`'Nonbinary '`, `'NB'`, `'There are others???'`) | 3 tutarlı kategoriye (`Female`, `Male`, `Other / Non-binary`) standartlaştırıldı. |
| **Kurum eksikleri ve yazım hatası** | 30 salt `'N/A'` satırı ve 10 adet `'Goverment'` yazım hatası | `'Government'` düzeltildi, `'N/A'` değerleri gerçek `NaN` yapıldı. |
| **Düz çizgi işaretleme (Straight-lining)** | 10 katılımcı tüm 12 Likert sorusuna aynı puanı vermiş | Silinmek yerine `is_straight_liner` ile işaretlenip duyarlılık analizinde test edildi. |

### Hedef Değişken Tasarımı ve Ölçek Güvenirliği
Veri seti nedensel sıraya uygun biçimde **Alışkanlık Girdileri** *(demografi, platformlar, günlük süre, amaçsız gezinme, meşgulken bölünme, huzursuzluk, kıyaslama, onay arayışı)* ve **Bilişsel/Uyku Yorgunluğu Çıktıları** *(genel dikkat dağınıklığı, kaygı, odaklanma zorluğu, çökkünlük, ilgi dalgalanması, uyku sorunları)* olarak ayrılmıştır:
* 6 çıktı göstergesinin ortalamasından oluşan **Dijital Yorgunluk Skoru** için iç tutarlılık güvenirliği **Cronbach's Alpha = `0.8271`** olarak ölçülmüştür.
* Sabit alan bilgisi eşiği (`≥ 3.5 / 5.0`) ile oluşturulan ikili hedef doğal olarak dengelidir: **231 Yüksek Risk (%48.02)** vs. **250 Düşük/Orta Risk (%51.98)**.

---

## CRISP-DM Mimarisi ve Veri Sızıntısı Koruması

```mermaid
flowchart LR
    A["Ham Anket Verisi<br/>(481 x 21)"] --> B["Deterministik Temizleme<br/>(NaN Korunur)"]
    B --> C["Stratified Split<br/>%80 Eğitim / %20 Test"]
    C --> D["Scikit-Learn Pipeline<br/>HabitFeatureEngineer + Imputer + Scaler/OHE"]
    D --> E["5-Fold Stratified CV<br/>7 Sınıflandırıcı (XGBoost Dahil) & 4 Regresyon"]
    E --> F["Holdout Test Değerlendirme<br/>& Exact XGBoost TreeSHAP XAI"]
    B --> G["Gözetimsiz K-Means<br/>(7 Alışkanlık Özelliği)"]
    B --> H["FP-Growth<br/>197 Risk Kuralı"]
    F --> I["Production Inference Engine<br/>(src/predictor.py)"]
    G --> I
    H --> I
    I --> J["Streamlit Web Uygulaması<br/>(app/streamlit_app.py)"]
```

**Sıfır Veri Sızıntısı (Zero Data Leakage) Garantisi:**
1. Hiçbir çıktı göstergesi (`sleep_issues`, `depressed_or_down`, `concentration_difficulty` vb.) model girdisine dahil edilmez; bu kural `tests/test_modeling.py` tarafından otomatik denetlenir.
2. Eğitim/test ayrımı (`384 / 97`) tüm ölçeklendirme, eksik değer doldurma ve hiperparametre optimizasyonundan **önce** yapılır.
3. Kazanan model yalnızca **5-Fold Stratified CV** skoruna göre seçilir; holdout test seti model seçimine dahil edilmez.

---

## Keşifsel Veri Analizi (EDA) Bulguları

* **En Güçlü Spearman Korelasyonları (`digital_fatigue_score` ile):**
  * Meşgulken sosyal medyadan dikkat dağılması: `ρ = +0.536` (`p = 3.70e-37`)
  * Kullanmayınca huzursuzluk: `ρ = +0.478` (`p = 7.66e-29`)
  * Sosyal kıyaslama sıklığı: `ρ = +0.458` (`p = 2.80e-26`)
  * Amaçsız gezinme: `ρ = +0.382` (`p = 3.47e-18`)
  * Günlük süre: `ρ = +0.380` (`p = 6.35e-18`)
  * Yaş: `ρ = -0.269` (`p = 2.05e-09`)
* **Hipotez Testleri:** Günlük kullanım süresi arttıkça dijital yorgunluk anlamlı biçimde artmaktadır (`Kruskal-Wallis H = 81.36, p = 4.37e-16`).
* **Platform Etkisi (Mann-Whitney U):** **TikTok (`+0.53, p = 1.53e-6`)**, **Instagram (`+0.53, p = 1.13e-6`)** ve **Snapchat (`+0.43, p = 2.31e-6`)** kullanıcılarında hem dijital yorgunluk hem de uyku sorunları anlamlı biçimde daha yüksek iken YouTube, Reddit, Twitter ve Pinterest için istatistiksel olarak anlamlı fark bulunmamıştır (`p > 0.23`).

![Spearman Korelasyon Matrisi](reports/figures/03_correlation_heatmap.png)

![Platform Bazlı Dijital Yorgunluk Farkları](reports/figures/06_platform_fatigue_comparison.png)

---

## Modelleme Sonuçları (Sınıflandırma & Regresyon)

### Sınıflandırma Performansı (`Yüksek Dijital Yorgunluk ≥ 3.5`)
| Algoritma | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Test Doğruluk | Brier Skoru |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF, C=0.1, γ=auto)** *(CV Şampiyonu)* | **0.8374 ± 0.0310** | 0.8370 | 0.8270 | 0.7872 | %79.38 | 0.1599 |
| **XGBoost (Regularized Hist, d=1, T=150)** *(Üretim Motoru)* | **0.8327 ± 0.0480** | **0.8511** | **0.8403** | 0.7727 | %79.38 | 0.1613 |
| **Random Forest** | 0.8289 ± 0.0490 | 0.8357 | 0.8167 | 0.7727 | %79.38 | 0.1718 |
| **Logistic Regression** | 0.8277 ± 0.0277 | 0.8523 | 0.8263 | **0.8043** | **%81.44** | 0.1581 |
| **Gradient Boosting** | 0.8249 ± 0.0628 | 0.8366 | 0.8245 | 0.7727 | %79.38 | 0.1668 |
| **MLP Neural Net** | 0.8003 ± 0.0484 | 0.8174 | 0.8122 | 0.7234 | %73.20 | 0.1749 |
| **Decision Tree** | 0.7972 ± 0.0586 | **0.8732** | 0.8314 | 0.7073 | %75.26 | **0.1474** |

* **XGBoost Üretim ve XAI Avantajı:** Küçük örneklemli tablo verisi için L1/L2 düzenlileştirilmiş (`max_depth=1, n_estimators=150, lr=0.06, reg_lambda=2.0`) **XGBoost**, tüm ağaç/boosting algoritmaları arasında en yüksek 5-Katlı CV skoruna (`0.8327`) ve tüm 7 model arasında en yüksek **Test PR-AUC (`0.8403`)** değerine ulaşmış; ayrıca yerleşik **Exact TreeSHAP** (`pred_contribs=True`) ile her kullanıcıya anlık açıklanabilir karar katkıları sunmaktadır.
* **XGBoost Global TreeSHAP En Etkili Faktörler:** 1. *Pasif & Kompulsif Alışkanlık İndeksi* (`%22.8`), 2. *Ekran Süresi × Dikkat Dağılması* (`%10.9`), 3. *Olumsuz Kıyaslama Yoğunluğu* (`%10.0`), 4. *Kullanmayınca Huzursuzluk* (`%9.7`), 5. *Sosyal Baskı & Onay İndeksi* (`%8.9`).
* **Duyarlılık Testi:** 10 straight-liner kayıt çıkarıldığında (`n = 471`) SVM `0.8292 ± 0.0246`, XGBoost ise `0.8242 ± 0.0254` 5-Fold Stratified CV ROC-AUC değerini korumuştur.

### Sürekli Skor Regresyonu (`1.0 – 5.0`)
| Algoritma | 5-Fold CV RMSE | Test RMSE | Test MAE | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression (α=150)** *(CV Şampiyonu)* | **0.6888** | **0.6744** | **0.5382** | **0.5274** |
| **XGBoost Regressor** *(Üretim Motoru)* | **0.6915** | 0.6952 | 0.5520 | 0.4978 |
| **Gradient Boosting Regressor** | 0.7036 | 0.6947 | 0.5555 | 0.4986 |
| **Random Forest Regressor** | 0.7042 | 0.6866 | 0.5394 | 0.5103 |

![Algoritma Karşılaştırması ROC ve PR Eğrileri](reports/figures/07_model_comparison_roc_pr.png)

![XGBoost Karmaşıklık Matrisi ve Global TreeSHAP Özellik Önemi](reports/figures/08_best_model_diagnostics.png)

---

## K-Means Kullanıcı Segmentasyonu

Hiçbir psikolojik çıktı değişkeni kullanılmadan yalnızca 7 alışkanlık özelliğiyle eğitilen `K-Means (k = 3)` modeli, dışsal yorgunluk doğrulamasında istatistiksel olarak çok güçlü bir risk ayrışması yakalamıştır (**Kruskal-Wallis H = 140.41, p = 3.24e-31**):

| Dijital Kullanıcı Personası | Kişi (%) | Ort. Süre | Sosyal Kıyaslama | Dışsal Ort. Yorgunluk | Yüksek Risk % | Ort. Uyku Sorunu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bilinçli & Dengeli Kullanıcı** | 156 (%32.4) | 1.92 s | 2.19 | **2.58 / 5** | **%16.7** | 2.66 |
| **Süresi Yüksek Pasif Gezgin** | 139 (%28.9) | **4.45 s** | 2.06 | **3.39 / 5** | **%48.9** | 3.35 |
| **Yüksek Riskli Kompulsif & Kıyaslamacı** | 186 (%38.7) | 4.19 s | **3.95** | **3.83 / 5** | **%73.7** | **3.54** |

> **Temel İçgörü:** *Pasif Gezgin* grubu günlük ortalama daha fazla vakit geçirse de (`4.45 saat`) sosyal kıyaslama ve onay baskısı düşük olduğu için orta riskte kalırken; yüksek sürenin **sosyal kıyaslama** ve **meşgulken bölünme** ile birleştiği grupta yüksek dijital yorgunluk oranı **%73.7**'ye ulaşmaktadır.

![K-Means Kullanıcı Segmentasyonu ve Dışsal Doğrulama](reports/figures/09_kmeans_clustering_analysis.png)

---

## FP-Growth Birliktelik Kuralları

`min_support = 0.12`, `min_confidence = 0.65`, `min_lift = 1.25` eşikleriyle **197 eyleme dönük risk kuralı** keşfedilmiştir:

| Öncül (Alışkanlık / Platform Kombinasyonu) | Sonuç | Destek | Güven | Lift |
| :--- | :--- | :---: | :---: | :---: |
| Meşgulken Sık Dikkat Dağılması + Sık Sosyal Kıyaslama + Yüksek Amaçsız Gezinme | Yüksek Dijital Yorgunluk | %13.1 | **%86.3** | **1.80x** |
| Genç Yetişkin (<25 Yaş) + Meşgulken Sık Dikkat Dağılması + Sık Sosyal Kıyaslama | Yüksek Dijital Yorgunluk | %12.9 | **%86.1** | **1.79x** |
| Instagram + Meşgulken Sık Dikkat Dağılması + Sık Sosyal Kıyaslama | Yüksek Dijital Yorgunluk | %14.3 | **%85.2** | **1.77x** |
| Snapchat + Sık Sosyal Kıyaslama | Yüksek Dijital Yorgunluk | %12.3 | **%83.1** | **1.73x** |
| Kullanmayınca Huzursuzluk + Meşgulken Sık Dikkat Dağılması | Yüksek Odaklanma Zorluğu | %13.9 | **%79.8** | **1.71x** |

![FP-Growth Birliktelik Kuralları Analizi](reports/figures/10_association_rules_analysis.png)

---

## Proje Klasör Yapısı

```text
dijitalYorgunluk-VeriMadenciligi/
├── .streamlit/
│   └── config.toml                 # Okyanus Turkuazı dijital denge tema yapılandırması
├── app/
│   └── streamlit_app.py            # 5 bölümlü DijitalDenge & Ekran Süresi web uygulaması
├── data/                           # (Yerel — .gitignore ile repoda gizli)
│   ├── raw/smmh.csv                # Ham Kaggle anket verisi (yerelde indirilir)
│   └── processed/smmh_clean.csv    # Temizlenmiş veri (src.run_all ile üretilir)
├── models/                         # (Yerel — .gitignore ile repoda gizli)
│   ├── xgb_classifier.joblib       # Eğitilmiş XGBoost sınıflandırma Pipeline'ı (TreeSHAP)
│   ├── xgb_regressor.joblib        # Eğitilmiş XGBoost regresyon Pipeline'ı
│   ├── best_classifier.joblib      # CV şampiyonu sınıflandırma Pipeline'ı (SVM)
│   ├── best_regressor.joblib       # CV şampiyonu regresyon Pipeline'ı (Ridge)
│   ├── kmeans_persona.joblib       # K-Means kümeleme Pipeline'ı + persona haritası
│   ├── model_metrics.json          # Tüm CV, Holdout test, ROC/PR ve TreeSHAP metrikleri
│   ├── clustering_summary.json     # K-Means değerlendirme & dışsal doğrulama
│   ├── association_rules.csv       # En güçlü 50 FP-Growth risk kuralı (tablo)
│   └── association_rules.json      # 197 FP-Growth risk kuralı (canlı eşleştirme)
├── reports/
│   ├── eda_summary.json            # Ham veri denetimi, kohort kırılımları ve hipotez testleri
│   └── figures/                    # 11 yüksek çözünürlüklü EDA, XGBoost ve UI görseli
├── src/
│   ├── config.py                   # Yollar, sütun eşlemeleri ve sabitler
│   ├── data_loader.py              # Veri yükleme, kalite denetimi ve temizleme
│   ├── eda.py                      # İstatistiksel testler ve EDA görselleştirmeleri
│   ├── features.py                 # Sızıntısız HabitFeatureEngineer, etiketleme ve ColumnTransformer
│   ├── train_classifier.py         # 7 sınıflandırıcı (XGBoost dahil) + 4 regresyon + TreeSHAP XAI
│   ├── clustering.py               # K-Means segmentasyon ve dışsal doğrulama
│   ├── association_rules.py        # FP-Growth birliktelik kuralı madenciliği
│   ├── predictor.py                # XGBoost tahmin motoru, canlı TreeSHAP ve What-If simülatörü
│   ├── screen_time.py              # Ekran Süresi (CSV/JSON) bağlantısı, hayat etkisi ve .ics detoks planlayıcı
│   └── run_all.py                  # Tek komutla tüm analizi yeniden üreten giriş noktası
├── tests/
│   ├── test_data_loader.py         # Veri kalitesi ve sızıntı koruma testleri
│   ├── test_modeling.py            # Özellik mühendisliği, XGBoost ve TreeSHAP testleri
│   ├── test_predictor.py           # Tahmin motoru ve 5 sayfalık Streamlit AppTest UI testi
│   └── test_screen_time.py         # Ekran Süresi ayrıştırma, hayat etkisi ve .ics takvim testleri
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın ve Sanal Ortamı Kurun
```bash
git clone https://github.com/Muhammed4477/dijitalYorgunluk-VeriMadenciligi.git
cd dijitalYorgunluk-VeriMadenciligi
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Veri Setini İndirin ve Modelleri Yerelde Üretin
> **Not:** `data/` ve `models/` klasörleri halka açık repoda yer almaz (`.gitignore` ile hariç tutulmuştur). Uygulamayı yerelde çalıştırmak için ham anket verisini `data/raw/smmh.csv` konumuna indirin ve veri madenciliği hattını çalıştırarak modelleri üretin:
```bash
mkdir -p data/raw
kaggle datasets download -d souvikahmed071/social-media-and-mental-health -p data/raw --unzip
python -m src.run_all
```

### 3. İnteraktif Web Uygulamasını Başlatın
Modeller yerelde üretildikten sonra web arayüzünü başlatabilirsiniz:
```bash
streamlit run app/streamlit_app.py
```

### 4. Birim ve Arayüz Testlerini Çalıştırın
```bash
pytest -v
```

---

## Akademik Kaynaklar ve Etik Not

* **Metodoloji & Ders Referansı:** Caner Erden, *Python ile Veri Madenciliği* (Kodlab Yayın Dağıtım) — Doğrusal/Lojistik Regresyon, Karar Ağaçları, K-Means Kümeleme ve Birliktelik Analizleri; CRISP-DM standart veri madenciliği süreç modeli.
* **Veri Seti:** Souvik Ahmed (2022), *Social Media and Mental Health Survey*, Kaggle (`souvikahmed071/social-media-and-mental-health`).
* **Sorumluluk Reddi:** Bu yazılım yalnızca akademik veri madenciliği analizi ve farkındalık amaçlı istatistiksel risk tahmini üretir; klinik, tıbbi veya psikolojik tanı yerine geçmez.
