# DijitalDenge — Ekran Süresi ve Dijital Yorgunluk Analizörü

![Python](https://img.shields.io/badge/Python-3.11%2B-0E5A63?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-TreeSHAP%20XAI-0B1418?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-CRISP--DM-10B981?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-228883?style=flat-square)
![Tests](https://img.shields.io/badge/Pytest-11%2F11%20Passing-10B981?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

> **Üniversite Veri Madenciliği Dersi Projesi** — Gerçek anket verisi (`n = 481`) üzerine kurulu, günlük hayatta doğrudan kullanılabilen ekran süresi ve dijital yorgunluk uygulaması.

---

## Bu Proje Ne İşe Yarıyor?

Gün içinde fark etmeden saatlerce telefona bakıyoruz; akşam olunca da odaklanmakta zorlanıyor, uykuya geç dalıyor ve kendimizi yorgun hissediyoruz. Çoğu zaman sorun yalnızca ekran başında geçen süre değil — **çalışırken bildirimlerle bölünmek**, **amaçsızca sosyal medyada gezinmek**, **başkalarıyla kendini kıyaslamak** ve **gece geç saatlere kadar ekrana bakmak**.

**DijitalDenge**, yalnızca karmaşık tablolar göstermek yerine kendi telefon kullanım alışkanlıklarını net biçimde görüp yönetmen için geliştirildi:

1. **Ekran süreni gir (veya CSV/JSON yükle):** iPhone *Ekran Süresi* ya da Android *Dijital Denge* verilerini 20 saniyede ekle.
2. **Gerçek etkisini gör:** *Odak Pili* skorunu, **yılda kaç tam gününü** sosyal medyada geçirdiğini ve günde 1,5 saat azaltarak kazanabileceğin kitap / spor süresini anında hesapla.
3. **Seni en çok neyin yorduğunu öğren:** XGBoost + TreeSHAP, dijital yorgunluk riskini en çok artıran alışkanlıklarını kişiye özel olarak göstersin.
4. **Somut adım at:** Uygulama süre limitlerini düşürerek riskinin kaç puan azaldığını canlı test et; sana özel **7 Günlük Detoks Planını** ve telefon takvimine eklenebilir **`.ics` Odak & Uyku Bloğunu** indir.

---

## Web Arayüzünden Kareler

### 1. Ana Panel — Odak Pili, 24 Saatlik Yük Ritmi ve Detoks Kazancı
Günlük ekran süren, 24 saatlik zihinsel yük zirven, yıllık kayıp gün hesabın ve uygulama bazlı yorgunluk yükün tek ekranda:

![Ana Panel](reports/figures/11_web_app_screenshot.png)

### 2. Ekran Süresi Bağlantısı & Hayat Etkisi
iPhone / Android uygulama dakikalarını ya da CSV/JSON dosyanı gir; bu tempoyla **yılda kaç tam günün** ekranda gittiğini ve geri kazanabileceğin zamanı gör:

![Ekran Süresi ve Hayat Etkisi](reports/figures/12_ui_screentime.png)

### 3. 30 Saniyelik Risk Testi & Canlı XGBoost TreeSHAP
*"Beni en çok hangi alışkanlığım yoruyor?"* sorusunun cevabı: Mercan çubuklar yorgunluğu artıran, yeşil çubuklar seni koruyan alışkanlıklarını canlı gösterir:

![Kişisel Risk Testi ve TreeSHAP](reports/figures/13_ui_risk_treeshap.png)

### 4. Uygulama Süre Bütçesi, 7 Günlük Detoks Planı & Takvim (.ics)
En çok kullandığın uygulamaların dakikasını kıs, yeni XGBoost riskini anında gör ve sana özel 7 günlük planı + `.ics` takvim hatırlatıcısını indir:

![7 Günlük Detoks Planı ve Süre Bütçesi](reports/figures/14_ui_detox_plan.png)

---

## Kullanılan Algoritmalar: Neden Seçtik, Ne Sağladı?

Bu projede tek bir modele güvenmek yerine dört farklı veri madenciliği yaklaşımını birlikte kullandık. Her birinin net bir görevi var:

| Algoritma | Neden Kullandık? (Amacı) | Sonucunda Ne Sağladı? |
| :--- | :--- | :--- |
| **XGBoost + Exact TreeSHAP** *(Ana Üretim Motoru)* | Günlük alışkanlıklardan yüksek dijital yorgunluk riskini (`%`) ve sürekli skoru (`1–5`) tahmin etmek; ayrıca modelin kararını kara kutudan çıkarıp kullanıcıya **kişiye özel** açıklamak. | Küçük örnekleme özel düzenlileştirme (`max_depth=1, T=150, λ=2`) ile tüm 7 model içinde **en yüksek Test PR-AUC (`0,840`)** ve **`0,851` Test ROC-AUC** verdi. TreeSHAP ile her kullanıcıya riskini artıran/azaltan alışkanlıkları canlı gösterebildik. |
| **Kıyas Modelleri** *(SVM, Random Forest, Logistic Regression, Gradient Boosting, MLP, Decision Tree, Ridge)* | Tek modele bağlı kalmamak, veri sızıntısı olmadan en adil kıyaslamayı yapmak (`5-Katlı Stratified CV`). | **SVM (`0,837 CV AUC`)** ve **Ridge (`0,689 CV RMSE`)** güçlü referans çizgisi sundu; **XGBoost (`0,833 CV AUC`, `0,692 CV RMSE`)** ise ağaç/boosting ailesinde 1. olup açıklanabilirliğiyle üretim motoru seçildi. |
| **K-Means Kümeleme (`k = 3`)** | Psikolojik sonuçlara hiç bakmadan kullanıcıları sadece günlük alışkanlıklarına göre doğal profillere ayırmak. | 3 belirgin kullanıcı personası çıktı: **Bilinçli & Dengeli** (%16,7 risk), **Pasif Gezgin** (%48,9 risk) ve **Kompulsif & Kıyaslamacı** (**%73,7 risk**, `Kruskal-Wallis p = 3,24e-31`). Sadece süre değil, *kıyaslama + dikkat bölünmesi* riski fırlatıyor. |
| **FP-Growth Birliktelik Kuralları** | Tek tek alışkanlıklar yerine **"hangi alışkanlıklar bir araya gelince risk katlanıyor?"** sorusunu yakalamak. | **197 somut risk kuralı** çıkardı (`Lift ≥ 1,25`, `Güven ≥ %65`). Örn: *Meşgulken bölünme + Sosyal kıyaslama + Amaçsız gezinme* birleşince yüksek yorgunluk olasılığı **%86,3** (`1,80x Lift`). |
| **Karşı-Olgusal (What-If) Simülasyon** | Sadece "riskin yüksek" demek yerine **"ne değiştirirsem ne kadar rahatlarım?"** sorusuna gerçek modelle cevap vermek. | Bildirim kapatma, süre kısma veya kısa video molası gibi adımların riski tam kaç puan düşürdüğünü hesaplayıp **7 Günlük Detoks Planı**na dönüştürdü. |

---

## Kısa Bilimsel Özet & Doğrulama

* **Veri Seti:** [Social Media and Mental Health Survey (Kaggle)](https://www.kaggle.com/datasets/souvikahmed071/social-media-and-mental-health) — sentetik olmayan **481 gerçek katılımcı**, 21 ham sütun.
* **Ölçek Güvenirliği:** 6 bilişsel/uyku yorgunluğu sorusundan oluşan hedef skorun iç tutarlılığı **Cronbach α = `0,827`**.
* **Sıfır Veri Sızıntısı (Zero Data Leakage):** Hiçbir psikolojik çıktı değişkeni model girdisine alınmaz; eğitim/test ayrımı (`%80 / %20`) tüm ölçeklendirme, eksik değer doldurma ve hiperparametre aramasından önce yapılır. Bu kural otomatik `pytest` testleriyle denetlenir.

### 7 Sınıflandırıcının Özeti (`Yüksek Yorgunluk ≥ 3,5`)
| Model | 5-Kat CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Doğruluk |
| :--- | :---: | :---: | :---: | :---: |
| **SVM (RBF)** *(CV Şampiyonu)* | **0,8374 ± 0,0310** | 0,8370 | 0,8270 | %79,38 |
| **XGBoost** *(Aktif Üretim Motoru)* | **0,8327 ± 0,0480** | **0,8511** | **0,8403** | %79,38 |
| **Random Forest** | 0,8289 ± 0,0490 | 0,8357 | 0,8167 | %79,38 |
| **Logistic Regression** | 0,8277 ± 0,0277 | 0,8523 | 0,8263 | **%81,44** |
| **Gradient Boosting** | 0,8249 ± 0,0628 | 0,8366 | 0,8245 | %79,38 |
| **MLP Neural Net** | 0,8003 ± 0,0484 | 0,8174 | 0,8122 | %73,20 |
| **Decision Tree** | 0,7972 ± 0,0586 | **0,8732** | 0,8314 | %75,26 |

<details>
<summary><b>Modelleme, TreeSHAP, K-Means ve FP-Growth Analiz Grafiklerini Aç</b></summary>

![7 Algoritma ROC ve PR Karşılaştırması](reports/figures/07_model_comparison_roc_pr.png)
![XGBoost Karmaşıklık Matrisi ve Global TreeSHAP](reports/figures/08_best_model_diagnostics.png)
![K-Means Segmentasyon](reports/figures/09_kmeans_clustering_analysis.png)
![FP-Growth Birliktelik Kuralları](reports/figures/10_association_rules_analysis.png)

</details>

---

## Bilgisayarında Nasıl Çalıştırırsın?

> **Not:** `data/` ve `models/` klasörleri halka açık repoda yer almaz (`.gitignore` ile hariç tutulmuştur). Aşağıdaki 3 adımla ham veriyi indirip modelleri birkaç saniyede yerelde üretebilirsin.

### 1. Kurulum
```bash
git clone https://github.com/Muhammed4477/dijitalYorgunluk-VeriMadenciligi.git
cd dijitalYorgunluk-VeriMadenciligi
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Veri Setini İndir ve Modelleri Eğit
```bash
mkdir -p data/raw
kaggle datasets download -d souvikahmed071/social-media-and-mental-health -p data/raw --unzip
python -m src.run_all
```

### 3. Web Uygulamasını Başlat
```bash
streamlit run app/streamlit_app.py
```

### 4. Testleri Çalıştır (11/11)
```bash
pytest -v
```

---

## Proje Yapısı

```text
dijitalYorgunluk-VeriMadenciligi/
├── app/streamlit_app.py            # 5 bölümlü web arayüzü (Panel, Ekran Süresi, Risk, Detoks, Bilim)
├── src/
│   ├── data_loader.py              # Veri yükleme, kalite denetimi ve sızıntısız temizleme
│   ├── features.py                 # Davranışsal öznitelik mühendisliği (HabitFeatureEngineer)
│   ├── train_classifier.py         # XGBoost + 6 sınıflandırıcı, 4 regresyon ve TreeSHAP XAI
│   ├── clustering.py               # K-Means kullanıcı segmentasyonu ve dışsal doğrulama
│   ├── association_rules.py        # FP-Growth birliktelik kuralları madenciliği
│   ├── predictor.py                # Canlı tahmin, TreeSHAP açıklama ve What-If simülasyonu
│   ├── screen_time.py              # Ekran Süresi (CSV/JSON), hayat etkisi ve 7 günlük .ics detoks planı
│   └── run_all.py                  # Tüm hattı tek komutla yeniden üreten giriş noktası
├── tests/                          # 11 otomatik veri, model, TreeSHAP, Ekran Süresi ve UI testi
├── reports/figures/                # Arayüz ekran görüntüleri ve yüksek çözünürlüklü analiz grafikleri
├── data/                           # (Yerel — .gitignore ile repoda gizli)
└── models/                         # (Yerel — .gitignore ile repoda gizli)
```

---

## Kaynaklar ve Not

* **Metodoloji:** Caner Erden, *Python ile Veri Madenciliği* (Kodlab) & CRISP-DM süreç modeli.
* **Veri Seti:** Souvik Ahmed (2022), *Social Media and Mental Health Survey*, Kaggle.
* **Uyarı:** Bu uygulama farkındalık ve akademik veri madenciliği amaçlı istatistiksel tahmin sunar; tıbbi veya psikolojik tanı yerine geçmez.
