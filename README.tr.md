# Günlük MAIAC AOD rekonstrüksiyonu

Bu depo 2003–2025 dönemi için 0,05° çözünürlüklü günlük AOD₅₅₀ ürününü hazırlayan kodu ve deney ayarlarını içerir. Çalışma MODIS Terra/Aqua MAIAC gözlemlerini, uydu geçiş saatlerine hizalanan CAMS EAC4 ve ERA5 alanlarını ve AERONET V3 Seviye 2.0 yer ölçümlerini kullanır.

Bu araştırma, İstanbul Teknik Üniversitesi Bilimsel Araştırma Projeleri (BAP) birimi tarafından MDK-2026-49382 numaralı proje kapsamında ve Türkiye Bilimsel ve Teknolojik Araştırma Kurumu (TÜBİTAK) tarafından 1002-A Hızlı Destek Programı kapsamında (Proje No. 126Y517) desteklenmiştir.

## Çalışmanın ölçeği

- 23 yıllık Terra ve Aqua gözlemlerinde **420.034 MAIAC granülü** ve **26,18 milyar grid kaydı** işlendi. Grid kayıtları nominal uydu geçişlerine ait. [Veri hazırlığı](docs/01-prepare-inputs.md)
- Model geliştirme aşamasında **222,47 milyon aday eğitim satırı** hazırlandı. Yayımlanan RF modeli 5.100 güne yayılan **5.222.400 satırla** eğitildi. [Deney tasarımı](docs/02-build-benchmark.md)
- Örnekleme yöntemleri ve coğrafi test alanları **284 Random Forest eğitimi ve 900 mekânsal füzyon konfigürasyonu** ile değerlendirildi. [Model deneyleri](docs/03-compare-models.md)
- **0,05° çözünürlükte 8.401 günlük grid** üretildi. Her günlük dosya 1,6 milyon hücre içeriyor. Tam arşiv **13,44 milyar hücre-gün** kapsıyor. [Günlük arşiv](docs/05-produce-archive.md)

## Ana deney sonuçları

Bağımsız **2022–2025** testinde RF–SF, gerçek veri boşluklarından aktarılan maskelerle sınanan MAIAC gözlemlerinde önceden belirlenmiş altı yöntem arasında en düşük RMSE’yi verdi. RMSE, **CAMS EAC4’e göre %32,5**, **tek başına çalışan aynı artık RF modeline göre %20,5** daha düşüktü. [Bağımsız doğrulama tasarımı](docs/04-calibrate-and-test.md)

| Test grubu | RF–SF | CAMS referansı |
| --- | ---: | ---: |
| Gerçek boşluk desenleriyle maskelenen MAIAC gözlemleri | **0,1077** | 0,1594 |
| En yakın geçerli uydu gözlemine 100 km’den uzak MAIAC hedefleri | **0,1156** | 0,1305 |
| Gerçek MAIAC boşluklarında AERONET ölçümleri | 0,1014 | **0,0961** |
| Boşluk içeren günlük ürünün AERONET karşılaştırması | 0,0977 | **0,0833** |

MAIAC testinde maskelenen uydu gözlemleri, AERONET testinde ise bağımsız yer ölçümleri referans alındı. Mekânsal füzyonun ağırlığı 25 km’de sıfıra indiği için 100 km ötesindeki değerler artık RF tahminidir. Günlük CAMS karşılaştırması geçerli MAIAC gözlemlerini koruyup boşlukları CAMS ile doldurur. [Düşük ve yüksek AOD sonuçları](#başka-bir-bölgede-kullanım)

Kendi Earthdata, ADS ve CDS erişimini bir kez yapılandırdıktan sonra bir gün seç:

```sh
python scripts/run_selected_day.py --date 2022-03-18 --plot
```

Komut çalışma bölgesinin gereken verilerini indirir, eğitilmiş RF–SF modelini çalıştırır ve günlük NetCDF ile dört panelli PNG üretir. [Kurulum ve tek günlük üretim](docs/05-produce-archive.md#run-one-day).

18 Mart 2022 örneğini bir NetCDF okuyucusunda açarak AOD alanlarını ve Terra/Aqua geçişlerini inceleyebilirsin. [Örnek NetCDF’yi indir (42,6 MB)](https://github.com/yigitalp-kara/MAIAC-AOD-GapFill/releases/download/sample-2022-03-18/day_2022-03-18.nc).

Bulutlar ve kalite filtreleri, günlük MAIAC AOD haritalarında bir aerosol tabakasının bir kısmını görünmez kılabilir. RF–SF, geçerli uydu gözlemlerini koruyarak kalan boşlukları CAMS, ERA5 ve erişilebilen yakın MAIAC gözlemleriyle tahmin eder. Böylece aerosol dağılımını birbirini izleyen günlerde daha kesintisiz takip etmek mümkün olur.

## Başka bir bölgede kullanım

**RF–SF, Brezilya gibi yeni bölgelere uyarlanabilir.** Bölgenin gridini ve MAIAC karolarını belirle, CAMS ve ERA5 verilerini yerel uydu geçişlerine hizala ve RF’yi bölgedeki MAIAC gözlemleriyle eğit. Modeli eğitim dışında tutulan yıllar ve bölgelerle, ayrıca yerel AERONET ölçümleriyle sınayabilirsin. Yayımlanan model enlem ve boylamı kullanıyor. Tek günlük hazır üretim komutu çalışmanın özgün alanı için ayarlı.

2022–2025 testinde hata, AOD düzeyine ve kullanılan referansa göre değişti. Aşağıdaki RMSE değerleri her satırda aynı örnekler üzerinden karşılaştırılıyor.

| Test grubu | RF–SF | CAMS EAC4 |
| --- | ---: | ---: |
| Gerçek uydu boşlukları, AERONET AOD ≤ 0,2 | 0,0618 | 0,0689 |
| Gerçek uydu boşlukları, AERONET AOD > 0,8 (134 eşleşme) | 0,7105 | 0,6533 |
| Aktarılan maskelerle gizlenen MAIAC gözlemleri, AOD > 0,8 | 0,8022 | 1,0143 |

AERONET AOD ≤ 0,2 grubunda ortalama işaretli sapma RF–SF için +0,0313, CAMS için +0,0148 oldu. Yeni bir bölgede düşük AOD, yüksek AOD ve yerel olaylar için hem sapmayı hem RMSE’yi ayrı değerlendirmek gerekir. [Bölgesel uyarlama adımları, coğrafi testler ve kaynaklar](docs/07-adapt-to-new-regions.md).

Ana sayfadaki üç örnekte MAIAC, CAMS ve RF–SF ürünü aynı AOD renk ölçeğinde gösteriliyor. Geçiş panelinde Terra turuncu, Aqua mor, iki uydunun ortak kapsaması pembe. [Üç örnek güne bak](README.md#three-daily-examples).

1. [Veri ve uydu geçişleri](docs/01-prepare-inputs.md). MAIAC arşivinin kapsamı, Terra/Aqua geçişleri ve UTC hizalama.
2. [Deney tasarımı ve maskeler](docs/02-build-benchmark.md). Geliştirme, model seçimi, kalibrasyon ve test yılları. Gerçek veri boşluklarından üretilen maskeler, coğrafi ayırımlar ve destek mesafeleri.
3. [Model deneyleri ve seçim](docs/03-compare-models.md). RF ve mekânsal füzyon deneyleri, eşleştirilmiş hata ve çalışma süresi karşılaştırmaları.
4. [Kalibrasyon ve bağımsız test](docs/04-calibrate-and-test.md). Altı önceden belirlenmiş model, AERONET karşılaştırmaları, aerosol olayları ve tahmin aralıkları.
5. [Günlük NetCDF üretimi](docs/05-produce-archive.md). Birleştirilmiş AOD, Terra/Aqua katmanları ve hücre bazında kaynak bilgisi.
6. [Grafikler ve sonuç tabloları](docs/06-recreate-figures.md). Tüm adayların Taylor diyagramları, sıralamalar, değişken önemleri, haritalar ve sağlamlık analizleri.

Veri indirme işlemleri kullanıcının kendi Earthdata hesabı ve ADS/CDS erişim bilgileriyle yürütülür. Kullanıcı erişimi kendi makinesinde bir kez yapılandırır. [Veri erişimi kurulumu](docs/01-prepare-inputs.md#configure-personal-data-access).

Kurulum ve test komutları [ana README'de](README.md). Kaynak veriler, üretilen maskeler, eğitilmiş model dosyaları ve günlük NetCDF arşivi çalışma akışının harici girdileri ve çıktılarıdır.
