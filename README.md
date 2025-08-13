# Iris Çiçek Sınıflandırma Projesi

Bu proje, **sklearn kütüphanesinin DecisionTreeClassifier ve RandomForestClassifier algoritmaları** kullanılarak geliştirilmiş bir yapay zeka sınıflandırma modelidir. Amaç, iris çiçeğinin sepalleri ve petalleri ölçümlerine göre çiçek türünü doğru şekilde tahmin etmektir.

Projede **Decision Tree ve Random Forest algoritmalarının performans karşılaştırması** yapılmış, en iyi parametreler GridSearchCV ile belirlenmiş ve model doğruluk oranları ölçülmüştür. Test sonuçları, her iki model için de yüksek doğruluk sağlamış ve tüm sınıflar için precision, recall ve f1-score değerleri 1.00 olarak gözlemlenmiştir. Ayrıca, model çıktıları confusion matrix grafikleri ile görselleştirilmiştir.

Projede ayrıca **komut satırı üzerinden kullanıcıdan gerçek zamanlı veri alarak tahmin yapma** özelliği de eklenmiştir; böylece kullanıcı, çiçek ölçümlerini girerek modelin tahminini görebilir. Bu sayede kullanıcı etkileşimli basit bir arayüz deneyimi sunulmaktadır.

## Dosya İçeriği
- `main.py`: Veri seti yükleme, ön işleme ve temel sınıflandırma adımlarını içerir.  
- `iris_karsilastirma.py`: Algoritmaların karşılaştırılması, model optimizasyonu ve performans raporları.  

## Kullanım
1. Projeyi bilgisayarınıza klonlayın veya indirin:  
```bash
git clone https://github.com/melekaday/iris-proje.git
