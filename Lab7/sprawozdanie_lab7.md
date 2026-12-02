# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów
**Zajęcia nr / temat:** 7 / Gotowe architektury CNN - przegląd i porównanie
**Autor / grupa:** Maciej Próchniak / Gr.3
**Data:** 01.12.2026

## 1. Cel ćwiczenia

Celem ćwiczenia było przeprowadzenie własnego benchmarku gotowych architektur CNN z torchvision.models z wagami pretrenowanymi na ImageNet-1K i porównanie ich pod względem dokładności, rozmiaru i szybkości. Cztery modele uruchomiłem na tym samym, własnym zbiorze 15 zdjęć spoza ImageNet. Na podstawie wyników wskazałem modele na froncie Pareto, wybrałem architekturę do dwóch scenariuszy (serwer oraz urządzenie edge / wideo) i przeanalizowałem błędy modeli na konkretnych zdjęciach.

## 2. Metoda i implementacja

**Narzędzia i sprzęt.** PyTorch 2.14.1, torchvision 0.29.1, matplotlib i pandas, Google Colab z kartą NVIDIA Tesla T4.

**Zbiór zdjęć.** 15 zdjęć z Wikimedia Commons, czyli spoza zbioru ImageNet. Każdemu zdjęciu przed uruchomieniem modeli przypisałem jedną klasę referencyjną z listy 1000 klas ImageNet-1K. W kodzie sprawdzane jest, czy każda klasa referencyjna jest na liście kategorii z weights.meta["categories"].

| Nr | Plik | Klasa referencyjna | Źródło |
|---:|---|---|---|
| 1 | 01_labrador.jpg | Labrador retriever | https://commons.wikimedia.org/wiki/File:YellowLabradorLooking_new.jpg |
| 2 | 02_golden_retriever.jpg | golden retriever | https://commons.wikimedia.org/wiki/File:Golden_Retriever_Dukedestiny01_drvd.jpg |
| 3 | 03_tygrys.jpg | tiger | https://commons.wikimedia.org/wiki/File:Walking_tiger_female.jpg |
| 4 | 04_slon.jpg | African elephant | https://commons.wikimedia.org/wiki/File:African_Bush_Elephant.jpg |
| 5 | 05_zebra.jpg | zebra | https://commons.wikimedia.org/wiki/File:Equus_quagga_burchellii_-_Etosha,_2014.jpg |
| 6 | 06_panda.jpg | giant panda | https://commons.wikimedia.org/wiki/File:Grosser_Panda.JPG |
| 7 | 07_koala.jpg | koala | https://commons.wikimedia.org/wiki/File:Koala_climbing_tree.jpg |
| 8 | 08_motyl.jpg | monarch | https://commons.wikimedia.org/wiki/File:Monarch_Butterfly_Danaus_plexippus_Male_2664px.jpg |
| 9 | 09_banan.jpg | banana | https://commons.wikimedia.org/wiki/File:Banana-Single.jpg |
| 10 | 10_truskawka.jpg | strawberry | https://commons.wikimedia.org/wiki/File:Strawberry444.jpg |
| 11 | 11_ananas.jpg | pineapple | https://commons.wikimedia.org/wiki/File:Pineapple_and_cross_section.jpg |
| 12 | 12_kawa.jpg | espresso | https://commons.wikimedia.org/wiki/File:A_small_cup_of_coffee.JPG |
| 13 | 13_gitara.jpg | acoustic guitar | https://commons.wikimedia.org/wiki/File:Classical_Guitar_two_views.jpg |
| 14 | 14_zamek.jpg | castle | https://commons.wikimedia.org/wiki/File:Schloss_Neuschwanstein_2013.jpg |
| 15 | 15_most.jpg | suspension bridge | https://commons.wikimedia.org/wiki/File:GoldenGateBridge-001.jpg |

![Zdjęcia i klasy referencyjne](zbior_zdjec.png)

Zbiór obejmuje zwierzęta, owoce, przedmioty i budowle. Banan, truskawka, ananas i gitara są na białym tle, przy czym ananas jest pokazany w całości i w przekroju, a gitara z przodu i z boku.

**Modele.** AlexNet (najstarsza z badanych sieci, traktuję ją jako baseline), duży ResNet-50 oraz małe, wydajne EfficientNet-B0 i MobileNetV3-small. Każdy model dostawał zdjęcia przetworzone własnym weights.transforms() (zmiana rozmiaru, wycięcie środka 224 × 224, normalizacja).

| Model | Wagi | Preprocessing (weights.transforms()) |
|---|---|---|
| AlexNet | AlexNet_Weights.IMAGENET1K_V1 | resize 256, crop 224 × 224 |
| ResNet-50 | ResNet50_Weights.IMAGENET1K_V2 | resize 232, crop 224 × 224 |
| EfficientNet-B0 | EfficientNet_B0_Weights.IMAGENET1K_V1 | resize 256, crop 224 × 224 |
| MobileNetV3-small | MobileNet_V3_Small_Weights.IMAGENET1K_V1 | resize 256, crop 224 × 224 |

**Metryki.** Liczbę parametrów odczytałem z weights.meta["num_params"]. Dla każdego zdjęcia liczyłem softmax po 1000 klasach i pozycję klasy referencyjnej w rankingu, czyli liczbę klas z wynikiem nie mniejszym niż jej wynik (remis liczy się na niekorzyść modelu). Top-k to odsetek zdjęć, dla których klasa referencyjna była w pierwszych k predykcjach. Podaję top-1 i top-5.

**Pomiar czasu.** Tesla T4, paczka 1, sam forward na gotowych tensorach w pamięci GPU (bez wczytywania zdjęć i preprocessingu), w trybie torch.inference_mode(). Po rozgrzewce (jeden przebieg po 15 zdjęciach) wykonano 10 przebiegów, czyli 150 wywołań modelu, z torch.cuda.synchronize() przed i po pomiarze. Wynik to średni czas jednego obrazu w ms.

**Front Pareto.** Model A dominuje model B, jeśli ma co najmniej taką samą top-1 na własnym zbiorze i co najwyżej tyle parametrów, a w jednym z tych kryteriów jest lepszy. Front tworzą modele, których nie dominuje żaden inny.

**Kod.** Cały kod znajduje się w pliku lab7_Maciej_Próchniak.ipynb w folderze Lab7 repozytorium: https://github.com/mprochniak1/Rozpoznawanie_obiektow/tree/main/Lab7

## 3. Wyniki

Pomiar czasu: Tesla T4, paczka 1, sam forward.

| Model | Liczba parametrów | Top-1 [%] | Top-5 [%] | Czas [ms/obraz] |
|---|---:|---:|---:|---:|
| AlexNet | 61 100 840 | 93,3 | 100,0 | 1,98 |
| ResNet-50 | 25 557 032 | 93,3 | 100,0 | 5,76 |
| EfficientNet-B0 | 5 288 548 | 93,3 | 100,0 | 10,43 |
| MobileNetV3-small | 2 542 856 | 93,3 | 100,0 | 5,16 |

Wszystkie modele rozpoznały poprawnie 14 z 15 zdjęć (top-1 93,3%), a klasa referencyjna każdego zdjęcia była w ich pierwszej piątce (top-5 100%). Jedyny błąd to zdjęcie 15 (most Golden Gate): każdy model wskazał pier, a poprawna klasa suspension bridge była na 2. miejscu. Najszybszy był AlexNet (1,98 ms/obraz), choć ma ok. 24 razy więcej parametrów niż MobileNetV3-small (5,16 ms/obraz), a najwolniejszy EfficientNet-B0 (10,43 ms/obraz).

![Kompromis dokładność-parametry](pareto.png)

Wykres pokazuje top-1 na własnym zbiorze w zależności od liczby parametrów (oś w skali logarytmicznej). Wszystkie modele mają tę samą top-1, więc o dominacji decyduje liczba parametrów. Na froncie Pareto jest tylko MobileNetV3-small (2 542 856 parametrów), a pozostałe trzy modele są przez niego zdominowane.

## 4. Analiza i interpretacja

**Ograniczenia zbioru.** Jedno zdjęcie to 6,67 punktu procentowego, a jedyny błąd był wspólny dla wszystkich modeli, więc zbiór nie rozróżnia ich dokładności. Zdjęcia są łatwe (jeden duży obiekt, często białe tło) i mogą być podobne do zdjęć z ImageNet, zbieranego z internetu. Na walidacji ImageNet (50 000 zdjęć) różnice sięgają ponad 24 punktów procentowych (dane z dokumentacji torchvision):

| Model | Top-1 ImageNet [%] | GFLOPS | Rozmiar pliku wag [MB] |
|---|---:|---:|---:|
| AlexNet | 56,52 | 0,71 | 233,1 |
| ResNet-50 | 80,86 | 4,09 | 97,8 |
| EfficientNet-B0 | 77,69 | 0,39 | 20,5 |
| MobileNetV3-small | 67,67 | 0,06 | 9,8 |

**Pewność predykcji.** Przy poprawnych odpowiedziach ResNet-50 dawał 13-56%, EfficientNet-B0 48-93%, a MobileNetV3-small i AlexNet często blisko 100%. Niska pewność ResNet-50 prawdopodobnie wynika ze sposobu trenowania wag V2 (m.in. label smoothing i mixup). Na top-1 to nie wpływa.

**Czas inferencji.** Przy paczce 1 na GPU czas zależy bardziej od liczby kolejnych warstw niż od parametrów. AlexNet ma 8 warstw (5 splotowych i 3 gęste), a EfficientNet-B0 i MobileNetV3-small wiele małych (sploty depthwise, bloki squeeze-and-excitation), które słabo wykorzystują GPU. Stąd EfficientNet-B0 był prawie 2 razy wolniejszy od ResNet-50 przy ok. 10 razy mniejszej liczbie operacji. Na urządzeniu edge proporcje byłyby inne, bo tam bardziej liczy się liczba operacji i rozmiar modelu.

**Scenariusz serwer.** Na własnym zbiorze modele remisują, więc wybrałbym ResNet-50: ma najwyższą top-1 na ImageNet (80,86%), a 5,76 ms/obraz i 97,8 MB wag nie są problemem na serwerze. EfficientNet-B0 jest niewiele mniej dokładny, ale był najwolniejszy.

**Scenariusz edge / wideo.** Wybrałbym MobileNetV3-small: jedyny model na froncie Pareto, z najmniejszą liczbą parametrów (2,54 mln, 9,8 MB wag) i operacji (0,06 GFLOPS). Czas 5,16 ms/obraz to ok. 190 obrazów na sekundę, dużo więcej niż wymaga wideo 30 klatek/s. AlexNet był szybszy, ale ma 233 MB wag i najniższą top-1 na ImageNet.

**Analiza błędów.** Jedyny błąd dotyczy zdjęcia 15 (klasa referencyjna suspension bridge).

![Zdjęcie 15 - most Golden Gate](blad_most.png)

| Model | Pozycja suspension bridge | Pięć najlepszych predykcji |
|---|---:|---|
| AlexNet | 2 | pier (47,5%), suspension bridge (45,1%), container ship (5,4%), steel arch bridge (0,7%), crane (0,4%) |
| ResNet-50 | 2 | pier (13,2%), suspension bridge (12,4%), container ship (3,3%), fireboat (2,9%), liner (1,5%) |
| EfficientNet-B0 | 2 | pier (36,2%), suspension bridge (31,4%), container ship (5,4%), steel arch bridge (2,2%), fireboat (1,7%) |
| MobileNetV3-small | 2 | pier (56,3%), suspension bridge (31,3%), steel arch bridge (8,9%), promontory (1,4%), container ship (0,7%) |

Żaden model nie rozpoznał tego zdjęcia, ale u wszystkich poprawna klasa była na 2. miejscu, zwykle tuż za pier (różnica od 0,8 do 4,8 punktu procentowego, tylko u MobileNetV3-small 25). Kadr wypełnia woda, a z przodu stoi wysoki pylon, co pasuje też do klasy pier (molo na filarach, a po angielsku także filar mostu). Na wodę wskazują też statki w pierwszej piątce. Skoro pomyliły się wszystkie modele, przyczyną jest raczej podobieństwo klas pier i suspension bridge niż słabość jednej architektury.

## 5. Wnioski

Wszystkie modele osiągnęły na własnym zbiorze top-1 93,3% i top-5 100%, a jedyny błąd był wspólny: most Golden Gate rozpoznany jako pier, z poprawną klasą na 2. miejscu. Na froncie Pareto jest tylko MobileNetV3-small. Czas nie zależał od liczby parametrów: najszybszy był największy AlexNet, a najwolniejszy mały EfficientNet-B0. Do serwera wybrałbym ResNet-50, a do edge / wideo MobileNetV3-small. Do lepszego porównania potrzebny byłby większy zbiór z trudniejszymi zdjęciami i podobnymi do siebie klasami.
