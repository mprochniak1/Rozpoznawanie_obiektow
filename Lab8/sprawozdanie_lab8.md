# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów
**Zajęcia nr / temat:** 8 / ResNet, blok rezydualny i głębokie sieci
**Autor / grupa:** Maciej Próchniak / Gr.3
**Data:** 08.12.2026

## 1. Cel ćwiczenia

Celem ćwiczenia było zbadanie, jak głębokość sieci i połączenia rezydualne wpływają na przebieg treningu i trafność klasyfikacji (accuracy). Zaimplementowano BasicBlock z dwoma splotami 3 × 3 i normalizacją BN, a z niego zbudowano cztery modele. Dla dwóch głębokości, (2, 2, 2) i (4, 4, 4), przygotowano wariant plain i wariant rezydualny. Modele porównano pod względem straty treningowej i accuracy testowej, a ich budowę zestawiono z ResNet-18 z torchvision. Wykorzystano zbiór FashionMNIST.

## 2. Metoda i implementacja

**Narzędzia i sprzęt.** PyTorch 2.14.1, torchvision 0.29.1, matplotlib i pandas. Modele uczono na karcie graficznej NVIDIA Tesla T4.

**Dane.** Zbiór FashionMNIST zawiera 60 000 obrazów treningowych i 10 000 testowych (28 × 28, skala szarości, 10 klas). Z części treningowej wydzielono na stałe 10 000 obrazów walidacyjnych (permutacja z torch.Generator().manual_seed(42)), więc do uczenia zostało 50 000 obrazów. Obrazy znormalizowano (Normalize(0.2860, 0.3530)). Dla wszystkich modeli zastosowano ten sam podział i to samo przetwarzanie, a zbiór testowy wykorzystano tylko do końcowej oceny.

**BasicBlock.** Gałąź główna bloku składa się ze splotu 3 × 3, BatchNorm, ReLU, drugiego splotu 3 × 3 i BatchNorm. W wariancie rezydualnym dodawany jest do niej skrót, a po sumie działa ReLU. Przy zgodnych kształtach skrót jest tożsamościowy, a przy zmianie liczby kanałów lub rozdzielczości stosowana jest projekcja (splot 1 × 1 z krokiem bloku i BatchNorm). Wariant plain ma tę samą gałąź główną bez skrótu. Dla wejścia 16 × 28 × 28 sprawdzono, że skrót tożsamościowy występuje przy 16 kanałach i kroku 1, a projekcja przy 32 kanałach.

**Modele.** Wszystkie modele mają ten sam stem (splot 3 × 3, BatchNorm, ReLU, 16 kanałów), trzy etapy o 16, 32 i 64 kanałach oraz głowicę AdaptiveAvgPool2d(1), Flatten i Linear(64, 10). Pierwszy blok drugiego i trzeciego etapu zmniejsza rozdzielczość krokiem 2 (mapy 16 × 28 × 28, 32 × 14 × 14 i 64 × 7 × 7).

| Wariant | Bloki w etapach | Skrót | Liczba warstw |
|---|---|---|---:|
| (2, 2, 2) plain | (2, 2, 2) | brak | 14 |
| (2, 2, 2) rezydualna | (2, 2, 2) | tożsamościowy lub projekcja 1 × 1 | 14 |
| (4, 4, 4) plain | (4, 4, 4) | brak | 26 |
| (4, 4, 4) rezydualna | (4, 4, 4) | tożsamościowy lub projekcja 1 × 1 | 26 |

Liczbę warstw policzono jak w nazwach sieci ResNet, czyli splot wejściowy, sploty gałęzi głównych i warstwa liniowa (np. 1 + 6 × 2 + 1 = 14).

**Konfiguracja.** Wszystkie modele uczono z CrossEntropyLoss i optymalizatorem Adam (lr = 1e-3) przez 10 epok, na paczkach po 128 obrazów (ocena po 256), z torch.manual_seed(0) przed utworzeniem modelu. Stratę treningową zapisywano w każdej epoce jako średnią po wszystkich obrazach treningowych. Po treningu przywrócono wagi z epoki o najwyższej accuracy walidacyjnej i raz policzono accuracy testową.

**Kod.** Cały kod znajduje się w pliku lab8_Maciej_Próchniak.ipynb w folderze Lab8 repozytorium: https://github.com/mprochniak1/Rozpoznawanie_obiektow/tree/main/Lab8

## 3. Wyniki

![Krzywe straty treningowej](krzywe_straty.png)

Wykres pokazuje stratę treningową czterech modeli w kolejnych epokach. Kolor oznacza głębokość, a linia przerywana wariant plain. Głębsza sieć plain miała najwyższą stratę we wszystkich 10 epokach, a głębsza sieć rezydualna najniższą. Przy każdej głębokości wariant rezydualny miał w każdej epoce niższą stratę niż plain.

| Wariant | Końcowa strata treningowa | Wybrana epoka | Accuracy walidacyjna [%] | Accuracy testowa [%] |
|---|---:|---:|---:|---:|
| (2, 2, 2) plain | 0,1522 | 10 | 92,31 | 92,01 |
| (2, 2, 2) rezydualna | 0,1369 | 9 | 91,55 | 90,66 |
| (4, 4, 4) plain | 0,1856 | 9 | 91,89 | 91,63 |
| (4, 4, 4) rezydualna | 0,1287 | 10 | 92,60 | 92,11 |

Najwyższą accuracy testową osiągnęła sieć rezydualna (4, 4, 4) (92,11%), a najniższą sieć rezydualna (2, 2, 2) (90,66%). Po zwiększeniu głębokości accuracy testowa wariantu plain spadła o 0,38 punktu procentowego, a wariantu rezydualnego wzrosła o 1,45 punktu procentowego.

| Model | Liczba parametrów | Liczba bloków | Rozmiar wejścia (C × H × W) |
|---|---:|---:|---|
| ResNetSmall (2, 2, 2) plain | 172 218 | 6 | 1 × 28 × 28 |
| ResNetSmall (2, 2, 2) rezydualna | 174 970 | 6 | 1 × 28 × 28 |
| ResNetSmall (4, 4, 4) plain | 366 650 | 12 | 1 × 28 × 28 |
| ResNetSmall (4, 4, 4) rezydualna | 369 402 | 12 | 1 × 28 × 28 |
| torchvision ResNet-18 | 11 689 512 | 8 | 3 × 224 × 224 |

Wariant rezydualny ma o 2752 parametry więcej niż plain o tej samej głębokości, bo zawiera dwie projekcje 1 × 1 z BatchNorm (przejścia 16 → 32 i 32 → 64 kanały). ResNet-18 ma od ok. 32 do ok. 68 razy więcej parametrów niż badane modele, choć głębsze modele mają więcej bloków (12 wobec 8).

## 4. Analiza i interpretacja

**Głębokość w rodzinie plain.** Sieć plain (4, 4, 4) miała wyższą stratę treningową niż plain (2, 2, 2) w każdej epoce (0,1856 wobec 0,1522 po 10 epokach), mimo dwa razy większej liczby bloków. Wyższy błąd głębszej sieci już na treningu wskazuje na trudniejsze dopasowanie, czyli degradację, a nie przeuczenie. Accuracy testowa spadła o 0,38 punktu procentowego.

**Głębokość w rodzinie rezydualnej.** Głębsza sieć rezydualna miała niższą stratę w każdej epoce (0,1287 wobec 0,1369) i wyższą accuracy testową (92,11% wobec 90,66%), więc większa liczba bloków poprawiła dopasowanie i klasyfikację.

**Połączenia rezydualne przy tej samej głębokości.** Skróty obniżyły stratę przy obu głębokościach, a różnica rosła z głębokością (po 1. epoce 0,083 przy (2, 2, 2) i 0,194 przy (4, 4, 4), po 10. epoce 0,015 i 0,057). Projekcje to mniej niż 2% parametrów, więc przewaga nie wynika z liczby parametrów. Przy (4, 4, 4) skróty podniosły accuracy testową o 0,48 punktu procentowego, a przy (2, 2, 2) obniżyły ją o 1,35 mimo niższej straty. Accuracy walidacyjna tej sieci wahała się między epokami o ponad 2 punkty (91,05% w 6. epoce i 88,89% w 7.), więc ta różnica może wynikać z losowości lub lekkiego przeuczenia.

**Porównanie z ResNet-18.** ResNet-18 jest przeznaczony do obrazów RGB 224 × 224 i 1000 klas. Ma cztery etapy o liczbie kanałów od 64 do 512, stem ze splotem 7 × 7 i max poolingiem oraz głowicę 512 → 1000, dlatego ma wielokrotnie więcej parametrów przy mniejszej liczbie bloków niż modele (4, 4, 4).

## 5. Wnioski

Zwiększenie głębokości pogorszyło trening sieci plain (wyższa strata w każdej epoce, accuracy testowa 91,63% wobec 92,01%), a w rodzinie rezydualnej go poprawiło (niższa strata, accuracy 92,11% wobec 90,66%). Przy tej samej głębokości połączenia rezydualne obniżyły stratę treningową, najbardziej w głębszej sieci, gdzie dały też wyższą accuracy testową. Różnice w accuracy pochodzą z jednego uruchomienia, więc pewniejsze wnioski dałoby kilka powtórzeń treningu.
