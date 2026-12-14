# Audyt końcowy segmentacji fasad

14 grudnia 2026 · CMP · SLIC → CatBoost 1 → auto-context → CatBoost 2 → graf adaptacyjny → mnożniki klas

**Werdykt.** Zachowałbym obecne modele i wynik **46,26% mIoU** dla podziału z notebooka 24. Bezpośrednie porównanie masek potwierdza wynik. Nie znalazłem przypadku, w którym etykieta ocenianego zdjęcia stałaby się cechą wejściową klasyfikatora. Najważniejsze ograniczenie naukowe dotyczy podziału po zdjęciach. Różne kadry tej samej fasady trafiły do różnych zbiorów i foldów. Najpilniejszy problem przed oddaniem dotyczy kompletności repozytorium.

Pełną kontrolą objąłem [trening 24](24_final_training.ipynb), [raport 25](25_wyniki.ipynb), funkcje w [slic_stuff_final](../src/slic_stuff_final/), dane i zapisane wyniki. Starsze notebooki przejrzałem pod kątem użycia testu, błędów zapisanych w komórkach, prywatnych ścieżek i historii eksperymentów. Nie powtarzałem dawnych treningów ani strojenia Optuną. Nie modyfikowałem danych, podziału, modeli, konfiguracji ani notebooków.

## 1. Co wymaga decyzji przed oddaniem

| Priorytet | Ustalenie | Co zrobić |
|---|---|---|
| Pilne | W badanym repozytorium Git nie śledził jeszcze 24, 25 ani kodu finalnego. | Sprawdzić zawartość przygotowanego commita i materiałów do przekazania. Oddzielnie zabezpieczyć wyniki oraz modele. |
| Pilne | Opis klas w README i środowisko projektu odbiegają od faktycznej implementacji. | Opisać osiem klas i dostarczyć komplet zależności do treningu, raportu i predykcji. |
| Wysoki | Powtarzające się fasady, wcześniejszy podgląd testu i wielokrotne użycie walidacji. | Jawnie opisać protokół. Do mocniejszego twierdzenia o nowych budynkach potrzebny byłby podział po budynkach lub nowy zbiór. |
| Średni | Zmiana implementacji lub częściowa odbudowa plików może pozostawić stare wyniki. | Zamrozić obecny przebieg. Przy kolejnych uruchomieniach wersjonować kod i weryfikować kompletność przed eksportem. |
| Średni | Zysk z korekty końcowej jest mały i niepewny. | Zachować ustalony wcześniej wariant D i pokazać wyniki przed korektą oraz po niej. |

## 2. Najważniejsze ograniczenie danych

### Osobne pliki nie gwarantują osobnych budynków

Odtworzyłem kolejność plików i oba losowania z ziarnem 42. W pełnym CMP jest 378 par z `base` i 228 z `extended`. Wymiary RGB i masek zgadzają się dla wszystkich 606 zdjęć. Sumy SHA-256 zgadzają się z manifestem. Wszystkie pliki zdjęć oraz ich zdekodowane tablice RGB są różne. Nie wykryłem problemów z obrotem EXIF. [Kod podziału](../src/slic_stuff_final/data.py#L21) kontroluje identyczne pliki.

**Znalazłem jednak zdjęcia tego samego fragmentu ulicy lub budynku w różnych zbiorach.** Najczytelniejszy przypadek to `train[345]` i `test[8]`. Na jednym widać zbliżenie fasady urzędu pocztowego, na drugim ten sam budynek z większej odległości. W `train[107]` i `test[24]` pokrywa się część elewacji przy bramie.

![Porównanie sześciu par zdjęć CMP, w tym pięciu zdjęć testowych i pary z dwóch foldów treningowych](audyt/pary_fasad.png)

**Jak szukałem.** Na miniaturach o dłuższym boku do 480 px wykryłem 212 225 punktów SIFT. Po normalizacji deskryptorów RootSIFT i wyszukaniu sąsiadów FLANN wybrałem 750 par o największej liczbie głosów. Dla każdej porównałem odległości do dwóch najbliższych deskryptorów, z progiem 0,78, i sprawdziłem zgodność geometryczną homografią RANSAC z progiem 3 px. Do [tabeli 22 par](audyt/pary.csv) włączyłem przypadki z co najmniej 20 zgodnymi punktami i polem otoczki co najmniej 15 000 px² w obu miniaturach. Obejrzałem każdą z tych par. Część pokrywa się tylko fragmentem kadru. To lista do ręcznej weryfikacji, a nie komplet identyfikatorów budynków. Progi i przegląd dobrano po eksperymentach.

| Rodzaj podobieństwa | Pary | Znaczenie |
|---|---:|---|
| Train ↔ train | 11 | 9 par trafiło do różnych foldów CB1. Model OOF mógł znać inny widok tej samej elewacji. |
| Train ↔ val | 6 | Dotyczy 5 różnych zdjęć val. |
| Train ↔ test | 3 | Indeksy testowe 8, 24 i 74. |
| Val ↔ test | 2 | Indeksy testowe 33 i 79. Walidacja wpływała na dobór drzew i korekty. |

### Czy te zdjęcia zawyżyły wynik?

Ponownie zsumowałem macierze pozostałych zdjęć, bez zmieniania klasyfikatora i parametrów. Indeksy liczymy od zera, zgodnie z notebookiem.

| Analiza wrażliwości | Zdjęcia | mIoU | Zmiana względem pełnego zbioru |
|---|---:|---:|---:|
| Pełny test | 91 | 46,256% | — |
| Test po pominięciu trzech silnych dopasowań do train | 88 | 46,216% | −0,040 p.p. |
| Test po pominięciu wszystkich pięciu silnych dopasowań do train lub val | 86 | 46,024% | −0,232 p.p. |
| Pełne val | 91 | 46,074% | — |
| Val po pominięciu pięciu silnych dopasowań do train | 86 | 45,543% | −0,531 p.p. |

Te konkretne zdjęcia mają niewielki wpływ na globalny wynik testu. Różnica obejmuje również zmianę trudności i składu klas. Nie da się na tej podstawie wyliczyć całego wpływu podobieństwa budynków. Wynik na 86 zdjęciach jest diagnostyczny. Pozostawiłbym w prezentacji 91 zdjęć i dopisek o podziale po zdjęciach. Do kolejnego badania przypisałbym ręcznie `building_id`, scalił potwierdzone powiązania w grupy i zachował rozdzielność grup zarówno między zbiorami, jak i w OOF.

### Marginesy i jakość adnotacji

Notebook 13 zawiera 30 wstępnych ocen. W 19 pojawia się uwaga o sztucznym pasie. Finalny wariant używa pełnego CMP, łącznie z potencjalnie sztucznymi obszarami. Nie korzysta z katalogów `_selected` ani ręcznie zapisanych wyjątków.

Zastosowałem [heurystykę z 13](../src/slic_stuff/annotation_audit.py#L10) jako oddzielną kontrolę. Wykrywa duże jednolite pola połączone z brzegiem obrazu. Na teście wskazała fragmenty 68 z 91 zdjęć, obejmujące 11,15% ocenianych pikseli i 40,65% wszystkich pikseli GT klasy `background`. Wśród wskazanych pikseli 76,37% ma etykietę tła, a 22,34% fasady.

| Test | mIoU | IoU tła | mIoU siedmiu klas bez tła |
|---|---:|---:|---:|
| Wszystkie piksele | 46,26% | 62,19% | 43,98% |
| Po pominięciu kandydatów na marginesy | 45,31% | 51,48% | 44,43% |

**Najbardziej zmienia się ocena tła.** Heurystyka może także zaznaczyć prawdziwe niebo lub jednolitą ścianę. Nie traktowałbym tych pól jako dowiedzionych błędów autorów. Nie zmieniałem GT. Jeśli jakość masek ma być osobnym tematem pracy, warto wcześniej ustalić reguły ręcznej oceny i pokazać obie wersje metryk na tych samych obrazach.

## 3. Kontrola danych wejściowych i wycieku etykiet

| Miejsce | Co sprawdziłem | Ocena |
|---|---|---|
| [Maski](../src/dataloader.py) i [SLIC](../src/slic_stuff_final/segmentation.py#L14) | Dla każdej maski niezależnie przeliczyłem mapowanie 12 → 8 i histogramy GT w regionach. SLIC korzysta z Lab, pierwiastka kanału L, filtra bilateralnego i Sobela. | Zgodne. Maska nie steruje granicami. |
| [Cechy bazowe](../src/slic_stuff_final/features.py#L265) | Wszystkie 606 tabel w kolejności `region_id`. Kolor, tekstura i sąsiedztwo liczone z oryginalnego zdjęcia i regionów. | 155 cech. Brak identyfikatorów, GT, etykiety, purity i numeru foldu w wejściu. |
| [Wagi](../src/slic_stuff_final/training.py#L49) | Odtworzyłem purity wszystkich 2 517 032 regionów train oraz sprawdziłem wagi klas CB2. | Purity jest wagą treningową. `SqrtBalanced` uwzględnia już masę przykładów po ważeniu. |
| [CB1](../src/slic_stuff_final/training.py#L22) | Odtworzyłem 10 foldów. Porównałem klucze odłożonych zdjęć z metadanymi modeli i pochodzenie 424 tablic OOF. | Każde zdjęcie jest poza zbiorem uczącym swojego modelu. Foldy mają po 42 lub 43 zdjęcia. |
| [Proporcje okien](../src/slic_stuff_final/auto_context.py#L21) | Odtworzyłem zakresy z masek train, osobno dla 10 części uczących oraz całego train. | Wszystkie 11 zgodne. GT odłożonego zdjęcia nie wyznacza własnych limitów. |
| [Auto-context](../src/slic_stuff_final/auto_context.py#L93) | W każdej tabeli porównałem 8 wejściowych prawdopodobieństw z odpowiednim plikiem CB1. | 228 dodatkowych cech. Train używa OOF, val i test średniej 10 modeli. |
| [CB2](../src/slic_stuff_final/second_stage.py#L46) | Zweryfikowałem kolejność 383 kolumn i 8 klas. Sprawdziłem średnie zapisanych predykcji czterech modeli dla train i val. | Zgodne. Drugi etap ma cztery modele uczone na wszystkich 424 zdjęciach, głębokości 6 i 8, ziarna 42 i 123. |
| [Graf i mnożniki](../src/slic_stuff_final/postprocessing.py#L155) | Odtworzyłem przypisanie 91 zdjęć do pięciu części val. Ostateczne parametry dla testu są dopasowane na całym val. | Poprawny rozdział przy strojeniu korekty. Wariant D jest z góry ustalony. |

We wszystkich 3 604 408 wierszach sprawdziłem kolejność regionów, kolumny oraz zgodność rozkładów klas. Nie stwierdziłem nieskończoności ani całkowicie pustych kolumn w żadnym zbiorze. Braki występują np. przy braku sąsiada w danym kierunku. W dodatkowym teście na 10 niewielkich losowych mapach porównałem oba stopnie sąsiedztwa z bezpośrednim liczeniem. Pierwszy stopień waży styk, drugi liczy każdego unikalnego sąsiada raz po wyłączeniu siebie i sąsiadów bezpośrednich. Sprawdziłem też zgodność funkcji celu Optuny z bezpośrednim liczeniem pikseli oraz przypadek α = 0.

### Co oznacza wspólne val?

CB1 i CB2 mają osobne zatrzymanie każdego treningu na tych samych 91 zdjęciach walidacyjnych. Strata to `MultiClass`. Po 300 iteracjach bez poprawy makro F1 superpikseli trening się zatrzymuje, o ile wcześniej nie osiąga limitu 10 000 drzew. [Wybór drzew](../src/slic_stuff_final/training.py#L74) porównuje pikselowe mIoU co 100 drzew, przy maksimum F1 i na końcu. Zweryfikowałem zgodność wybranych punktów w historiach i ponownie policzyłem mIoU wszystkich 14 zapisanych predykcji walidacyjnych.

**Ważne rozróżnienie.** Etykieta zdjęcia z train nie jest użyta do generowania jego własnej predykcji OOF. Z kolei etykiety val wpływają na liczbę drzew w obu etapach. Pięć foldów Optuny izoluje tylko korektę. Wynik walidacyjny ma charakter rozwojowy. Pełny budżet od zera to sześć rund po 500 prób grafu i 500 prób mnożników, łącznie 6000 prób. W plikach są zwycięskie parametry, bez kompletnej historii wszystkich prób.

W notebooku 24 wczesne etapy odczytują również maski testowe do przygotowania tabel liczebności. [Predykcja testowa](../src/slic_stuff_final/inference.py#L55) ich nie używa. Nie znalazłem ścieżki z GT testu do uczenia lub strojenia w 24. [Notebook 16](16_drugi_stopien_i_pasy.ipynb) ma jednak zapisane wyniki tych 91 zdjęć dla starszych modeli. To ogranicza możliwość przedstawiania testu jako nowego, nigdy wcześniej nieoglądanego sprawdzianu.

## 4. Metryki i siła wniosków

Zbudowałem macierze pomyłek bezpośrednio z par pikseli maski GT i zapisanej maski wynikowej. **Wszystkie 606 macierzy zgadza się dokładnie** z plikami 24. Sprawdziłem 380 786 008 pikseli, w tym 56 199 839 testowych. Wiersze odpowiadają GT. Najpierw sumujemy surowe liczebności, potem liczymy IoU i czułość. mIoU jest średnią po klasach. Do wizualizacji normalizujemy wiersze po zsumowaniu. Przekątna znormalizowanej macierzy pokazuje czułość, nie IoU.

| Zbiór | Trafność pikseli | mIoU | mIoU rzadszych | mIoU częstszych | mIoU bez tła |
|---|---:|---:|---:|---:|---:|
| Train | 88,87% | 72,68% | 67,23% | 81,77% | 70,92% |
| Val | 76,58% | 46,07% | 34,33% | 65,65% | 43,76% |
| Test | 76,28% | 46,26% | 34,65% | 65,60% | 43,98% |

Próg 5% udziału pikseli wyznaczono na samym train. Rzadsze klasy to `door`, `sill`, `balcony`, `shop` i `pillar`. mIoU bez tła pomija IoU klasy `background` w średniej, zachowując kary za pozostałe błędy na tle.

**Oracle SLIC** na 100 wylosowanych zdjęciach train wyniósł 87,62% mIoU przy 95,06% trafności pikseli. Odtworzyłem próbę i wszystkie macierze. Średnie purity regionu wyniosło 95,26%, a 80,21% regionów było całkowicie jednorodnych. Wybór najczęstszej klasy maksymalizuje liczbę poprawnych pikseli dla danego podziału. Nie gwarantuje największego możliwego mIoU, a różnica względem testu nie mierzy wprost błędu klasyfikatora.

### Który etap rzeczywiście pomaga?

Z prawdopodobieństw i geometrii odtworzyłem kolejne maski dla 91 zdjęć testowych. Po wariancie D wszystkie maski są identyczne piksel po pikselu z zapisanymi. Wykonałem 10 000 sparowanych losowań bootstrap całych zdjęć ze zwracaniem, z ziarnem 42. W każdym losowaniu sumowałem macierze w tych samych proporcjach dla porównywanych wariantów. Granice to percentyle 2,5 i 97,5.

| Etap | Val mIoU | Test mIoU | Zmiana na teście | 95% przedział dla zmiany |
|---|---:|---:|---:|---:|
| CB1 | 37,810% | 37,919% | — | — |
| CB2 z AC | 45,769% | 45,791% | +7,872 p.p. | +6,430 do +9,262 |
| Graf adaptacyjny | 45,927% | 45,892% | +0,101 p.p. | −0,061 do +0,271 |
| Graf i mnożniki D | 46,074% | 46,256% | +0,364 p.p. | −0,156 do +0,903 |
| Łącznie D względem CB2 | | | +0,465 p.p. | −0,045 do +0,991 |

Dla mIoU wariantu D orientacyjny przedział wynosi **43,33–48,91%**. To zmienność składu próby przy ustalonych modelach. Nie obejmuje losowości treningu, wielokrotnego wybierania eksperymentów ani zależności między zdjęciami jednego budynku. Przedział po budynkach wymaga pełnych oznaczeń grup.

**Najmocniejszy wniosek dotyczy całego drugiego etapu.** Poprawił wszystkie osiem IoU. Zmieniły się zarówno cechy, jak i modele, więc przypisanie całego zysku samej geometrii okien wymagałoby osobnego porównania. Różnice dla grafu i mnożników obejmują zero. Na odłożonych częściach val wariant D zmieniał mIoU względem surowego CB2 o −0,06, +0,11, −0,02, +0,63 i +0,48 p.p. Maksymalna alfa wynosiła od 0,51 do 0,92 między foldami. Parametry korekty zależą od zestawu zdjęć.

| Klasa | CB1 | CB2 z AC | Po grafie | Wariant D |
|---|---:|---:|---:|---:|
| background | 55,18% | 62,48% | 62,57% | 62,19% |
| facade | 61,97% | 67,32% | 67,76% | 67,61% |
| window | 60,73% | 67,09% | 67,33% | 66,99% |
| door | 27,12% | 35,14% | 35,57% | 36,11% |
| sill | 27,73% | 36,04% | 36,26% | 35,82% |
| balcony | 29,12% | 42,97% | 43,22% | 43,50% |
| shop | 29,98% | 35,57% | 35,66% | 36,71% |
| pillar | 11,53% | 19,72% | 18,76% | 21,12% |

Sam graf obniża IoU filarów o około 0,96 p.p. Mnożniki odzyskują tę stratę i podnoszą IoU filarów o 2,36 p.p. względem grafu. Korekta D względem CB2 poprawia średnią klas rzadszych o 0,76 p.p., ale obniża IoU tła, okien i parapetów. Dla parteru istotna pozostaje asymetria błędów. Na `shop` przypada 27,7% pikseli prawdziwych drzwi, w odwrotną stronę 2,8% pikseli sklepów. Około 60% pikseli filarów model klasyfikuje jako ścianę.

### Czy model jest przeuczony?

CB1 osiąga 37,72% na train OOF oraz 37,81% na val jako średnia modeli. CB2 osiąga 72,04% na własnych zdjęciach treningowych i 45,77% na val. **Różnica pojawia się szczególnie wyraźnie na drugim etapie.** Końcowy wynik train po korekcie przekracza val o 26,61 p.p. Świadczy to o istotnym dopasowaniu do train. Bliskie wyniki val i test nie wykluczają przeuczenia.

Wszystkie regiony danego zdjęcia mają te same cztery cechy `axis_row_count`, `axis_row_spacing`, `axis_column_count` i `axis_column_spacing`. Dwie cechy odstępów zajmują pierwsze miejsca w średniej ważności CB2. Mogą pomagać modelowi rozpoznawać konkretne zdjęcia. Nie są etykietą GT. Wysoka ważność nie dowodzi przyczyny luki. Gdyby powstała dalsza praca, porównałbym CB2 z tymi czterema cechami i bez nich przy stałym podziale po budynkach. Nie wybierałbym kolejnej wersji na obecnym teście.

## 5. Kod, pliki i powtarzalność

### Co udało się potwierdzić

- Wszystkie 4326 wpisów w indeksach `.state` zgadza się z rozmiarem i czasem modyfikacji plików. Klucze etapów odpowiadają zapisanej konfiguracji i danym. Sama kontrola indeksu nie jest sumą kontrolną treści.
- Otworzyłem 14 plików CBM. Zgadzały się nazwy i kolejność wejść, etykiety, głębokości, współczynnik uczenia oraz wybrana liczba drzew. Odtworzyłem od RGB regiony i cechy dla jednego zdjęcia OOF z każdego z 10 foldów oraz dla `val[28]` i `test[75]`. Wyniki na próbie odpowiadają zapisanym. Nie wykonywałem ponownej ekstrakcji wszystkich cech dla 606 zdjęć.
- Wykonałem kontrolę wszystkich 10 składowych średniej CB1 na val oraz 4 składowych CB2 na train i val. Maksymalna różnica względem zapisanych średnich wynosi zero.
- Porównałem zawartość ZIP z bieżącym kodem, konfiguracją i sumami SHA-256 modeli. Po rozpakowaniu uruchomiłem polecenie `fasady.py` w odizolowanym procesie Pythona korzystającym z zainstalowanych bibliotek. Dla `test[16]` wynik PNG miał 993 × 1024 piksele i zero różnic względem maski 24. Nie instalowałem środowiska na drugim systemie.
- W notebookach 01–25 nie znalazłem zapisanych wyjątków ani bezwzględnych ścieżek do profilu użytkownika. Sam brak zapisanych błędów nie potwierdza odtwarzalności wszystkich historycznych eksperymentów.

### Konkretne problemy do poprawy

1. **Przekazanie repozytorium.** W chwili audytu Git śledził 14 plików. Notebooki 24 i 25 oraz `src/slic_stuff_final/` były nieśledzone. [.gitignore](../.gitignore) pomija dane, `.slic_final`, paczkę modeli i HTML. [Reguły examples](../examples/.gitignore) wykluczają pliki JPG i PNG. Kopia samego śledzonego repozytorium nie wystarczy do odtworzenia wyników. Przed oddaniem dołącz kod, raport i instrukcje. Przekaż oddzielnie potrzebne artefakty i sprawdź ich dostępność na kopii roboczej. Nie ma potrzeby dodawania wielkich plików modeli do zwykłego commita.
2. **Instalacja.** [pyproject.toml](../pyproject.toml#L7) i `uv.lock` nie zapewniają m.in. `catboost`, `optuna`, `pandas`, `scikit-image`, `opencv-python`, `tqdm` i `ipywidgets`. Ten ostatni obsługuje interaktywne sterowanie. W działającym środowisku Python 3.13 użyto m.in. CatBoost 1.2.10, Optuna 5.1.0, pandas 3.1.1, scikit-image 0.26.0, opencv-python 5.1.0.95, tqdm 4.70.1 i ipywidgets 8.1.9. ZIP zawiera oddzielne wymagania do predykcji. Notebook 24 wymaga konfiguracji GPU. Zapisane modele działają na CPU.
3. **Opis danych.** [README](../README.md#L9) nadal sugeruje scalenie `sill` z oknem i `shop` z drzwiami oraz wspólną rozdzielczość. W projekcie SLIC obie klasy pozostają osobne, a obrazy zachowują własne rozmiary. Dla etykiet oryginalnych od 1 do 12 poprawna lista wynikowa to `[1, 2, 3, 4, 2, 5, 6, 3, 2, 2, 8, 7]`. Ujednolicić opis z kodem, zachowując ustalone osiem klas.
4. **Przeliczanie po zmianach.** [Klucz cache](../src/slic_stuff_final/cache.py#L58) nie obejmuje wersji implementacji i bibliotek. W próbie na osobnym, tymczasowym cache zmiana pojedynczego pliku rodzica zachowała gotowość jego wyniku zależnego. Pełne wymuszenie odbudowy poprawnie unieważniło indeksy, ale stare pliki nadal fizycznie istniały. Część funkcji ma dodatkowe kontrole czasu plików. [CB2](../src/slic_stuff_final/second_stage.py#L46) może jednak przyjąć istniejący model po częściowym odtworzeniu CB1 i AC. [Predykcja](../src/slic_stuff_final/predictor.py#L37) i [eksport](../src/slic_stuff_final/export.py#L78) czytają pliki wprost. Przy zmianach należy wymusić odbudowę od pierwszego zmienionego etapu, sprawdzić kompletność i dopiero eksportować. Docelowo dodać identyfikator przebiegu, wersję kodu i kontrolę gotowości w eksporcie. Nie wykryłem takiej niespójności w bieżącym zestawie.
5. **Konfiguracja treningu.** [Pola `sample_weight` i `eval_split`](../src/slic_stuff_final/config.py#L38) opisują bieżący wariant, lecz [budowa Pool](../src/slic_stuff_final/training.py#L49) wpisuje purity dla train na stałe, a trening jawnie używa val. Edycja samych pól może uruchomić kosztowne przeliczenie bez oczekiwanej zmiany. Usunąć pozorne przełączniki albo faktycznie je obsłużyć.
6. **Raport po zmianie modelu.** W 25 wykresy pochodzą z plików, natomiast liczby i komentarze w Markdown opisują ten konkretny przebieg. Po kolejnym treningu trzeba je zaktualizować. Zapisany notebook i HTML można obejrzeć bez uruchamiania. Ponowne wykonanie 25 wymaga wyników 24 i zdjęć. Sam ZIP umożliwia predykcję nowego RGB. Galeria wymaga też plików z `examples`.

## 6. Co zostawić i jak odtworzyć kontrolę

Zostawiłbym wariant D oraz obecny split jako zamknięty eksperyment. Najwięcej da teraz opis ograniczeń i przygotowanie kompletnej kopii do oddania. Jeśli wymaganiem jest sprawdzian na nieznanych budynkach, potrzebny jest odrębny eksperyment, w którym cały budynek należy do jednej grupy już przed tworzeniem OOF. Jeżeli wymagana jest w pełni niezależna ocena po dotychczasowym strojeniu, najczytelniejszym rozwiązaniem będzie dodatkowy, wcześniej niewykorzystywany zbiór.

**Proponowane zdanie do prezentacji.** Na 91 zdjęciach testowych CMP, przy podziale po zdjęciach, uzyskaliśmy 46,26% mIoU. Drugi klasyfikator wykorzystujący kontekst przestrzenny poprawił wynik o 7,87 p.p. Graf i korekta klas dodały łącznie 0,47 p.p., przy czym zysk zależał od zestawu zdjęć. Część budynków występowała w różnych kadrach w kilku zbiorach.

[Skrypt kontrolny](audyt/sprawdz_wyniki.py) odtwarza główne testy liczbowe bez treningu. W katalogu głównym projektu uruchom go w środowisku `fasady`.

```shell
python -B slic_approach/audyt/sprawdz_wyniki.py
```

Skrypt wymaga CMP, `datasets/.slic_final`, modułów projektu i tabeli `pary.csv`. Sprawdza sumy kontrolne wejść, wszystkie końcowe macierze, wariant D na teście, bootstrap i analizy wrażliwości. Korzysta z listy par z audytu. Nie powtarza wyszukiwania SIFT, inspekcji modeli, kontroli wszystkich tabel cech ani eksportu.
