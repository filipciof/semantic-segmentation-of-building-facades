# Checkpoint 15 · Jak model nauczył się czytać otoczenie fasady

Na zdjęciu `val[4]` region 1736 zajmuje 122 piksele. Pierwszy CatBoost uznał go za ścianę. Drugi wskazał parapet i poprawnie sklasyfikował wszystkie 122 piksele. **Co zobaczył drugi model?** Między innymi to, że bezpośrednio nad tym fragmentem pierwszy model rozpoznał okno z prawdopodobieństwem 94,9%.

To przykład z naszych zapisanych modeli. Prześledzimy jego drogę od zdjęcia do decyzji. W wariantach 12–15 nowe zdjęcie przechodzi przez dwa klasyfikatory CatBoost. Każdy z nich wykorzystuje zespół kolejno uczonych drzew decyzyjnych.

```text
Zdjęcie RGB
    ↓
SLIC → mapa regionów → obliczenie 155 cech z obrazu
    ↓
CatBoost 1 → 8 prawdopodobieństw klas dla każdego regionu
    ↓
Z tych wyników i zdjęcia wyznaczamy rzędy okien i opis otoczenia
    ↓
CatBoost 2 dostaje 155 cech + 8 prawdopodobieństw + rzędy + otoczenie
    ↓
Jedna korekta na grafie → wybór klasy → maska w rozmiarze zdjęcia
```

## Od zdjęcia do jednego wiersza danych

Pracujemy na pełnym zbiorze CMP w oryginalnych rozdzielczościach. Podział z ziarnem 42 obejmuje 424 zdjęcia treningowe, 91 walidacyjnych i 91 testowych. **Wyniki poniżej dotyczą walidacji.** Wszystkie superpiksele jednego zdjęcia trafiają do tego samego zbioru.

Algorytm SLIC grupuje podobne, blisko położone piksele w małe regiony zwane superpikselami. Celujemy w około 6000 regionów na zdjęcie. Do wyznaczenia granic używamy obrazu Lab po korekcji pierwiastkowej jasności i filtrze bilateralnym, uzupełnionego o siłę krawędzi Sobela. Otrzymujemy mapę `segments`. Jeśli `segments[y, x]` ma wartość 1736, piksel należy do regionu 1736. Ten sam numer może wystąpić na innym zdjęciu, więc wiersz identyfikujemy parą `image_key` i `region_id`.

Cechy wyglądu liczymy z oryginalnego RGB. Przykładowo filtrujemy całe zdjęcie Sobelem, a potem uśredniamy odpowiedź w obrębie każdego regionu. Pierwsze 139 cech obejmuje m.in. kolor Lab, teksturę, krawędzie, kształt, położenie i kontrasty z otoczeniem. W ten sposób 424 zdjęcia dają **2 517 032 wiersze treningowe**.

Maska referencyjna, czyli GT, dostarcza etykiety i wagi. Jeżeli w regionie 80 ze 100 pikseli należy do okna, dostaje on etykietę `window` i wagę `purity = 0,80`. CatBoost uwzględnia też częstość klas przez `SqrtBalanced`. Etykieta służy jako cel, a `purity` jako waga przykładu. Przy predykcji wystarczą zdjęcie i wyuczone modele. Ograniczenie SLIC jest proste. Wszystkie piksele regionu dostaną tę samą klasę, nawet jeśli granica parapetu przecina go w połowie.

## Jak mierzymy poprawę

Rozpoznajemy osiem klas. Są to tło, fasada, okno, drzwi, parapet, balkon, sklep i filar. Dla każdego zdjęcia liczymy piksele w macierzy pomyłek. Wiersz oznacza klasę GT, kolumna klasę przewidzianą. **Najpierw sumujemy 91 macierzy, potem obliczamy IoU każdej klasy.** Większe zdjęcia wnoszą więcej pikseli.

`IoU okna = poprawnie rozpoznane piksele okien / wszystkie piksele oznaczone jako okno w GT lub predykcji`

Piksel występujący po obu stronach liczymy w mianowniku raz. mIoU to średnia ośmiu takich wyników. Drzwi i fasada mają w niej równy głos. Dlatego poprawa na małej klasie może podnieść mIoU nawet wtedy, gdy spadnie odsetek poprawnie sklasyfikowanych pikseli całego zbioru.

## Co w tym projekcie znaczy „sąsiad”?

Wyobraź sobie trzy regiony w pionie. Na dole jest A, nad nim B, a jeszcze wyżej C. A styka się z B, B z C. Styk oznacza wspólny bok pikseli. Jeżeli A i C nie mają wspólnej granicy, to dla A region B jest sąsiadem **I stopnia**, a C **II stopnia**. Liczymy najkrótszą drogę. Gdyby A dotykał też C, oba regiony trafiłyby do I stopnia.

Tak powstaje graf sąsiedztwa regionów, czyli RAG. Kierunek ustalamy według położenia środków regionów. Jeżeli różnica wysokości przeważa nad przesunięciem w poziomie, sąsiad trafia do grupy „góra” albo „dół”. Przy większym lub równym przesunięciu poziomym wybieramy lewo lub prawo.

| Gdzie używamy otoczenia | Co odczytujemy dla regionu A | Co z tym robimy |
|---|---|---|
| Cechy bazowe w 03 | O ile A jest jaśniejszy od sąsiadów powyżej? | Kontrast trafia do pierwszego CatBoosta. |
| Pasy w 03 | Czy kolor i pionowe krawędzie ciągną się dalej? | Mierzymy wygląd w prostokątach obrazu. |
| Auto-context w 12 i 14 | Jak mocno pierwszy model wskazuje okno w B i C? | Drugi CatBoost dostaje osobne liczby dla kierunków i stopni. |
| Pasy w 15 | Czy na większej szerokości widać ciąg witryn? | Uśredniamy wyniki pierwszego modelu w prostokątach. |
| Korekta w 05 | Jaką klasę przewidują podobni sąsiedzi A? | Po klasyfikacji mieszamy ich wyniki z wynikiem A. |

**Już w 139 cechach występowały oba stopnie sąsiedztwa.** Wtedy porównywaliśmy jasność i odpowiedzi Sobela, a dla I stopnia również kolor. Przykładowo `contrast_neighbor_up` to jasność L regionu minus średnia ważona jasności sąsiadów powyżej. W 12 i 14 zaczęliśmy odczytywać z tych samych miejsc przewidywane klasy.

## 03–05 · Pierwszy model i korekta jego decyzji

### 03 · Czy filar ciągnie się dalej?

Mały kawałek filaru może mieć dokładnie taki kolor jak ściana. Nad i pod regionem umieściliśmy pionowe pasy o długościach 3 i 7 typowych szerokości superpiksela. Jednostką jest pierwiastek ze średniej powierzchni regionu na zdjęciu. Dzięki temu rozmiar pasa dostosowuje się do rozdzielczości.

Dla każdego kierunku i długości mierzymy różnicę koloru między regionem a pasem, kontrast pasa z jego bokami, siłę pionowych krawędzi oraz jej różnicę względem regionu. To **2 × 2 × 4 = 16 nowych cech**. mIoU wzrosło z 35,520% do 37,129%. IoU filarów zyskało 1,05 punktu procentowego (p.p.), a balkonów aż 3,24 p.p. Model ze 155 cechami został pierwszym etapem dalszych eksperymentów. [Notebook 03](03_ciaglosc_pionowa.ipynb)

### 04 · Co tracimy, zapisując tylko zwycięską klasę?

Dla każdego regionu zapisaliśmy osiem wartości z `predict_proba`. W regionie 1736 prowadziła fasada z wynikiem 45,7%, ale parapet miał 27,9%. Sama etykieta `facade` ukryłaby tę niepewność.

Żeby uzyskać mapę `P(window)`, w każdym pikselu wpisujemy wynik klasy okna dla jego regionu. Możemy tak odtworzyć dowolną z ośmiu map. Wybór największej wartości, czyli `argmax`, odtworzył decyzje modelu we wszystkich 546 722 regionach walidacyjnych. Od tej chwili można było testować kolejne reguły na zapisanych wynikach. [Notebook 04](04_mapy_prawdopodobienstw.ipynb)

### 05 · Czy pojedynczą błędną plamę naprawią sąsiedzi?

Długi wspólny brzeg zwiększa wagę sąsiada. Duża różnica koloru Lab i mocna krawędź Sobela na granicy zmniejszają ją. Dla każdej klasy wykonujemy jeden krok, korzystając z wyników sprzed korekty.

`wynik po grafie = (1 − α) × wynik regionu + α × średnia ważona bezpośrednich sąsiadów`

Przy α = 0,70 region zachowuje 30% własnego głosu. Pozostałe 70% pochodzi od sąsiadów łącznie. mIoU wzrosło z **37,129% do 38,530%**, ale IoU filarów spadło z 15,26% do 14,77%. Cienki filar łatwo przegłosować sąsiednią ścianą. W późniejszych wariantach tę samą korektę stosujemy na końcu, do wyników drugiego modelu. [Notebook 05](05_korekta_na_grafie.ipynb)

## 06–08 · Od prostokątów do układu fasady

**06 · Okna.** Około 91% spójnych obszarów klasy `window` w maskach train całkowicie wypełnia prostokąt. Na mapie `P(window)` szukaliśmy połączonych obszarów przy progach 0,35 i 0,55. Sprawdzaliśmy proporcje ramki, kontrast z otoczeniem i obecność krawędzi w RGB na co najmniej trzech bokach. Wiarygodna ramka zwiększała szansę okna tam, gdzie model był bliski takiej decyzji. Sama geometria podniosła mIoU do 37,227%. Udało się dopasować ramki do 57,6% obszarów okien w GT przy wymaganym IoU prostokątów co najmniej 0,5. [Notebook 06](06_geometria_okien.ipynb)

**07 · Parapety.** Z masek treningowych oszacowaliśmy typowe wymiary parapetu względem okna. Pod wykrytą ramką szukaliśmy pasa z wysokim `P(sill)` po grafie i poziomą krawędzią. Sam graf dał 38,530%, graf z premią dla okien 38,562%, a z obiema premiami 38,597%. Dodanie parapetów poprawiło ich IoU o 0,56 p.p., ale obniżyło IoU balkonów. Tak mały zysk ogólny skłonił nas do zmiany zastosowania ramek. [Notebook 07](07_okna_i_parapety.ipynb)

**08 · Rzędy okien.** Przez środki co najmniej trzech wykrytych okien dopasowujemy lekko nachyloną linię. Dla każdego regionu wybieramy najbliższy odcinek rzędu i zapisujemy cztery informacje.

- `row_offset_y` mówi, jak wysoko nad lub pod linią leży region.
- `row_window_distance_x` mierzy odległość w poziomie od najbliższego środka okna w rzędzie.
- `row_spacing_x` opisuje typowy odstęp między środkami kolejnych okien.
- `row_window_count` podaje liczbę okien tworzących rząd.

Odległości dzielimy przez odpowiedni wymiar zdjęcia. Wykryliśmy 430 rzędów na 91 zdjęciach. Linia czasem łączy okna sąsiednich budynków, a piętro z dwoma oknami może zostać pominięte. Dlatego dajemy modelowi te cztery pomiary jako wskazówki. [Notebook 08](08_uklad_fasady.ipynb)

## 09–11 · Jak działa auto-context?

**Auto-context (AC)** oznacza, że drugi klasyfikator uczy się korzystać z przewidywań pierwszego. Zachowujemy pierwotny opis regionu. Doklejamy do niego wyniki pierwszej klasyfikacji i informacje o ich układzie na zdjęciu. Drugi CatBoost sam uczy się, kiedy skorygować pierwszą decyzję. Modele z 10, 12, 14 i 15 to kolejne warianty tego samego drugiego etapu.

### 09 · Skąd wziąć wiarygodne podpowiedzi do treningu?

Gdyby pierwszy model opisywał zdjęcia, na których sam się uczył, drugi mógłby nadmiernie zaufać wyjątkowo trafnym podpowiedziom. Dlatego dla train tworzymy predykcje *out-of-fold* (OOF).

1. Dzielimy 424 całe zdjęcia na trzy grupy po 142, 141 i 141 zdjęć.
2. Uczymy pierwszy model na dwóch grupach. Dla trzeciej zapisujemy osiem prawdopodobieństw każdego regionu. Także proporcje ramek szacujemy wyłącznie na części uczącej danego podziału.
3. Powtarzamy procedurę, aż każde zdjęcie ma predykcję z modelu, który go nie widział. Z tych predykcji wyprowadzamy rzędy, a później cechy sąsiadów i pasów.

Każdy model OOF dostał 6553 drzewa, zgodnie z wynikiem 03. Wewnętrzny zbiór do wcześniejszego zatrzymywania treningu pozwoliłby dobrać tę liczbę osobno dla każdego podziału. Na walidacji i nowym zdjęciu wystarcza jeden pierwszy model wytrenowany na wszystkich 424 zdjęciach. [Notebook 09](09_predykcje_oof.ipynb)

### 10 · Co dokładnie dostaje drugi CatBoost?

Łączymy tabele po zdjęciu i numerze regionu. Na przykład w wariancie z rzędami pojedynczy wiersz ma **155 cech wyglądu i geometrii + 8 własnych prawdopodobieństw + 4 cechy rzędu = 167 liczb**. Celem pozostaje dominująca klasa GT. Drugi model zwraca własne osiem prawdopodobieństw, więc może wybrać inną klasę niż pierwszy. Do budowy kontekstu bierzemy surowe predykcje pierwszego modelu, przed grafem i premiami z 06–07.

Przy współczynniku uczenia 0,01 samo dodanie ośmiu wyników dało po grafie 38,325%. Rzędy podniosły wynik do 38,787%. Wcześniejsze zatrzymanie treningu śledziło średnią F1 klas na superpikselach. Spośród sprawdzonych długości modelu wybieraliśmy tę z najwyższym pikselowym mIoU przed grafem. Te dwa kryteria mogą preferować różne liczby drzew. [Notebook 10](10_auto_context.ipynb)

### 11 · Czy mała przewaga jest przekonująca?

Porównaliśmy pięć wariantów. Dla modeli z rzędami zmiana współczynnika uczenia z 0,05 na 0,01 dała zaledwie 0,068 p.p. Żeby ocenić wrażliwość wyniku na dobór zdjęć, losowaliśmy je 2000 razy ze zwracaniem, w każdej próbie identycznie dla obu modeli. To sparowany bootstrap.

Dla AC z rzędami względem pierwszego modelu po grafie zysk wyniósł 0,257 p.p., a 95-procentowy przedział od −0,321 do +0,864 p.p. Obejmował zero. Kolejne pytanie brzmiało więc, czy warto podać drugiemu modelowi również przewidywania dla otoczenia. [Notebook 11](11_porownanie_wynikow.ipynb)

## 12–15 · Co model widzi wokół regionu?

**12 · Pierwszy stopień.** Dla każdej z ośmiu klas liczymy osobną średnią w czterech kierunkach. Ważymy ją długością wspólnej granicy. Jeśli dwa regiony nad nami mają `P(window)` równe 0,9 i 0,3, a długości styku wynoszą 8 i 2 piksele, otrzymujemy `(8 × 0,9 + 2 × 0,3) / 10 = 0,78`. Pusty kierunek dostaje `NaN`. Powstają 32 kolumny. Model może się teraz nauczyć, że pod oknem często znajduje się parapet.

Względem AC z rzędami mIoU po grafie wzrosło o 1,022 p.p., a IoU balkonów aż o 3,82 p.p. Część przewagi może wynikać z długości treningu. Wariant z rzędami zachował 448 drzew, a wariant z sąsiadami 4078. Dlatego w 14 i 15 sprawdziliśmy też modele przy tej samej liczbie drzew. [Notebook 12](12_kierunkowe_sasiedztwo.ipynb)

**13 · Osobny audyt adnotacji.** Na 30 zdjęciach train obejrzeliśmy kontury masek i jednolite marginesy przy brzegach. Wstępnie wybrane pola stanowiły 7,47% pikseli próby. Po ich pominięciu 10 011 regionów straciło wszystkie piksele, a wśród pozostałych tylko 56 zmieniło klasę dominującą. Automatyczna reguła potrafi zaznaczyć też niebo lub cień. Wpływ zatwierdzonych korekt na mIoU wymaga osobnego treningu. W 14 i 15 użyliśmy pierwotnych etykiet. [Notebook 13](13_audyt_masek.ipynb)

**14 · Drugi stopień.** Do 199 cech z 12 dodajemy kolejne 32. Każdy region odległy o dokładnie dwa kroki głosuje raz, nawet jeśli prowadzi do niego kilka dróg. Kierunek mierzymy od regionu centralnego do końcowego. IoU wzrosło dla wszystkich ośmiu klas. Przy 4078 drzewach w obu modelach poprawa mIoU po grafie nadal wynosiła 0,827 p.p. [Notebook 14](14_sasiedzi_drugiego_stopnia.ipynb)

**15 · Szerokie pasy.** Wracamy do 199 cech z 12. Po lewej, prawej i nad regionem umieszczamy poziome prostokąty o wymiarach 8 × 2 typowe szerokości superpiksela. W każdym uśredniamy po pikselach prawdopodobieństwa `door`, `shop`, `window` i `facade`. To 12 kolumn. Pasy liczymy na całym zdjęciu. Mogą uchwycić ciąg witryn rozdzielonych ścianą. Względem 14 czułość dla sklepów wzrosła z 64,52% do 66,10%, ale odsetek pikseli drzwi pomylonych ze sklepem też wzrósł, z 17,75% do 19,20%. [Notebook 15](15_szerszy_kontekst_parteru.ipynb)

## Wróćmy do parapetu z początku

Na zdjęciu `val[4]` (`base/cmp_b0100.jpg`) region 1736 leży pod rzędem sześciu wykrytych okien. Oto co znajdziemy w jego wierszu w poszczególnych wariantach.

| Pomiar dla klasy `window` | Kolumna | Wynik |
|---|---|---:|
| Sam region 1736 | `p_window` | 4,8% |
| Jego jedyny górny sąsiad, region 1655 | `neighbor_up_p_window` | 94,9% |
| Średnia dla II stopnia powyżej, wariant 14 | `neighbor_2hop_up_p_window` | 88,8% |
| Średnia w szerokim pasie powyżej, wariant 15 | `context_up_p_window_mean` | 43,0% |

Szerszy pas obejmuje też inne fragmenty fasady. Trzy definicje „powyżej” dają więc trzy różne pomiary. Zobaczmy, co stało się z decyzją w wariancie 14.

| Decyzja dla regionu 1736 | Fasada | Okno | Parapet | Wygrywa |
|---|---:|---:|---:|---|
| Pierwszy CatBoost | 45,7% | 4,8% | 27,9% | fasada |
| Drugi CatBoost z 14 | 33,0% | 6,5% | 52,4% | parapet |
| Po korekcie na grafie | 33,9% | 22,1% | 35,5% | parapet |

Pokazano trzy z ośmiu klas. **AC może wykorzystać obecność okna jako argument za parapetem. Graf przenosi część głosu sąsiada na klasę okna.** W tym przykładzie po wygładzeniu przewaga parapetu zmalała do 1,6 p.p. To wyjaśnia, dlaczego oba mechanizmy warto mierzyć osobno.

## Gdzie jesteśmy po 15?

| Wariant | Cechy | mIoU przed grafem | mIoU po grafie |
|---|---:|---:|---:|
| 03 · pierwszy CatBoost | 155 | 37,129% | 38,530% |
| 10 · AC z rzędami | 167 | 37,085% | 38,787% |
| 12 · AC z I stopniem | 199 | 39,122% | 39,809% |
| 14 · wariant 12 + II stopień | 231 | 40,197% | **40,741%** |
| 15 · wariant 12 + szerokie pasy | 211 | 40,125% | **40,716%** |

**14 i 15 to dwie gałęzie wyrastające z 12.** Dzieli je 0,025 p.p. Przy wspólnych 4078 drzewach kolejność się odwraca. Pasy osiągają 40,657%, a drugi stopień 40,636%. Różnica jest zbyt mała, by wskazać pewnego zwycięzcę. Walidacja służyła też do wyboru parametrów i liczby drzew, więc ostateczną jakość wybranego wariantu trzeba podać osobno na teście.

W dodatkowym sprawdzeniu poza notebookami średnia prawdopodobieństw modeli 14 i 15 w proporcji 50/50 dała po grafie **40,873%**. To niewielki zysk kosztem uruchamiania obu modeli. Jako następny eksperyment proponuję połączyć oba zestawy cech i wytrenować jeden model drugiego etapu z **199 + 32 + 12 = 243 cechami**. Taki eksperyment pokaże, czy model nauczy się korzystać z drugiego stopnia przy cienkich detalach, a z szerokich pasów przy witrynach.
