# Przegląd Ewolucji i Teza o Specjalizacji

Rozpoznawanie pisma odręcznego zaczynało od prostych metod opartych na ręcznie dobranych cechach obrazu, progowaniu i słownikach (klasyczne potoki HCR z prostą binaryzacją metodą Otsu/Sauvoli, analizą rzutów poziomych i pionowych, szkieletowaniem lub wyliczaniem konturów i kątów pociągnięć pióra, a na końcu prostym dopasowaniem słowa do statycznego słownika, np. [Trier i in., 1996](https://scis.uohyd.ac.in/~chakcs/dipclass/feature-extraction-survey.pdf), przeszło przez głębokie sieci splotowo-rekurencyjne z wyrównaniem sekwencyjnym (łączące ekstrakcję cech wizyjnych przez CNN z dwukierunkowymi sieciami rekurencyjnymi i funkcją straty CTC bez konieczności ręcznego rozcinania znaków, np. [Shi i in., 2016](https://arxiv.org/pdf/1507.05717.pdf)), a w ostatnich latach — do dużych, coraz szerzej skalowanych modeli ogólnych (w tym architektur wizyjnych typu **ViT** oraz rozbudowanych modeli językowych, takich jak enkodery oparte na łatkach obrazu połączone z autoregresyjnym dekoderem tekstowym, np. [Li i in., 2021](https://arxiv.org/pdf/2109.10282.pdf)). W toku tego rozwoju szybko zauważono, że same ogólne modele dobrze radzą sobie tam, gdzie jest mnóstwo ujednoliconych danych i zaplecza obliczeniowego, ale w piśmie odręcznym — zwłaszcza polskim, z bogatą fleksją, znakami diakrytycznymi, kursywą i nierówną segmentacją — często gubią lokalne detale, mylą podobne glify albo nadpisują znaki w nieoczywistych miejscach.

Zestawienie głównych ograniczeń zidentyfikowanych w powyższych podejściach oraz sposobów ich zaadresowania w proponowanej architekturze kaskadowej przedstawia poniższa tabela.

| Podejście i praca źródłowa | Zidentyfikowany problem | Rozwiązanie w proponowanym systemie |
| :--- | :--- | :--- |
| **Metody klasyczne** *(Dalal & Triggs, 2005)* | Wrażliwość pojedynczego progu binaryzacji (Otsu/Sauvola) oraz sztywnych cech gradientowych na cienie, kratkę, pochylenie pisma i zmienną grubość kreski. | Wielostopniowe przetwarzanie w **skali szarości** (K-Means, usuwanie cieni i linii kratki przez *inpainting*, prostowanie **PCA**), hybrydowa binaryzacja wielometodowa (*Phansalkar / Wolf–Jolion / Sauvola / K-Means* z weryfikacją spójnych komponentów), segmentacja linii metodą *Seam Carving* oraz standaryzacja grubości kreski. |
| **Sieci CRNN** *(Shi et al., 2016)* | Utrata dokładnych relacji przestrzennych przy redukcji map cech oraz brak słownikowego priorytetu w dekodowaniu zachłannym. | Przetwarzanie pełnych wycinków słów w **CRNN** (*ResNet-18 + ScRN_STN + BiLSTM*), opcjonalny dekoder CTC z leksykonem oraz punktowa weryfikacja geometrii niepewnych wycinków w **DeepCapsNet**. |
| **Modele ogólne ViT / TrOCR** *(Li et al., 2021)* | Utrata drobnych znaków diakrytycznych przez siatkę łatek (*patches* $16 \times 16$), trudności z fleksją oraz nadgorliwość dekodera. | Zachowanie proporcji pionowych w **ResNet-18**, wycinki $64 \times 64$ px dla znaków diakrytycznych oraz korekta **ByT5-LoRA** na poziomie bajtów sterowana maską niepewności `<unc>`. |

Na bazie doświadczeń w trakcie przygody z pisaniem tej pracy zauważyłem, że dalsze proste skalowanie — dokładanie kolejnych warstw, większych modeli ogólnych czy dorzucanie coraz więcej danych bez celowanego ukierunkowania — w tym przypadku nie ma sensu. Przy ograniczonym wolumenie polskich danych odręcznych i realnych ramach sprzętowych skalowanie ogólne podnosi głównie koszt i ryzyko przeuczenia lub nadpisywania detali, zamiast rozwiązywać konkretne źródła błędów. Zamiast iść w rozmiar, trzeba **Specjalizować**:

- **Specjalizacja architektoniczna i podział ról:** Rozdzielić zadania między lżejszy model sekwencyjny (`ResNetCRNN`), lokalną weryfikację geometrii znaków (`DeepCapsNet`) oraz korektę bajtowo-kontekstową (`ByT5`) z bramkami pewności i weta.
- **Specjalizacja treningu i danych:** Celować w trudne przypadki, znaki diakrytyczne, porządkowanie przestrzeni cech oraz adaptację pod konkretnego użytkownika, zamiast bezrefleksyjnie powiększać skalę.
- **Specjalizacja w przejrzystości:** Przyjąć założenie, że żaden model nie będzie w pełni bezbłędny, i ważne jest uczciwe sygnalizowanie niepewności, pokazywanie niepewnych fragmentów, wyników pośrednich i map istotności tak, aby człowiek lub dalsze etapy widziały, gdzie system faktycznie traci pewność, tym samym, prowadząc do rzeczywistego przyspieszenia pracy.

System realizuje wieloetapowe rozpoznawanie pisma odręcznego (język polski ze znakami diakrytycznymi oraz język angielski) w architekturze kaskadowej ResNetCRNN $\rightarrow$ DeepCapsNet $\rightarrow$ ByT5-LoRA. Jest przeznaczony do lokalnego wdrożenia na sprzęcie klasy konsumenckiej. W warstwie aplikacyjnej przetwarza całe strony dokumentów w pojedyncze wyrazy, pokazuje niepewne fragmenty oraz umożliwia porównanie wyników kolejnych etapów kaskady. System nie jest ukierunkowany na pracę w czasie rzeczywistym; jego jakość należy oceniać przez czas uzyskania poprawnego tekstu, rozumiany jako czas potrzebny użytkownikowi na ręczną poprawę błędów, a nie sam czas pojedynczego przejścia modelu.

Kluczowe decyzje architektoniczne wynikają z ograniczeń dostępnych zbiorów danych oraz charakterystyki pisma odręcznego:

1. **Rezygnacja z architektury Vision Transformer i walka z przeuczeniem:**
   Skuteczne trenowanie sieci typu **ViT** wymaga setek tysięcy zróżnicowanych próbek pisma. Przy ograniczonym wolumenie rzeczywistych danych dla języka polskiego model taki zaczyna **uczyć się przykładów na pamięć** zamiast generalizować na nowe charaktery pisma, generując przy tym wysoki narzut pamięciowy dla szerokich wyrazów. Zamiast ryzykować przeuczenie dużego modelu wizyjnego, wybrano lżejszą hybrydę splotowo-rekurencyjną, w której do walki z zapamiętywaniem zbioru użuto: augmentacji (`ElasticTransform` symulujące wygięcia wynikające z ruchu ręki, `GridDistortion` (symulujące naturalne wygięcia pisma, z użyciem losowego przesuwania siatki nałożonej na skan) dbające o zróżnicowanie proporcji i nieliniowe zniekształcenia siatki pisma, obrót, zmiana skali i jasności/kontrastu oraz naturalnego szumu), regularyzacji (`SpatialDropout1D` wyrzucającym całe kanały cech wzdłuż osi czasu dla zwiększenia odporności na indywidualny styl pisma, `CoarseDropout` wycinającym prostokątne dziury w atramencie, `EMA` dbającym o wykładnicze wygładzanie wag i stabilną generalizację na zbiorze walidacyjnym oraz `Stochastic Pruning`, które losowo przycina mało istotne wagi z zaburzeniem progu, zapobiegając utrwalaniu szumu) oraz wieloetapowym harmonogramem uczenia, podzielonym na 3 fazy: `Main`, która przy silnych deformacjach buduje ogólną odporność wizualną i wyrównanie sekwencyjne CTC, `Fine-tune`, która wygasza agresywne zniekształcenia, aby dopracować drobne detale i polskie znaki diakrytyczne, oraz `Alignment`, która przy zamrożonym ekstraktorze CNN porządkuje przestrzeń ukrytą na potrzeby kolejnego modułu `DeepCapsNet`, tak, żeby zmaksymalizować odległość między centroidami różnych — zwłaszcza wizualnie podobnych — klas znaków, a jednocześnie skupić reprezentacje tej samej litery wokół jej środka dzięki `CenterLoss` (sieć stara się zbliżyć do siebie reprezentacje tej samej klasy karząc model za dużą odległość między tymi samymi znakami) i `SeparationLoss` (pilnującym, żeby te wyznaczone przez `CenterLoss` środki klas nie znalazły się za blisko siebie). Połączenie tych dwóch augmentacji sprawia, że reprezentacje znaków stają się bardziej zwarte i lepiej rozseparowane, co ogranicza mylenie wizualnie podobnych liter (zwłaszcza tych z Polskimi znakami diakrytycznymi) i poprawia generalizację modelu, ułatwiając tym samym pracę późniejszym modelom, które zyskują dzięki tym reprezentacjom wyższą pewność predykcji, bo samo położenie znaku w uporządkowanej przestrzeni cech pozwala z większym przekonaniem określić jego klasę, a kolejne etapy modele otrzymują bardziej wyraziste, stabilne sygnały i rozkłady z mniejszą niepewnością.

2. **Problem sztywnych punktów podziału w `ResNetCRNN`:**
   Choć `ResNetCRNN` skutecznie wyrównuje całe wyrazy za pomocą funkcji CTC, jego wyjście opiera się na **siatce kroków czasowych** wzdłuż osi poziomej. Granice pojedynczych znaków nie są jawnie przewidywane: do wycięcia kandydatów używane są przybliżone środki kroków CTC, minima VPP oraz marginesy przestrzenne. W piśmie nieregularnym, pochylonym lub zawierającym ligatury wycinek może przeciąć znak albo objąć fragment sąsiedniego. Dlatego niejednoznaczne miejsca są przekazywane do **`DeepCapsNet`**, który analizuje geometrię 2D wycinka; mimo że wywołanie przekazuje także kontekst CRNN, aktualny CapsNet go nie wykorzystuje. Inną możliwością byłoby zastosowanie mniej sztywnego mechanizmu (np. miękkiego marginesu czy bardziej elastycznej struktury przestrzeni cech zamiast sztywnych środków klas), ale zaprojektowanie i zbalansowanie takiego rozwiązania jest znacznie trudniejsze, i bardziej narażone na nieoczywiste błędy.

3. **Weryfikacja geometrii znaków w `DeepCapsNet` i wybór architektury głębokiej:**
   Klasyczne sieci splotowe oparte na operacji `MaxPool2d` zapewniają odporność na przesunięcia, ale tracą informację (każda warstwa powoduje, że siatka się zmniejsza, przez co z każdą operacją tracimy informację o wzajemnym położeniu pikseli/kształtów). W polskim piśmie odręcznym to właśnie relacje przestrzenne decydują o rozróżnieniu znaków (*z* $\leftrightarrow$ *ź*, *e* $\leftrightarrow$ *ę*, *l* $\leftrightarrow$ *ł*, *i* $\leftrightarrow$ *l*). Sieci kapsułowe kodują zarówno prawdopodobieństwo wystąpienia klasy (długość wektora), jak i parametry instancji, takie jak pochylenie, skalę oraz położenie ogonka czy kropki (kierunek wektora). Zastosowanie wariantu **głębokiego** zamiast klasycznej, płytkiej sieci kapsułowej wynika z dwóch powodów:
   - **Hierarchia cech wizualnych:** dwuwarstwowy `CapsNet` próbuje rozpoznać cały znak jednym skokiem ze słabo przetworzonych filtrów, co zawodzi przy niestarannym, pochylonym piśmie. Kaskada kapsuł konwolucyjnych (`ConvCaps` z routingiem 3D i rosnącym wymiarem kapsuły $d: 8 \to 16 \to 32$) buduje wielopoziomową hierarchię: od elementarnych kresek i łuków, przez znaki diakrytyczne, aż po kompletny glif.
   - **Złożoność obliczeniowa i limit 6 GB VRAM:** pełny routing „każdy z każdym” w płytkim `CapsNet` dla obrazów `64 × 64 px` i ~94 klas wygenerowałby lawinowy przyrost tensorów pośrednich. Lokalne pola recepcyjne w głębokiej strukturze `DeepCapsNet` redukują zużycie pamięci, umożliwiając wykorzystanie głowicy rekonstrukcyjnej i analizę geometrii glifu. Wektor kontekstu CRNN jest przekazywany przez część wywołań, ale nie jest obecnie używany w `CapsNet.forward`.

4. **Ewolucja Transformera — od prostego słownika do arbitra wspieranego pewnością poprzedników:**
   W początkowej koncepcji moduł językowy na końcu potoku miał pełnić rolę zbliżoną do **korektora słownikowego**, poprawiającego pojedyncze literówki przez dopasowanie do listy znanych wyrazów. Takie podejście zawodziło jednak przy bogatej fleksji języka polskiego, nazwach własnych oraz błędach segmentacji (sklejonych lub rozbitych wyrazach). Z tego powodu zastąpiono go kontekstowym modelem bajtowym **`ByT5-LoRA`**, który nie działa w izolacji, lecz jest **wspomagany miarami pewności poprzedników** i jawnymi znacznikami niepewności `<unc>...</unc>`. Dysponując informacją o tym, które litery zostały odczytane pewnie, a które budzą wątpliwości wizyjne, Transformer (nadzorowany bramką weta, które hamują go przed zbyt dużymi zmianami, lub zmianami fragmentów, których architektura wizyjna była pewna) jest w stanie podjąć **ostateczną decyzję** o zapisie wyrazu.

# Segmentacja obrazu strony i ograniczenia korekty tekstowej

W trybie automatycznym obraz strony przechodzi przez przetwarzanie wstępne, a następnie jest dzielony etapowo przed rozpoznawaniem wizualnym:

1. **Strona → Wiersze:** `PageToLineSegmentor` wyrównuje stronę przed właściwym podziałem, stosuje progowanie adaptacyjne, wyznacza poziome przerwy na podstawie rzutu pikseli i prowadzi przez obszary o małej gęstości atramentu ścieżki podziału i wycina pojedyncze wiersze. Przy w miarę równym piśmie to wystarczy — przy silnym falowaniu linii, nachodzących na siebie pętlach sąsiednich wierszy czy nietypowym układzie kolumn można rozważyć modele segmentacji liniowej lub detekcję linii.
2. **Wiersz → Wyrazy:** `LineToWordSegmentor` koryguje pochylenie wiersza, proguje obraz metodą Sauvoli (dobrze znoszącą nierównomierne oświetlenie i lokalne tło), wyznacza spójne komponenty i porządkuje je wzdłuż osi poziomej. Łączy sąsiednie komponenty w wyrazy na podstawie przerwy poziomej względem mediany wysokości komponentów (`0.55 × mediana`), a powstałe grupy wycina z zapasem marginesu. Świadoma rezygnacja z ciężkich, uczonych detektorów wyrazów — takich jak **CRAFT** — to kompromis inżynieryjny: modele oparte na głębokich mapach afinitywnych wymagają kosztownych adnotacji na poziomie pisma odręcznego, dodatkowego trenowania oraz wyższego narzutu obliczeniowego na etapie inferencji. Zamiast budować kosztowny i potencjalnie nadmiarowy moduł detekcji wyrazów, opieramy się na deterministycznych, przejrzystych i szybkich operacjach niskopoziomowych (*deslant* → progowanie Sauvoli → analiza spójnych komponentów → grupowanie progiem `0.55 × mediana` z marginesem), co sprawia, że cały potok jest lżejszy, łatwiejszy w strojeniu i diagnostyce, a drobne niedokładności podziału są kompensowane na kolejnych etapach przez rozpoznawanie wizualne oraz korektę kontekstowo-słownikową.

Jest to heurystyka oparta wyłącznie na obrazie, więc nie daje gwarancji odtworzenia prawdziwych granic wyrazów. Próg `0.55 × mediana` wysokości reaguje na lokalną zmienność pisma: kursywa i pochylenie zmieniają rzuty i odstępy między znakami, znak diakrytyczny lub oderwana kropka/ogon może zwiększyć dystans i rozbić jedno słowo na kilka osobnych wycinków, a ciasne pismo lub ligatura — skleić dwa wyrazy w jeden. Podobne zniekształcenia zdarzają się na granicach wierszy, przy połączonych znakach lub oderwanych fragmentach; wtedy rozpoznawanie wizualne dostaje od razu zdeformowany lub ucięty wycinek.

W naszym potoku radzimy sobie z tym na **trzech poziomach**, zamiast komplikować samą segmentację strony:

* **Wstępna stabilizacja obrazu i pochylenia:** prostowanie, usuwanie cieni i linii/kratki, normalizacja grubości kreski oraz *deslant* wiersza ograniczają zniekształcenia geometryczne i szum jeszcze zanim powstanie mapa przerw i spójnych komponentów.
* **Geometria i lokalna weryfikacja wizyjna (`ScRN_STN`, `CRNN`, `DeepCapsNet`):** `ScRN_STN` wyrównuje deformacje lokalne, `CRNN` czyta cały wyraz bez twardego podziału na litery, a `DeepCapsNet` analizuje wycinki `64 × 64 px` wybrane dla niepewnych znaków. W aktualnej implementacji wynik CapsNetu może uwzględniać geometrię wycinka (`boundaries`), ale nie przekazany kontekst sekwencyjny CRNN.
* **Korekta kontekstowa na poziomie bajtów (`ByT5-LoRA`):** model językowy pracuje **za rozpoznawaniem wizualnym, na sekwencji tekstowej** (z kontekstem sąsiednim), a nie na pikselach. Dzięki operowaniu na bajtach i masce niepewności radzi sobie z polską fleksją, diakrytykami oraz częścią oczywistych braków lub nadmiarów spacji po wahaniach segmentacji.

Ma to jednak twardą granicę: `ByT5-LoRA` nie widzi obrazu wycinka, więc nie może ponownie obejrzeć kształtu ani położenia atramentu. Gdy segmentacja zgubi granicę — zwłaszcza gdy dwa słowa zlewają się w dwuznaczny ciąg lub słowo rozpadnie się na kawałki, które same wyglądają jak poprawne krótkie słowa albo cząstki — tekstowy korektor może złagodzić skutki błędu, ale nie zastąpi poprawnego podziału na poziomie obrazu.

# Moduł 1: Ekstrakcja cech i rozpoznawanie wyrazów (`ResNetCRNN`)
 
Globalna analiza obrazu wyrazu, wyrównanie sekwencyjne CTC, wykrywanie niepewności oraz eksport wycinków i metadanych przeznaczonych dla **DeepCapsNet**.

---

## 1. Architektura sieci i uzasadnienie kluczowych parametrów

Model realizuje hybrydowy potok przetwarzania **STN $\rightarrow$ CNN (ResNet-18 + DCN + CRAM) $\rightarrow$ Visual Attention $\rightarrow$ BiLSTM $\rightarrow$ CTC**.

| Komponent | Parametr / Konfiguracja | Uzasadnienie techniczne |
| :--- | :--- | :--- |
| **Wejście obrazu** | `IMAGE_HEIGHT = 64`, dynamiczne `W`, `side_pad = 16` | Wysokość 64 px zachowuje detale, co jest szczególnie ważne w kontekście Polskich znaków diakrytycznych. Brak sztywnego skalowania szerokości chroni naturalne proporcje liter, a minimalna szerokość `len(label) * 12 + 32` spełnia warunek $T \ge L$ (co najmniej tyle samo kroków czasowych ile znaków, co gwarantuje, że CTC będzie w stanie chronologicznie przyporządkować kolejne znaki docelowe do kadrów wyjściowych sieci, rozdzielić powtarzające się znaki, i wyznaczyć poprawne wyrównanie bez naruszenia długości sekwencji). |
| **Rektyfikacja `ScRN_STN`** | `F = 20` punktów kontrolnych, `loc_size = (32, 64)`, `margin = 0.05`, wychylenie `0.1` | Sieć lokalizująca działa na stałym rozmiarze `(32, 64)`, ale transformacja TPS nakładana jest na oryginalną rozdzielczość `(H, W)`. Ograniczenie wychylenia punktów przez `tanh(...) * 0.1` prostuje falowanie linii pisma bez ucinania skrajnych znaków. |
| **Backbone `ResNet-18`** | `conv1` redukuje szerokość 2×; `MaxPool`, `layer2`, `layer3` redukują wysokość, ale zachowują szerokość | Redukcja wysokości $16\times$ ($64 \to 4\text{ px}$) przy zachowaniu około połowy szerokości wejściowej ($T \approx W/2$). Gęsta oś pozioma ogranicza zlewanie pionowych lasek, najbardziej widoczne w literach *m, w*. |
| **Ekstrakcja kształtów** | `DeformConv2d` (`3x3`) + `CRAMBlock` | Konwolucja deformowalna dopasowuje pole recepcyjne do pochylenia kursywy. Moduł `CRAM` (uwaga kanałowa i przestrzenna `3x3`) wygasza szum tła bez usuwania małych kropek nad literami: np. *i, j*. |
| **Redukcja pionowa** | `VisualAttention(256)` | Zastępuje uśrednianie wzdłuż wysokości uczonymi wagami `softmax`, pozwalając sieci skupić się na strefie korpusu litery lub strefie diakrytyków w danym kroku czasowym. |
| **Modelowanie sekwencji** | `SpatialDropout1D(0.15)` + `EnhancedBiLSTM(128, 512, layers=2)` + `LayerNorm(1024)` | `SpatialDropout1D` wyłącza całe kanały cech wzdłuż czasu (odporność na styl pisma). Dwukierunkowy LSTM o wymiarze $2 \times 512$ z ortogonalną inicjalizacją i `LayerNorm` stabilizuje pamięć dla długich wyrazów i ligatur. |

---

## 2. Parametry treningowe i strategia optymalizacji

### 2.1. Zarządzanie pamięcią GPU i efektywny rozmiar batcha
- **Fizyczny `BATCH_SIZE = 4` oraz grupowanie pod kątem szerokości:** Obrazy wyrazów mają stałą wysokość (`64 px`), ale zmienną szerokość `W`, a każdy batch jest dopełniany do najdłuższego wyrazu w paczce. Zarówno `DeformConv2d` (obliczająca dodatkowe mapy przesunięć i interpolację w każdym punkcie), jak i dwukierunkowy `BiLSTM` o wymiarze `1024` (przechowujący graf obliczeniowy dla wszystkich kroków czasowych $T \approx W/2$) generują gwałtowne skoki zużycia pamięci przy szerokich wyrazach. Aby zminimalizować narzut obliczeń na puste tło stosowane są dwa mechanizmy:
  1. **Małe paczki i grupowanie próbek o zbliżonej długości:** Próbki są grupowane w 4 elementowe paczki o zbliżonej szerokości. Dzięki temu pojedynczy bardzo długi wyraz wymusza dopełnienie co najwyżej na 3 sąsiednich próbkach zamiast na kilkudziesięciu.
  2. **Dynamiczny padding lokalny w `collate_fn`:** Obrazy nie są dopełniane do globalnego maksimum z całego zbioru danych, lecz wyłącznie do najdłuższego wyrazu w bieżącym 4 elementowym batchu (`max_w` lokalne, z wyrównaniem w górę do kroku podpróbkowania poziomego sieci), z doklejeniem marginesu z prawej strony.
* **Akumulacja gradientów:**
  * Faza **Main** (`ACCUMULATION_STEPS_MAIN = 16`): emuluje **efektywny batch = 64**, co uśrednia szum gradientowy przy agresywnych augmentacjach i wysokim współczynniku uczenia.
  - Faza **Fine-tune** (`ACCUMULATION_STEPS_FINE = 8`): emuluje **efektywny batch = 32**, podwajając częstotliwość aktualizacji wag w końcowej fazie dostrajania, co jest ważne, ponieważ przy łagodnych augmentacjach, aktywnej stracie Focal CTC oraz optymalizatorze `SGD` (który dzięki momentum Nesterova szybko obiera spójny kierunek spadku bez nerwowych oscylacji metod adaptacyjnych, a następnie wraz z wygaszaniem kosinusowym łagodnie osiada w szerokim, stabilnym minimum — dlatego świetnie nadaje się do fine tuningu) gradienty są znacznie mniej zaszumione. Mniejszy efektywny batch zapobiega wtedy rozmywaniu subtelnego sygnału z trudnych przypadków i polskich znaków diakrytycznych wśród łatwych próbek, umożliwiając precyzyjne dopracowanie detali przy jednoczesnym zabezpieczeniu stabilności wag przez `EMA`.

### 2.2. Harmonogramowanie danych i algorytmiczna synteza zbioru polskiego

Dane ze zbiorów **IAM** oraz **PolishSyntheticDataset** łączą autentyczne pismo angielskie z syntetycznymi wyrazami polskimi. W generacji danych polskich **świadomie zrezygnowano z sieci neuronowych typu GAN czy modeli dyfuzyjnych** — ich skuteczne wyuczenie wymaga ogromnych wolumenów rzeczywistych przykładów pisma odręcznego, a przy deficycie polskich danych prowadziłyby do zapamiętywania próbek, rozmycia detali znaków diakrytycznych oraz wysokiego narzutu obliczeniowego.

Zamiast tego zastosowano **generator**, który składa wyrazy fleksyjne ze **Słownika Języka Polskiego**  z autentycznych, wyizolowanych glifów odręcznych zbioru **PHSF**:

- **Indywidualna wariancja glifów:** Dla każdej litery w wyrazie losowana jest odrębna próbka z `char_map`, po czym nakładana jest na nią delikatna transformacja afiniczna (losowy obrót w zakresie $\pm 4^\circ$ oraz skala `0.95–1.05`), dzięki czemu powtarzające się w jednym słowie litery nie są swoimi identycznymi kopiami.
- **Falowanie linii bazowej i kerning:** Zeskalowane do `target_height = 64` glify są przesuwane w pionie (`y_offset` w zakresie `[-2, 2] px`) i łączone na wspólnym płótnie operacją `np.maximum` z nachodzeniem poziomym (`15%–30%` szerokości znaku), co odwzorowuje naturalne zagęszczenie pisma.
- **Synteza ligatur krzywymi Béziera:** Pomiędzy sąsiednimi znakami generowane są połączenia kursywne na podstawie skrajnych pikseli atramentu — punktu wyjścia $p_0$ poprzedniej litery oraz punktu wejścia $p_2$ kolejnej. Algorytm naiwnie rozróżnia znaki kończące się u góry (`high_exits = {'o', 'b', 'v', 'w', 'r', 'ó', 'a', 'e'}`, szukając punktów powyżej połowy wysokości `mid_y`) od liter łączących się dołem, a następnie rysuje kwadratową krzywą Béziera (czyli gładki łuk rozpięty między punktem wyjścia $p_0$ a punktem wejścia $p_2$, modelowany przez pojedynczy punkt kontrolny $p_1$ przesunięty w osi pionowej w dół o `curve_depth = 6–12 px` względem niższego z końców) z ugięciem w dół, zmienną intensywnością tuszu (`200–255`) i grubością zależną od szerokości znaku (`1–3 px`).
- **Szum tła i deformacje elastyczne:** Gotowy wyraz uzupełniany jest drobnym szumem tła (`0–10`) oraz poddawany elastycznym zniekształceniom (`_apply_elastic_distortion` z polami przemieszczeń wygładzonymi filtrem Gaussa o parametrach `alpha=35`, `sigma=5`), symulującym naturalną płynność ruchu ręki.

Tak przygotowane dane są próbkowane z wagami opartymi na częstości klas $(N / (K \cdot n_c))^{0.3}$ oraz dynamicznym harmonogramem priorytetów w trakcie epok:
- Na początku treningu następuje płynne wygaszenie kategorii `long` z poziomu `1.45 do 0.95`, aby warstwy rekurencyjne najpierw opanowały wyrównanie długich sekwencji. Ma to znaczenie ze względu na ogólne działanie architektury CRNN opartej na funkcji straty CTC: w przeciwieństwie do klasyfikacji pojedynczych znaków sieć nie otrzymuje na wejściu informacji, w której kolumnie obrazu zaczyna się i kończy konkretna litera, lecz musi sama nauczyć się bezsegmentacyjnego wyrównywania wielokrokowych ciągów czasowych oraz propagowania kontekstu przez dwukierunkowe warstwy `BiLSTM`. Bez wcześniejszej ekspozycji na długie wyrazy mechanizm CTC we wczesnych epokach ma tendencję do zapadania się (czyli predykcję samych znaków pustych) lub gubienia spójności na środku wieloliterowych sekwencji; opanowanie długich słów na starcie stabilizuje bramki pamięci `BiLSTM`, podnosi ogólną jakość rozpoznawania słów, także tych krótszych (ponieważ w długich słowach występuje wiele przejść między znakami i ścieżek wyrównania na osi czasu, dzięki czemu sieć uczy się bezsegmentacyjnego podziału sekwencji w CTC oraz utrzymywania długodystansowego kontekstu w bramkach `BiLSTM`, unikając zapadania się w predykcję samych znaków pustych) i stanowi bazę pod późniejsze dostrajanie detali diakrytycznych.
- W późniejszej fazie treningu następuje podbicie kategorii syntetycznie wygenerowanych znaków Polskich (`0.85 -> 1.55`), gdy sieć ma już wyuczone ogólne kształty liter oraz stabilne wyrównanie sekwencji w czasie, można skierować znacznie większą wagę na słowa zawierające polskie znaki diakrytyczne, dzięki czemu gradienty koncentrują się na subtelnych detalach graficznych (charakterystyczne dla języka Polskiego znaki, nieznacznie różniące się od typowych, alfabetu łacińskiego) bez ryzyka zaburzenia struktury całych wyrazów.

### 2.3. Dobór optymalizatorów

- **NAdam (`max_lr = 2.5e-4`) + `OneCycleLR` (`PCT_START = 0.15`, `DIV_FACTOR = 20`):**
  - Połączenie sieci lokalizującej `STN` z funkcją `CTCLoss` została użyta na początku treningu, dla walki z predykcją samych znaków pustych oraz dużą różnicą skali gradientów między warstwami splotowymi, punktami kontrolnymi TPS w `STN` a bramkami `BiLSTM`. Adaptacyjny `NAdam` (łączący adaptację kroku z momentum Nesterova) automatycznie skaluje krok dla każdego parametru.
  - Rozgrzewka przez ok. 2,5 epoki (`PCT_START = 0.15`, start z `1.25e-5`) stabilizuje warstwy `STN` i `BiLSTM` od zera, chroniąc siatkę TPS przed gwałtownym zniekształceniem na nieustalonych wagach. Osiągnięcie szczytu `2.5e-4` pozwala ominąć płytkie minima lokalne funkcji CTC (przy `5e-5` oraz `1e-4` trening utykał zbyt wcześnie), a późniejsze wygaszanie wyhamowuje oscylacje.
- **SGD z momentum Nesterova (`0.9`) + `CosineAnnealingLR` + `EMA (0.999)`:**
  - Optymalizatory adaptacyjne szybko znajdują dobry obszar rozwiązania, ale w pobliżu minimum mają tendencję do nerwowych oscylacji przez zmienną wariancję gradientów na trudnych przykładach i słabszej generalizacji niż klasyczne `SGD`. Przełączenie na `SGD` z momentum Nesterova pozwala obrać stabilny kierunek spadku, a następnie wraz z wygaszaniem kosinusowym (`CosineAnnealingLR`) łagodnie osiąść w szerokim, płaskim minimum.
  - Wykładnicze wygładzanie wag uśrednia stan sieci z wielu kroków optymalizacji, eliminując szum pojedynczych batchy i bezpośrednio poprawiając stabilność oraz jakość predykcji na zbiorze walidacyjnym.
- **Rozdzielenie `weight_decay`:**
  - Regularyzacja L2 dąży do ściągania wartości parametrów w stronę zera. W warstwach normalizacyjnych parametry skali ($\gamma$) oraz przesunięcia (`bias`, $\beta$) odpowiadają za wyuczoną kalibrację rozkładów aktywacji — ich tłumienie zaburzyłoby skalę sygnału przekazywanego dalej do `BiLSTM` oraz ustrukturyzowanej przestrzeni cech `CapsNet`.

### 2.4. Dobór liczby workerów dla fazy `Main`

Przed właściwym treningiem fazy `Main` skrypt porównuje przepustowość loadera dla kandydatów `0`, `2`, `4` i `8` (wyliczanych z `WORKERS_MAIN = 4`). Liczba workerów jest ograniczana do maksymalnie liczby wykrytych CPU minus jeden, a powielone wartości są usuwane. Warianty z workerami są pomijane przy mniej niż `2.5 GB` wolnej pamięci; wariant jest uznawany za nieudany, jeśli podczas pomiaru pamięć spadnie poniżej `1.5 GB` lub jego rozgrzewka trwa ponad `15 s`. Łączny budżet benchmarku wynosi `90 s`, dlatego przy ograniczeniach CPU, RAM lub czasu nie każdy kandydat musi zostać sprawdzony.

Testy wieloprocesowe używają kontekstu `spawn`; każdy worker ma ograniczoną liczbę wątków bibliotek numerycznych, a iteratory są zamykane po pomiarze. Wybrana wartość jest następnie używana w loaderze inicjalizującym harmonogram i w loaderach epok treningowych. Błędy loadera podczas benchmarku są zgłaszane, a nie traktowane jako wynik pomiaru.

---

## 3. Podział procesu uczenia

Rozdzielenie treningu na sekwencyjne fazy wynika z podwójnej roli modelu: musi on osiągnąć niską stopę błędów (CER/WER), a jednocześnie uformować **odseparowaną geometrycznie przestrzeń cech** dla kolejnych modułów (**DeepCapsNet** i **ByT5**).

```text
[ETAP 1: MAIN] ──► Odporność na deformacje i wyrównanie CTC (NAdam + OneCycleLR)
       │
       ▼
[ETAP 2: FINE-TUNE] ──► Precyzja na polskich diakrytykach (SGD + Focal CTC + EMA)
       │
       ▼
[ETAP 3: ALIGNMENT] ──► Klastrowanie cech dla CapsNet (Zamrożone CNN + Center/Separation Loss)
       │
       ▼
[ETAP 4: EXPORT] ──► Kalibracja progów niepewności + Wycinanie próbek (PURE/TRICKY/HARD_CASE) dla modelu CapsNet
```

### Zestawienie porównawcze etapów

| Parametr / Cecha | Etap 1: `Main` | Etap 2: `Fine-tune` | Etap 3: `Alignment` |
| :--- | :--- | :--- | :--- |
| **Liczba epok** | `17` (`PATIENCE = 5`) | `8` (`PATIENCE = 3`) | `3` |
| **Optymalizator i LR** | `NAdam`, `OneCycleLR` (szczyt `2.5e-4`) | `SGD` (Nesterov `0.9`), `CosineAnnealing` (`1e-4 -> 1e-6`) + `EMA` | `SGD` (`lr = 1e-5`), **zamrożone `model.cnn`** |
| **Augmentacje** | **Silne:** `ink_bleeding`, `variable_stroke`, `phantom_elements`, `ElasticTransform`, `GridDistortion`, `CoarseDropout` | **Łagodne:** przesunięcie/skala $\pm 2\%$, obrót $\pm 2^\circ$, lekki szum/rozmycie | **Łagodne** (`fine_tune`), obniżony `dropout = 0.1` |
| **Funkcja straty / aktywacja Focal CTC** | `CTC Loss` + regularyzacja entropii (`-0.0005 * H`); **Focal CTC wyłączony** (`use_focal=False` — wyliczane `gamma` nie wpływa na stratę) | **Focal CTC włączony** w treningu i walidacji (`use_focal=True`), harmonogram $\gamma$ od `2.0` w kierunku `1.2` | **Focal CTC włączony** w treningu i walidacji, harmonogram $\gamma$ od `1.5` w kierunku `1.1`; dodatkowo `CenterLoss` ($\lambda=10^{-4}$) + `SeparationLoss` ($\lambda=5\cdot 10^{-4}$) |
| **Co symuluje / Cel** | Budowa fundamentów wizualnych; odporność na zniszczony papier, zmienny nacisk pióra i artefakty skanu. | Czytanie pod lupą; dopracowanie subtelnych różnic (*a/ą, e/ę, l/ł, z/ź/ż*) bez zniekształcania detali. | Porządkowanie przestrzeni ukrytej: skupienie cech tej samej litery wokół centroidu i rozsunięcie mylonych par. |

---

### Dlaczego taki podział jest krytyczny dla reszty potoku?

1. **Konflikt między odpornością a detalem (`Main` vs `Fine-tune`):**  
   Agresywne zniekształcenia elastyczne i wycinanie fragmentów (`CoarseDropout`) są niezbędne na początku, aby sieć nie zapamiętywała próbek treningowych. Utrzymane do końca niszczyłyby jednak pojedyncze piksele odróżniające *o* od *ó* czy *c* od *ć*. Dlatego Focal CTC jest wyłączony w `Main`, a włączany w `Fine-tune` i `Alignment`: dla każdej próbki normalizuje stratę CTC przez długość etykiety, po czym waży ją czynnikiem $(1-p)^\gamma$ (gdzie $p=e^{-\text{norm\_loss}}$). Łatwe przykłady dostają mniejszą wagę, trudne zachowują większy wpływ na gradient; `gamma` maleje w toku każdej z tych faz. Parametry `label_smoothing` (`0.02` w `Fine-tune`, `0.01` w `Alignment`) są przekazywane, ale nie są stosowane, gdy aktywna jest gałąź Focal CTC.
2. **Porządkowanie cech w fazie `Alignment`:**  
   W ostatnich 3 epokach `CenterLoss` zmniejsza wariancję wewnątrzklasową, a `inter_class_separation_loss` odpycha centroidy klas na minimalny margines `0.5`. Straty działają na wybranych, pewnych klatkach projekcji rekurencyjnej CRNN; wymiar jest dopasowywany do `128` cech oczekiwanych przez `CenterLoss`. Zamrożenie kręgosłupa `ResNet` chroni wyuczone filtry splotowe. Nie oznacza to jednak, że CapsNet otrzymuje lub wykorzystuje te cechy — jego aktualna metoda `forward` ignoruje `word_context`.
3. **Selekcja danych do kolejnego modułu (`run_export_and_report_stage`):**  
   Po zakończeniu treningu skrypt kalibruje próg odcięcia szumu (`calibrate_blank_threshold`) oraz przeszukuje siatkę parametrów niepewności (`T`, `conf`, `margin`) za pomocą `optimize_uncertainty_thresholds`. Następnie `export_error_crops_for_capsnet` (wspierany przez `CognitiveSegmentationAgent` tnący po minimach profilu atramentu VPP) wycina pojedyncze znaki i dzieli je na zbiory `pure`, `tricky`, `squeezed` oraz `hard_case` dla treningu **DeepCapsNet**.

## Dokumentacja Potoku Przetwarzania i Uczenia: `ResNetCRNNWordRecognition.py`

Pełny potok działania w pliku `ResNetCRNNWordRecognition.py` został zaprojektowany jako wieloetapowa maszyna stanów zarządzana przez funkcję `main()`. Cały proces — od inicjalizacji środowiska po eksport gotowych wag oraz danych dla sieci kapsułkowej — przebiega według poniższego schematu.

---

### 1. Inicjalizacja środowiska, tracking i stan procesu (`main`)

* **Determinizm i zasoby:** Skrypt wymusza deterministyczne zachowanie obliczeń (`seed_everything(3407)`), blokuje niedeterministyczne algorytmy cuDNN, ustawia metodę uruchamiania procesów podrzędnych na `spawn` (bezpieczną dla CUDA i HDF5) oraz obniża priorytet procesu w systemie operacyjnym.
* **Śledzenie eksperymentów (`init_tracking`):** Inicjalizuje lokalny `SummaryWriter` (TensorBoard) oraz próbuje nawiązać połączenie z serwerem **MLflow** (w sieci Dockera `htr_mlflow:5000` lub lokalnie `127.0.0.1:5001`). Jeśli serwer nie odpowiada w ciągu 25 s, następuje automatyczny fallback na lokalny katalog `mlruns`.
* **Słownik i koder (`HTREncoder`):** Ładuje polski alfabet z `HTRVocabulary` (wymuszając token `[blank]` pod indeksem `0`) oraz parsuje korpus `clean_corpus.txt` (`load_sjp_dictionary`), filtrując słowa pod kątem długości (4–13 znaków), obecności samogłosek i braku nienaturalnych zbitek literowych (wybierając 50% słów z polskimi diakrytykami i 50% bez nich).
* **Mechanizm wznawiania (Checkpointing & Markers):** Przed uruchomieniem treningu skrypt sprawdza istnienie plików markerów (`main_complete.txt`, `fine_complete.txt`, `alignment_complete.txt`) oraz wczytuje historię (`training_history.json`) i wagi z najlepszego checkpointu (`best_cer_model.pth`). Pozwala to na bezstratne wznowienie potoku dokładnie od przerwanego etapu.

---

### 2. Przygotowanie i strumieniowanie danych (`Dataset` & `DataLoader`)

Potok łączy dwa źródła danych za pomocą `ConcatDataset`:

1. **Zbiór rzeczywisty (`IAMWordDataset`):** Odczytuje obrazy słów w skali szarości z pliku HDF5 (`clean_dataset_processed.h5`). W locie odwraca polaryzację (wymuszając biały atrament na czarnym tle), progowaniem usuwa szum tła, przycina obraz do ścisłego obrysu atramentu (`boundingRect`) i skaluje proporcjonalnie do stałej wysokości `IMAGE_HEIGHT = 64` px.
2. **Zbiór syntetyczny (`PolishSyntheticDataset` + `PolishCharStitcher`):** Ponieważ zbiór IAM nie zawiera polskich znaków diakrytycznych, generator ładuje wyizolowane glify z `dataset.npz` (PHSF) i w locie skleja z nich polskie słowa. Algorytm nakłada wspólne pochylenie wyrazu, symuluje kerning (nachodzenie znaków) oraz w 70% przypadków łączy małe litery kwadratowymi krzywymi Béziera, imitując naturalną kursywę i ligatury.

#### Augmentacje i składanie wsadów
* **Transformacje (`get_augmentations`):** W fazie *Main* stosowane są silne zniekształcenia specyficzne dla HTR (`AdvancedHTRAugmentor`): rozlewanie atramentu (`ink_bleeding`), zmienny nacisk pióra (`variable_stroke`), fałszywe fragmenty sąsiednich wierszy (`phantom_elements`), zniekształcenia elastyczne/optyczne oraz `CoarseDropout`. W fazie *Fine-tune* zniekształcenia są łagodzone.
* **Dynamiczny padding (`collate_fn_dynamic`):** Każdy obraz otrzymuje marginesy boczne (`side_pad = 16`) oraz minimalną szerokość wymaganą przez CTC (`len(label) * 12 + 32`). Obrazy w batchu (`BATCH_SIZE = 4`) są dopełniane do najszerszego elementu w danym wsadzie, a funkcja zwraca wektor `original_widths`, aby `CTCLoss` ignorował pustą przestrzeń po prawej stronie słowa.
* **Balansowanie klas (`build_length_balanced_sampler`):** `WeightedRandomSampler` dynamicznie zmienia wagi losowania w trakcie epok: na początku faworyzuje długie słowa (nauka pamięci sekwencyjnej), a z biegiem czasu płynnie przenosi priorytet na słowa zawierające polskie znaki diakrytyczne.

---

### 3. Architektura modelu

Przetwarzanie tensora wejściowego $(B, 1, 64, W)$ przebiega przez cztery wyspecjalizowane moduły:

1. **Geometryczna rektyfikacja (`ScRN_STN`):** Sieć lokalizująca przewiduje przesunięcia 20 symetrycznych punktów kontrolnych (góra/dół) na przeskalowanym podglądzie $(32, 64)$, wylicza macierz transformacji Thin-Plate Spline (TPS) i prostuje krzywizny tekstu na obrazie w oryginalnej rozdzielczości.
2. **Ekstrakcja cech wizualnych (`cnn`):** Zmodyfikowany **ResNet-18** ze zmienionymi krokami (`stride=(2, 1)` w `MaxPool`, `layer2` i `layer3` oraz `(1, 1)` w `layer4`). Redukuje wysokość obrazu 16-krotnie (do $H=4$), ale szerokość tylko 2-krotnie, co pomaga zachować kroki czasowe dla wąskich liter (problem *minim counting* przy `m`, `n`, `u`, `i`). Na końcu kręgosłupa umieszczono konwolucję deformowalną (`DeformableFeatureExtractor`) śledzącą pochyły atrament oraz blok uwagi kanałowo-przestrzennej (`CRAMBlock`) odszumiający tło.
3. **Redukcja pionowa (`map_to_seq` + `VisualAttention`):** Warstwa $1 \times 1$ redukuje kanały z 512 do 256, po czym moduł `VisualAttention` wylicza wagi Softmax wzdłuż osi wysokości, zastępując klasyczny pooling uczoną sumą ważoną. Następnie `SpatialDropout1D` wyłącza całe kanały cech, a konwolucja 1D rzutuje reprezentację do 128 kanałów.
4. **Modelowanie sekwencji i głowice (`EnhancedBiLSTM`):** Dwuwarstwowy dwukierunkowy LSTM ($2 \times 512 = 1024$ cechy) z inicjalizacją ortogonalną, biasem bramki zapominania ustawionym na `1.0` oraz `LayerNorm`. Wyjście trafia do klasyfikatora liniowego (logity znaków dla CTC) oraz pomocniczych projekcji (`transformer_projection` i `contrastive_projection`) wykorzystywanych przy fuzji z kolejnymi modułami systemu.

---

## 4. Trzyetapowy proces uczenia

Trening wykorzystuje precyzję mieszaną (`bfloat16`), optymalizator z rozdzielonym *weight decay* (bez kary dla biasów i warstw normalizacji) oraz akumulację gradientów emulującą większe wsady:

| Etap | Epoki / LR | Optymalizator i Scheduler | Funkcja straty i mechanizmy | Cel etapu |
| :--- | :--- | :--- | :--- | :--- |
| **1. Main**<br>(`run_main_stage`) | `17` epok<br>`LR = 2.5e-4`<br>Acc steps: `16` | **NAdam**<br>+ `OneCycleLR` (`pct_start=0.15`) | `CTCLoss` ważony kategorią słowa + regularyzacja entropijna (`-0.0005 * H`). Automatyczny benchmark dobiera `num_workers`. | Zbudowanie odpornych reprezentacji wizualnych i geometrycznych (STN). |
| **2. Fine-tune**<br>(`run_fine_tune_stage`) | `8` epok<br>`LR = 1e-4 -> 1e-6`<br>Acc steps: `8` | **SGD** (Nesterov, `mom=0.9`)<br>+ `CosineAnnealingLR` | `focal_ctc_loss` (z malejącym harmonogramem $\gamma: 2.0 \to 1.2$) + Label Smoothing (`0.02`) + **EMA** (`decay=0.999`). | Precyzyjne dostrojenie detali pisma, redukcja przeuczenia i wygładzenie wag przez EMA/SWA. |
| **3. Alignment**<br>(`run_alignment_stage`) | `3` epoki<br>`LR = 1e-5`<br>Acc steps: `8` | **SGD** (`mom=0.9`)<br>+ osobny SGD (`lr=0.5`) dla centroidów | Zamrożony backbone `cnn`. Aktywne `focal_ctc_loss` + **`CenterLoss`** ($\lambda=0.0001$) + **`inter_class_separation_loss`** ($\lambda=0.0005$). | Porządkowanie wybranych reprezentacji klatek CRNN przed kalibracją niepewności i eksportem wycinków. |

---

## 5. Kalibracja, dekodowanie i eksport pod CapsNet (`run_export_and_report_stage`)

Po zakończeniu treningu model jest przełączany w tryb ewaluacji (`CRNN_Aligned_for_CapsNet.pth` / `best_cer_model.pth`) i wykonuje następujące kroki:

1. **Kalibracja progu ciszy (`calibrate_blank_threshold`):** Testuje progi pewności na zbiorze walidacyjnym, wymuszając token `[blank]` dla klatek poniżej progu, aby wyeliminować pomyłki modelu na pustym tle.
2. **Dekodowanie hybrydowe (`decode_beam_search`):** Najpierw powstaje odczyt zachłanny z klatek CTC. Dla niepewnego odczytu `pyctcdecode` przeszukuje alternatywne ścieżki z leksykonem unigramów SJP + IAM (`alpha=0.2`, `beta=0.5`); leksykon jest listą dopuszczanych/ocenianych słów, a nie modelem składni ani analizatorem fleksji. SJP jest filtrowany do słów 4–13-literowych z alfabetu HTR, z samogłoską i bez długich skupień samogłosek/spółgłosek, a lista jest równoważona pod kątem słów z polskimi znakami (docelowo do 30 tys.); dołącza się też słowa IAM występujące co najmniej dwa razy. Kandydat dekodera nie jest bezwarunkowo akceptowany: musi przejść kontrolę leksykonu, proporcji długości (`0.75–1.35`), dystansu edycyjnego, pierwszej litery i wielkości litery początkowej. Odczyt wizualny zostaje zachowany m.in. przy niskiej entropii (`< 0.35`) i średniej pewności znaków `>= 0.85`, a także przy chronionym dywizie/interpunkcji. Jeśli `pyctcdecode` nie jest zainstalowany, ścieżka przechodzi na dekodowanie zachłanne bez leksykonu.

   W systemie są więc trzy różne mechanizmy, których nie należy nazywać jednym „słownikiem”: `HTRVocabulary` definiuje alfabet klas znaków; leksykon SJP/IAM wspiera wyłącznie dekodowanie CTC; ByT5 wykonuje późniejszą korektę kontekstową, używając tekstu OCR, znacznika języka, markerów `<unc>` i kontekstu poprzedniej linii. `SpellChecker` i `PersistentAuthorMemory` są inicjalizowane w `TransformerRefiner`, ale obecnie nie są używane w jego metodzie `refine`.
3. **Optymalizacja progów niepewności (`optimize_uncertainty_thresholds`):** Przeszukiwanie siatki parametrów (Grid Search dla temperatury $T$, progu pewności `conf` oraz marginesu między 1. a 2. kandydatem `margin`), aby zmaksymalizować precyzję przy zachowaniu wymaganego poziomu wyłapywania błędów (Recall).
4. **Ekstrakcja wycinków znaków dla CapsNet (`export_error_crops_for_capsnet`):**
   * Wykorzystuje wyrównanie CTC oraz agenta `CognitiveSegmentationAgent` (analiza profilu rzutowania pionowego atramentu — VPP), aby precyzyjnie przecinać ligatury między sąsiednimi literami.
   * Weryfikuje proporcje wycinka oraz gęstość tuszu (odrzucając puste paski i kleksy), a następnie centruje znak na płótnie $64 \times 64$ px (skala 48 px dla liter, 20 px dla drobnej interpunkcji).
   * Kategoryzuje próbki na `hard_case` (błędna predykcja), `squeezed` (ściśnięte znaki), `tricky` (niestabilność przy przesunięciu o 2 px lub mylone pary z `confusion_config.json`) oraz `pure` (pewne wzorce).
   * Dla trudniejszych próbek `CurriculumDataAgent` aplikuje kontrolowane deformacje, a całość zapisywana jest w `output_data/crnn_crops` w parach `.png` + `.npz` (zawierających m.in. uśredniony, 256-wymiarowy wektor z projekcji CRNN i rozkład `crnn_probs`).
5. **Raportowanie końcowe:** Generuje raport tekstowy (`final_thesis_report_words.txt`), metryki CER/WER w podziale na długość słów (`final_metrics_report_words.json`), mapę uwagi przestrzennej CRAM oraz wykres pokrycia niepewności, po czym kopiuje wszystkie artefakty do katalogu eksportowego (`EXPORT_DIR`).

# Moduł 2: Lokalna analiza morfologii znaków: Sieć Kapsułkowa

Warunkowa weryfikacja niejednoznacznych znaków wskazanych przez `ResNetCRNN` z wykorzystaniem ekwiwariantnej sieci kapsułowej. Choć wywołania przekazują CapsNetowi również wektor kontekstu i opinię CRNN, aktualny `CapsNet.forward` nie wykorzystuje tych argumentów.

* **Warunkowa weryfikacja niejednoznacznych znaków:** uruchamiana dla wycinków o niskim marginesie top-2, wysokiej entropii lub należących do par z macierzy pomyłek.
* **Ograniczenie CRNN:** analiza całościowa wyrazu bazuje na sztywnej siatce kroków czasowych. Przy nieregularnym piśmie lub ligaturach granice ramek mogą niekorzystnie przeciąć znak, zniekształcając jego lokalny podział i prowadząc do błędnej interpretacji kształtu.
* **Rola CapsNet:** ocena geometrii 2D wyizolowanego glifu; informacja o kontekście sekwencyjnym jest przekazywana przez wywołanie, lecz obecnie nie wpływa na wynik modelu.

## 1. Dane przekazywane z CRNN do modułu kapsułkowego

Eksport treningowy oraz inferencja przygotowują wycinek obrazu i metadane dla kandydatów wybranych przez CRNN. Warto rozróżnić dane, które kod przekazuje do `CapsNet.forward`, od danych, które ta metoda faktycznie wykorzystuje:

| Element pakietu | Wymiar / Format | Rola w module DeepCapsNet | 
| ----- | ----- | ----- | 
| **Obraz wycinka (`*.png`)** | `64 × 64 px`, skala szarości (`uint8`), białe tło | Eksport treningowy wycina region wyznaczony przez wyrównanie CTC i minima VPP, a następnie skaluje glif do płótna `64 × 64` (zwykle do `48 px`; drobna interpunkcja do `20 px`). W inferencji wycinek jest analogicznie normalizowany do wejścia CapsNetu. |
| **Wektor kontekstu (`context_vector`)** | `256` wartości na wycinku CRNN | `transformer_projection` rzutuje do `256` wymiarów pierwszą, skierowaną w przód połowę wyjścia BiLSTM (`recurrent_features[..., :512]`); eksport uśrednia trzy kroki `[t-1, t, t+1]` (z obcięciem okna na brzegach sekwencji). W `HardCharsDataset` wektor jest dopełniany zerami do `1024`, ale `CapsNet.forward` obecnie nie korzysta z argumentu `word_context`. |
| **Rozkład CRNN (`crnn_probs`)** | `C` wartości dla kroku CTC | Zapisuje rozkład klas dla kroku powiązanego z wycinkiem. Jest przekazywany do `CapsNet.forward`, ale w aktualnej implementacji nie wpływa na obliczane przez CapsNet wyniki. |
| **Pewność i geometria** | skalar pewności oraz 7 wartości `boundaries` | Pewność jest przekazywana jako argument, ale nie jest używana w `CapsNet.forward`. Wektor `boundaries` opisuje położenie/proporcje glifu i jest kodowany przez `boundary_encoder`, więc może zmieniać normy klas kapsuł. |
| **Etykieta trudności** | `pure`, `tricky`, `squeezed`, `hard_case` | W danych treningowych określa kategorię próbki i wpływa na jej dobór oraz augmentacje; nie jest wejściem do klasyfikatora podczas inferencji. |

### Okna czasowe i przestrzenne CRNN → CapsNet

CRNN nie dzieli wejściowego słowa na stałe, niezależne okna znaków. Otrzymuje cały wyraz o wysokości `64 px` i zmiennej szerokości, a CTC przypisuje predykcje do kolejnych kroków czasowych. Backbone redukuje szerokość obrazu około dwukrotnie (`T ≈ W/2`); każdy stan BiLSTM jest kontekstowy dla całej sekwencji, a nie tylko dla lokalnego fragmentu. Granice pojedynczego glifu są przybliżane dopiero wtedy, gdy znak trzeba wyciąć dla CapsNetu.

**Polaryzacja wejścia CRNN:** trening `IAMWordDataset` odwraca obrazy do białego atramentu na czarnym tle i normalizuje je przez `mean=0.8491`, `std=0.2259`. `process_for_crnn` zwraca kanoniczny czarny atrament na białym tle, dlatego przed podaniem do CRNN inferencja musi ponownie odwrócić polaryzację; prawy padding również powinien odpowiadać czarnemu tłu po normalizacji. Samo `process_for_crnn` nie przygotowuje jeszcze tensora w konwencji treningowej.

Sposób wyznaczenia wycinka zależy od ścieżki:

* **Eksport treningowy (`export_error_crops_for_capsnet`):** wyrównanie CTC wyznacza sąsiednie kroki/piki, a `CognitiveSegmentationAgent` szuka cięcia w profilu pionowym atramentu (VPP). Kontekst dla kroku `t` jest średnią stanów CRNN z indeksów `t-1`, `t`, `t+1`; wektor pochodzi z projekcji `512 → 256` skierowanej w przód, a nie z pełnego, 1024-wymiarowego wyjścia dwukierunkowego BiLSTM.
* **Selektor w `TransformerDictionaryRefinement.py`:** dla kroku `t` środek okna obrazu to `(t + 0.5) × W/T`. Połowa szerokości okna wynosi `int((W/T × factor)/2)`, gdzie `factor=2.8` normalnie i `3.5` w trybie intensywnym. Kandydaci oddaleni o najwyżej `3` kroki są łączeni w grupę; z grupy wybierany jest reprezentatywny krok, a wycinek obejmuje połączony zakres.
* **Selektor aplikacyjny w `App/CRNNCNTRHCR.py`:** dla kandydatów najpierw przeszukuje VPP w promieniu `1.5` kroku CRNN, wyznacza środek ważony atramentem i tworzy okno `±24 px`. Kandydaci odlegli o najwyżej `2` kroki są grupowani; przed inferencją CapsNetu wycinek jest sprawdzany także z przesunięciami `-4`, `0` i `+4 px`.

W selektorze z `TransformerDictionaryRefinement.py` kandydat jest kierowany do weryfikacji przy niskiej pewności Top-1 lub marginesie Top-1–Top-2 poniżej `0.18`; progi pewności są podnoszone dla klas ryzykownych (do `0.75` dla ryzyka z macierzy pomyłek i `0.85` dla wskazanych znaków polskich). Te progi nie są tym samym co rozmiar okna przestrzennego.

**Ważne ograniczenie implementacji:** ścieżki aplikacji i modelu refiner przekazują do CapsNetu `word_context`, `confidence` oraz `crnn_probs`, ale aktualny `CapsNet.forward` ich nie odczytuje. Jedynymi dodatkowymi danymi wejściowymi poza obrazem, które w tej metodzie wpływają na wynik, są `boundaries`. Parametr konstruktora `context_dim=1024` sam w sobie nie tworzy fuzji. W konsekwencji obecny CapsNet klasyfikuje głównie obraz wycinka (oraz, jeśli podano, jego geometrię); nie należy opisywać jego predykcji jako warunkowanej kontekstem sąsiednich liter, dopóki fuzja nie zostanie rzeczywiście zaimplementowana.

## 2. Architektura sieci i uzasadnienie kluczowych parametrów

### 2.1. Dlaczego sieci kapsułowe zamiast klasycznego CNN?

Warstwy `MaxPool2d` w klasycznych sieciach splotowych zapewniają niezmienniczość przesunięciową, ale odrzucają dokładną informację o wzajemnym położeniu detali. W polskim piśmie odręcznym to właśnie relacja geometryczna rozstrzyga o klasie znaku:

* położenie kreski względem korpusu (`z` $\leftrightarrow$ `ź`),

* obecność i położenie kropki (`i` $\leftrightarrow$ `l`),

* podpięcie ogonka pod dolną częścią litery (`e` $\leftrightarrow$ `ę`),

* ukośne przekreślenie laski (`l` $\leftrightarrow$ `ł`).

### 2.2. Kluczowe mechanizmy architektoniczne

| Komponent | Parametr / Mechanizm | Uzasadnienie techniczne | 
| ----- | ----- | ----- | 
| **Wektory kapsuł i Squash** | $\mathbf{v}_j \in \mathbb{R}^d$, aktywacja $\mathbf{v}_j = \frac{\Vert{}\mathbf{s}_j\Vert{}^2}{1 + \Vert{}\mathbf{s}_j\Vert{}^2} \frac{\mathbf{s}_j}{\Vert{}\mathbf{s}_j\Vert{}}$ | Długość wektora $\Vert{}\mathbf{v}_j\Vert{} \in [0, 1)$ reprezentuje prawdopodobieństwo wystąpienia klasy, a jego kierunek w przestrzeni $d$-wymiarowej koduje parametry instancji (pochylenie, skalę, położenie detalu). | 
| **Kaskada `ConvCaps` (DeepCaps)** | Stopniowy wzrost wymiaru kapsuły ($d: 8 \to 16 \to 32$) przy lokalnym polu recepcyjnym | Pełny routing „każdy z każdym” na obrazie `64 × 64` dla \~94 klas przekroczyłby budżet **6 GB VRAM**. Kaskada kapsuł konwolucyjnych z routingiem 3D buduje hierarchię cech (*kreski/łuki* $\to$ *znaki diakrytyczne* $\to$ *pełny glif*) przy niskim zużyciu pamięci. | 
| **Routing by Agreement** | `num_routing = 3` | Pojedyncza iteracja sprowadza się do zwykłego uśredniania bez weryfikacji zgodności przestrzennej; powyżej 3–4 iteracji współczynniki sprzężenia $c_{ij}$ ulegają nadmiernej polaryzacji, pogarszając odporność na niestaranne pismo. | 
| **Głowica rekonstrukcyjna** | Dekoder odtwarzający obraz `64 × 64` z wektora aktywnej kapsuły | Maskowanie zerami wszystkich klas poza klasą prawdziwą zmusza kapsuły do kodowania rzeczywistej geometrii glifu zamiast szumu tła. | 
| **Kontekst CRNN** | `word_context` jest argumentem wejściowym (`256` wartości w eksportowanych wycinkach) | Jest przekazywany przez wywołania treningowe/inferencyjne, ale aktualny `CapsNet.forward` go nie wykorzystuje; wpływ kontekstu na decyzję nie jest obecnie realizowany. Rozróżnienie wielkości liter może natomiast korzystać z aktywnie używanego wektora `boundaries`. |

## 3. Funkcja celu i optymalizacja przestrzeni kapsuł

### 3.1. Margin Loss

Pozwala na jednoczesną ewaluację wielu hipotez (istotne przy sklejonych znakach z kategorii `squeezed`) i wymusza wyraźny margines separacji między klasą docelową ($T_k = 1$) a pozostałymi klasami:

$$
\mathcal{L}_{\text{margin}} = \sum_{k=1}^{C} \Big[ T_k \max(0, m^+ - \Vert{}\mathbf{v}_k\Vert{})^2 + \lambda (1 - T_k) \max(0, \Vert{}\mathbf{v}_k\Vert{} - m^-)^2 \Big]
$$

* **Progi marginesu (**$m^+ = 0.9$**,** $m^- = 0.1$**):** wymuszają wysoką aktywację wyłącznie dla właściwego glifu i tłumią fałszywe pobudzenia wizualnie podobnych liter.

* **Współczynnik tłumienia (**$\lambda = 0.5$**):** przy dużej liczbie klas ($C \approx 94$) zapobiega zapadaniu się długości wszystkich wektorów kapsuł na początku treningu.

### 3.2. Łączna strata z regularyzacją rekonstrukcji

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{margin}} + \alpha_{\text{rec}} \cdot \mathcal{L}_{\text{MSE}}(\mathbf{X}, \hat{\mathbf{X}})
$$

Niewielka waga $\alpha_{\text{rec}}$ utrzymuje priorytet klasyfikacji nad odtwarzaniem pikseli, jednocześnie stabilizując wektory cech geometrycznych.

## 4. Podział procesu uczenia na 3 etapy (`MAIN` $\rightarrow$ `FINE_TUNE` $\rightarrow$ `HARD_MINING`)

Trening modułu `DeepCapsNet` jest rozdzielony na trzy sekwencyjne etapy o malejącym kroku uczenia i rosnącym udziale trudnych przypadków wyekstrahowanych z `ResNetCRNN`:

```
[ETAP 2A: MAIN] ──► Uniwersalne prymitywy geometryczne (eMNIST + dostępne PHSF/PURE)
       │
       ▼
[ETAP 2B: FINE_TUNE] ──► Adaptacja (eMNIST + dostępne PURE/PHSF)
       │
       ▼
[ETAP 2C: HARD_MINING] ──► Naprawa błędów (dostępne dane domenowe + kotwica eMNIST, niski LR)

```

### Zestawienie porównawcze etapów

| Parametr / Cecha | Etap 2A: `MAIN` | Etap 2B: `FINE_TUNE` | Etap 2C: `HARD_MINING` | 
| ----- | ----- | ----- | ----- | 
| **Zbiory danych** | `eMNIST` + dostępne `PHSF` i `PURE` | `eMNIST` + dostępne `PURE` i `PHSF` | Dostępne `HARD_CASE`, `TRICKY`/`SQUEEZED`, `PURE`, `PHSF` oraz kotwica `eMNIST` |
| **Charakterystyka LR i regularyzacji** | Wyższy LR z harmonogramem wygaszania; standardowe augmentacje afiniczne i elastyczne | Niższy LR; łagodne augmentacje chroniące drobne znaki; próbki CRNN zawierają metadane kontekstu, lecz bieżący `CapsNet.forward` ich nie wykorzystuje | Bardzo niski LR (ochrona przed katastroficznym zapominaniem); próbki filtrowane przez `CurriculumDataAgent` | 
| **Główny cel techniczny** | Wyuczenie stabilnego routingu kapsuł na czystych wzorcach (kreski, łuki, pętle, kąty). | Dopasowanie do rzeczywistych wycinków z segmentatora CRNN oraz rozdzielenie par z `confusion_config.json`. | Podniesienie skuteczności na najtrudniejszych ligaturach i sklejonych znakach, gdzie CRNN popełnił błąd. | 
| **Co symuluje** | Naukę elementarnego alfabetu i podstawowych kształtów geometrycznych na dużym wolumenie danych. | Przyglądanie się pod lupą podobnym literom (`a/ą`, `e/ę`, `l/ł`, `z/ź/ż`, `n/m`, `a/o`). | Trening naprawczy na własnych potknięciach z wcześniejszego etapu rozpoznawania. | 

Zbiory są włączane warunkowo, gdy zawierają próbki. W `HARD_MINING` udziały docelowe wynoszą odpowiednio `0.25` (`HARD_CASE`), `0.15` (`TRICKY`/`SQUEEZED`), `0.20` (`PURE`), `0.20` (`PHSF`) i `0.20` (`eMNIST`); udziały są ponownie normalizowane po pominięciu pustych zbiorów. Faza `FINE_TUNE` nie używa `TRICKY` ani `SQUEEZED` — korzysta z `eMNIST` oraz dostępnych danych `PURE` i `PHSF`.

| Kategoria | Znaczenie |
| --- | --- |
| `PURE` | CRNN rozpoznał znak poprawnie z pewnością co najmniej `0.70`; próbki są losowane, z priorytetem dla rzadkich znaków. |
| `HARD_CASE` | CRNN pomylił znak (`pred_char != char_gt` przy zgodnej liczbie pików i znaków etykiety); etykietą docelową pozostaje znak prawdziwy. |
| `TRICKY` | Próbka niepewna lub niestabilna: m.in. rozbieżność po przesunięciu obrazu albo konkurencyjna klasa z grupy mylonych znaków. |
| `SQUEEZED` | Sąsiednie piki CTC są oddalone o najwyżej dwa kroki czasowe — sygnał ciasnego, trudnego wyrównania znaków. |
| `PHSF` / `eMNIST` | Osobne źródła danych znakowych; nie są kategoriami błędów CRNN. |

#### Różnica danych między `MAIN` i `FINE_TUNE`

Obie fazy korzystają z tych samych rodzajów źródeł: treningowego `eMNIST` oraz — jeśli są dostępne — `PURE` i `PHSF`. Główna różnica to proporcje próbkowania: `MAIN` buduje bazę na eMNIST, a `FINE_TUNE` zwiększa udział wycinków domenowych.

| Dostępne źródła | Wagi `MAIN` (eMNIST / PURE / PHSF) | Wagi `FINE_TUNE` (eMNIST / PURE / PHSF) |
| --- | --- | --- |
| Wszystkie trzy | `0.50 / 0.20 / 0.35` (po normalizacji ok. `47.6% / 19.0% / 33.3%`) | `0.25 / 0.40 / 0.35` |
| Tylko `PURE` spośród źródeł domenowych | `0.75 / 0.25 / —` | `0.55 / 0.45 / —` |
| Tylko `PHSF` spośród źródeł domenowych | `0.70 / — / 0.35` (po normalizacji ok. `66.7% / — / 33.3%`) | `0.55 / — / 0.45` |
| Brak `PURE` i `PHSF` | `1.00 / — / —` (sam eMNIST) | `1.00 / — / —` (sam eMNIST) |

W obu fazach dostępne próbki `PURE` dzielone są deterministycznie na trening i walidację w proporcji `90/10`; `PHSF` trafia do treningu, a osobna ewaluacja wykorzystuje eMNIST test i — gdy istnieje — walidacyjne `PURE`. Transformacje pozostają takie same między tymi fazami: eMNIST dostaje silne augmentacje, a `PURE` i `PHSF` standardowe augmentacje domenowe. Zmienia się więc przede wszystkim **udział danych**, nie ich etykiety ani rodzaj transformacji.

Faza `HARD_MINING` nie jest uznawana za ukończoną, jeśli dostępna jest wyłącznie kotwica `eMNIST`. Flaga ukończenia jest zapisywana po treningu z co najmniej jednym niepustym zbiorem domenowym (`HARD_CASE`, `TRICKY`/`SQUEEZED`, `PURE` lub `PHSF`) i zawiera marker `done_with_domain_data`. Starsza flaga z samym `done` nie powoduje pominięcia tej fazy.

### Dlaczego taki podział jest krytyczny dla jakości kaskady?

1. **Oddzielenie nauki kształtu od szumu segmentacji (`MAIN`** $\rightarrow$ **`FINE_TUNE`):**

   Wycinki pochodzące bezpośrednio z `ResNetCRNN` zawierają fragmenty sąsiednich liter na obrzeżach klatki. Rozpoczęcie uczenia od dużego zbioru czystych znaków (`eMNIST + PHSF + PURE`) pozwala najpierw ustabilizować routing kapsuł bez zakłóceń brzegowych.

2. **Kontrolowane dawkowanie zniekształceń (`CurriculumDataAgent`):**

   Podczas eksportu z CRNN próbki bardzo trudne (`conf < 0.40`) otrzymują wyłącznie delikatne przekształcenia ochronne (`protective_transform`: obrót $\pm 2^\circ$, przesunięcie $2\%$), aby nie zniszczyć ligatur i ogonków, natomiast próbki łatwiejsze poddawane są silniejszym deformacjom.

3. **Ochrona przed zapominaniem w `HARD_MINING`:**

   Niski współczynnik uczenia w ostatniej fazie pozwala skorygować granice decyzyjne na zbiorze `HARD_CASE` bez obniżania skuteczności osiągniętej wcześniej na czystych próbkach `PURE`.

# Dokumentacja Potoku Przetwarzania i Uczenia Sieci Kapsułkowej

Pełny potok w pliku `DeepCapsNetCharRecognition.py` realizuje drugi etap kaskadowego systemu HTR. Jego zadaniem jest precyzyjna klasyfikacja pojedynczych, trudnych lub niejednoznacznych znaków wyciętych przez model `ResNetCRNN` oraz dostarczenie rozkładu kandydatów Top-3 wraz z miarami pewności dla modułu językowego.

---

## 1. Inicjalizacja środowiska, słownika i mechanizm wznawiania

* **Determinizm i optymalizacja GPU:** Skrypt ustawia ziarna losowości (`seed_everything(3407)`), aktywuje `cudnn.benchmark = True`, wymusza wysoką precyzję mnożenia macierzy (`float32_matmul_precision("high")`) oraz wyłącza wielowątkowość OpenCV (`cv.setNumThreads(0)`), aby uniknąć zakleszczeń w `DataLoader`.
* **Wspólny alfabet znaków i strefy pisma (`CharLabelEncoder`, `get_zone_mapping`):** `HTRVocabulary.default_polish_htr()` definiuje dozwolone klasy znaków i mapowanie znak↔indeks; `[blank]` CTC jest dodawany pod indeksem `0`. To alfabet modelu, a nie słownik słów używany przez dekoder. Każda klasa przypisywana jest do jednej z trzech stref geometrycznych pisma:
  * `0` — strefa górna/pełna (wielkie litery, cyfry, znaki z wydłużeniem górnym: `b, d, f, h, k, l, t, Ł, Ś, Ź, Ż, Ć, Ń, Ó`),
  * `1` — strefa środkowa (standardowe małe litery: `a, c, e, m, n, o...`),
  * `2` — strefa dolna z wydłużeniem pod linię bazową (`g, j, p, q, y, ą, ę, przecinek, średnik`).
* **Tracking i Checkpointing:** Logowanie metryk i wizualizacji odbywa się poprzez **MLflow** (eksperyment `CapsNet_Training_Phases`). Stan potoku kontrolowany jest plikami flag w katalogu `checkpoints/hcr` (`completed_Sam_eMNIST.flag`, `completed_Fine-tune+PURE.flag`, `completed_Hard-mining_na_bledach_CRNN.flag`), co pozwala wznowić uczenie dokładnie od przerwanej fazy.

---

## 2. Przygotowanie, standaryzacja geometryczna i strumieniowanie danych

Potok integruje trzy źródła danych za pomocą adaptera `UniversalContextWrapper`, który ujednolica format każdej próbki do 8-elementowej krotki: `(img_tensor, label, zone_id, boundaries, context_vec, source_quality_weight, crnn_probs, lang_id)`.

1. **Zbiór eMNIST (`EMNISTWithContext`):** Zawiera 62 klasy alfanumeryczne. Ponieważ znaki eMNIST są domyślnie obrócone i odbite, funkcja `prepare_emnist_sample` dokonuje ich korekty (-90° i odbicie lustrzane w poziomie).
2. **Zbiór PHSF (`PHSFDataset`):** Ładuje polskie znaki diakrytyczne oraz interpunkcję z archiwum `dataset.npz`, mapując indeksy PHSF na docelowy słownik HTR.
3. **Wycinki z CRNN (`HardCharsDataset`):** Odczytuje wyizolowane przez pierwszy etap potoku wycinki obrazów (`.png`) wraz z towarzyszącymi plikami `.npz` (zawierającymi 256-wymiarowy wektor po projekcji CRNN, rozkład `crnn_probs` oraz — zależnie od eksportera — metadane). Wektor kontekstu o innej długości jest dopełniany zerami lub przycinany do `1024` przez adapter danych. Wycinki dzielone są na kategorie: `pure`, `hard_case`, `tricky` oraz `squeezed`. Mimo przekazania wektora do modelu, bieżący `CapsNet.forward` go nie wykorzystuje.

### Kluczowe mechanizmy normalizacji i augmentacji

* **Czyszczenie i centrowanie wycinków (`_clean_and_center_crop`):** Za pomocą analizy składowych spójnych (`connectedComponentsWithStats`) usuwa fragmenty sąsiednich liter dotykające bocznych krawędzi kadru, zachowując jednak znaki diakrytyczne (kropki, ogonki, kreski) i oryginalne położenie pionowe znaku na płótnie $64 \times 64$ px.
* **Skalowanie strefowe (`ZoneAwareCanonicalScale`):** Dopasowuje wysokość i przesunięcie pionowe izolowanych znaków eMNIST/PHSF do proporcji typowych dla danej strefy (`zone 0/1/2`) w wycinkach rzeczywistych `PURE`.
* **Geometria znaku (`_compute_boundaries_from_tensor`):** Wyznacza 7-elementowy wektor opisujący znormalizowane granice atramentu (`rel_x1, rel_x2, y_top, y_bottom, rel_h, rel_cy, raw_aspect_ratio`), kluczowy przy rozróżnianiu wielkich i małych liter o identycznym kształcie (np. `c/C`, `o/O`, `s/S`, `z/Z`).
* **Specjalistyczne augmentacje domeny HTR:**
  * `SyntheticNeighborBleed` — dokleja przy bocznych krawędziach fragmenty sąsiednich liter oraz ukośne łączniki kursywy;
  * `_morphological_stroke` — stosuje erozję/dylatację, aby pocienić gruby atrament eMNIST do grubości pióra w zbiorze `PURE`;
  * `AdversarialInkNoisingAgent` — wycina losowe dziury w atramencie i dodaje szum krawędziowy, wymuszając na kapsułkach analizę strukturalną zamiast polegania na gładkich konturach;
  * `EdgeErasing` — symuluje zbyt ciasne przycięcie ramki detekcji (bounding box).

---

## 3. Architektura modelu (`CapsNet`)

Przetwarzanie obrazu $(B, 1, 64, 64)$ przebiega przez siedem wyspecjalizowanych bloków:

1. **Rekonstrukcja ciągłości i wyrównanie (`FastMorphologyFilter` + `AffineSTN`):** Szybki filtr morfologiczny (`MaxPool2d` + uśrednianie) domyka przerwane pociągnięcia pióra, a moduł `AffineSTN` wykonuje ograniczoną transformację afiniczną (skala $[0.75, 1.25]$, pochylenie $[-0.25, 0.25]$), centrując znak.
2. **Ekstraktor cech (`backbone`):** Składa się z bloków rezydualnych (`ResidualBlock` z uwagą kanałową `SEBlock`), konwolucji deformowalnej (`DeformableBlock` z `GroupNorm` i przycinaniem przesunięć do $[-3, 3]$ px) oraz modułów podwójnej uwagi kanałowo-przestrzennej (`DualAttentionBlock`).
3. **Kapsułki pierwotne (`PrimaryCaps` + `CapsuleDropout`):** Wzbogaca mapę cech o siatkę współrzędnych $(X, Y)$ (CoordConv), generując 1024 8-wymiarowe wektory kapsułek poddawane nieliniowości `squash`. `CapsuleDropout` zeruje całe wektory kapsułek, chroniąc ich kierunek.
4. **Grupowana transformacja i Routing (`AttentionRouting`):** 1024 kapsułki dzielone są na 16 grup po 64 kapsułki, rzutowane przez współdzieloną w grupie macierz `W` do przestrzeni 32-wymiarowej dla każdej z 94 klas. Iteracyjny mechanizm `AttentionRouting` (3 iteracje) uzgadnia głosy kapsułek podrzędnych przy użyciu projekcji $Q$ i $K$ z normalizacją warstwową.
5. **Stabilna agregacja i modulacja granicami:** Zamiast surowej sumy wektorów stosowana jest przeskalowana średnia grup (`mean * 4.0`) oraz stabilny squash $v_j = \frac{s_j}{1 + \|s_j\|}$, eliminujący nasycenie norm. Normy klasowe są następnie modulowane przez `boundary_encoder` na podstawie 7-elementowego wektora geometrii znaku.
6. **Głowice pomocnicze i dekoder:** Zwycięski (lub docelowy) wektor kapsułki trafia do:
   * `zone_head` — klasyfikacja strefy pisma (3 klasy),
   * `geom_head` — regresja parametrów geometrycznych (7 wartości),
   * `certainty_head` — ocena wiarygodności predykcji $[0, 1]$,
   * `decoder` — sieć transponowanych konwolucji rekonstruująca obraz $32 \times 32$ w celu regularyzacji morfologicznej oraz pomiaru błędu rekonstrukcji podczas inferencji.

---

## 4. Trzyetapowy proces uczenia (`run_phase` & `train_and_save`)

Trening realizowany jest w precyzji mieszanej (`bfloat16` / `float16`) z akumulacją gradientów (`ACCUMULATION_STEPS = 12`), optymalizatorem **AdamW** oraz harmonogramem `LinearLR` (rozgrzewka) + `CosineAnnealingLR`. Mechanizm *Dropout* jest początkowo zablokowany w fazie `MAIN` i odblokowuje się automatycznie po osiągnięciu progu stabilności (`eMNIST CER <= 18%`).

| Faza | Epoki / LR | Skład i ważenie danych | Funkcja straty i stan modelu | Cel fazy |
| :--- | :--- | :--- | :--- | :--- |
| **1. MAIN**<br>(`phase_id=1`) | `12` epok<br>`LR = max(5e-5, 3e-4)` | **eMNIST** (`50%`) + **PHSF** (`35%`) + **PURE** (`20%`)<br>(znormalizowane) | Pełny model odmrożony.<br>`UncertaintyAwareMarginLoss` + `0.1 * CrossEntropy(zone)` | Budowa szerokiej bazy cech wizualnych i wstępna adaptacja do polskiego alfabetu oraz wycinków CRNN. |
| **2. FINE_TUNE**<br>(`phase_id=2`) | `6` epok<br>`LR = 2.5e-5 -> 1e-6` | **PURE** (`40%`) + **PHSF** (`35%`) + **eMNIST** (`25%`) | Pełny model odmrożony.<br>Pełna `CapsNetLoss` (Margin + `0.25 * (0.7*BCE + 0.3*SSIM)` + `0.5 * CertaintyLoss` + `0.08 * ContrastiveCapsuleLoss`) | Wyostrzenie filtrów na domenie rzeczywistej, uruchomienie rekonstrukcji morfologicznej oraz separacja podobnych znaków (`l/I`, `0/O`, `5/S`). |
| **3. HARD_MINING**<br>(`phase_id=3`) | `8` epok<br>`LR = 2.5e-5 -> 1e-6` | **hard_case** (`25%`) + **tricky/squeezed** (`15%`) + **PURE** (`20%`) + **PHSF** (`20%`) + **eMNIST** (`20%`) | `freeze_backbone()` (zamrożone `backbone.0` i `backbone.1`).<br>Pełna `CapsNetLoss` z podbitą wagą dla polskich znaków diakrytycznych (`2.5x`). | Przełamanie minimów lokalnych dla krytycznych pomyłek CRNN poprzez rekalibrację warstw deformowalnych, uwagi i routingu kapsułek. |

---

## 5. Inferencja z estymacją niepewności, wyjaśnialność i eksport

Po zakończeniu faz uczenia skrypt ładuje najlepsze wagi (`CharLevelCapsNet.pth`) i wykonuje końcową ewaluację oraz eksport:

1. **Predykcja z TTA i MC Dropout (`predict_char`):**
   * Obraz wejściowy jest powielany w 4 wariantach **Test-Time Augmentation** (oryginał, przesunięcie o 3 px w prawo, przesunięcie o 3 px w lewo, ściśnięcie poziome do 90% szerokości).
   * Dla każdego wariantu wykonywane jest próbkowanie **Monte Carlo Dropout** (`force_dropout=True` na warstwach dropout oraz grupach kapsułek).
   * Metoda zwraca zwycięski znak, listę **Top-3 kandydatów**, margines między 1. a 2. normą, entropię, wariancję epistemiczną, średnią pewność z `certainty_head`, błąd rekonstrukcji MSE oraz 32-wymiarowy wektor zwycięskiej kapsułki (`capsule_embedding`).
2. **Wyjaśnialność interakcji (`generate_shapiq_explanation`):** Implementuje metodę **SHAP-IQ** (indeks `k-SII` na siatce $4 \times 8$), generując mapę ciepła oraz znormalizowaną maskę nakładki wizualizującą, które fragmenty znaku zdecydowały o klasyfikacji w interfejsie użytkownika.
3. **Raportowanie i eksport artefaktów:**
   * Oblicza końcowy CER oraz dokładność (ACC) osobno dla zbiorów `eMNIST`, `PURE` oraz `hard_case`, zapisując wyniki do `final_results_summary.txt`.
   * Generuje siatkę predykcji `visual_test_final.png` oraz macierze pomyłek dla TOP-20 najczęstszych błędów (`confusion_matrix_emnist.png` oraz `confusion_matrix_hard_cases.png`).
   * Kopiuje wytrenowane checkpointy, wizualizacje debugowania, macierze pomyłek i raport końcowy do katalogu eksportowego (`EXPORT_DIR`).

# Moduł 3: Korekta semantyczna i orkiestracja kaskady (`ByT5 LoRA` + `FinalInferenceEngine`)

Moduł łączy wynik CRNN z lokalną weryfikacją wizualną CapsNetu i kontekstową propozycją korekty ByT5. Bramka decyzyjna porównuje propozycję ByT5 z pewnością CapsNetu i liczbą niepewnych znaków, odrzucając poprawki wykraczające poza te ograniczenia lub sprzeczne z mocnym wynikiem wizualnym. Adaptery LoRA umożliwiają dostrajanie ByT5 do danych użytkownika, a `VisualExplainer` z Integrated Gradients tworzy mapy istotności pikseli, pomagające analizować decyzje CapsNetu.

## 1. Dlaczego `google/byt5-base` zamiast klasycznych modeli subwordowych?

Klasyczne tokenizatory podwyrazowe dzielą tekst na cząstki słowne, co utrudnia pracę na pojedynczych literówkach, błędach segmentacji lub polskich znakach diakrytycznych.

* **Operowanie bezpośrednio na bajtach UTF8:** `ByT5Tokenizer` przetwarza sekwencję bajtów znaków, dzięki czemu model widzi strukturę litery po literze i potrafi naprawiać lokalne zniekształcenia bez rozbijania na sztywne tokeny słownikowe.
* **Tokeny specjalne:** dodanie znaczników `<pl>`, `<en>`, `<unc>`, `</unc>` oraz `~` pozwala sterować językiem korekty i sygnalizować miejsca niepewne wizyjnie.
* **Bezpieczna precyzja numeryczna (`bfloat16` / `float32`):** w `ByT5` unikamy `float16` ze względu na ryzyko przepełnienia i wartości `NaN` podczas generacji; na obsługiwanych kartach GPU wybierany jest `bfloat16`, a w przeciwnym razie `float32`.

## 2. Architektura i dobór parametrów (`LoRA`, optymalizator, długości)

### 2.1. Adaptery niskiego rzędu LoRA (`peft`)

Zamiast trenować wszystkie wagi `byt5-base`, ponieważ wytrenowanie takiego modelu od zera wymaga ogromnego nakładu mocy obliczeniowej i danych, zamrażany jest model bazowy i trenowane są tylko niskorangowe adaptery:

| Parametr LoRA | Wartość w kodzie | Uzasadnienie techniczne | 
| ----- | ----- | ----- | 
| `r` / `lora_alpha` | `16` / `32` | Skala rangi i wzmocnienia (`alpha / r = 2.0`) pozwala uchwycić wzorce błędów HTR/HCR i konwencje PL/EN przy niskim koszcie pamięciowym. | 
| `target_modules` | `["q", "k", "v", "o", "wi_0", "wi_1", "wo"]` | Projekcje uwagi (`q, k, v, o`) kierują uwagę na zniekształcone fragmenty wejścia i kontekst; warstwy FFN (`wi_0, wi_1, wo`) wspierają dopasowanie słownictwa i reguł językowych. | 
| `modules_to_save` | `["shared", "lm_head"]` | Zachowuje możliwość aktualizacji embeddingów i głowy wyjściowej przy nowych/specyficznych tokenach oraz językach. | 
| `lora_dropout` | `0.1` | Regularyzacja zapobiegająca przeuczeniu adapterów na mniejszych zbiorach (np. w adaptacji użytkownika). | 

### 2.2. Parametry treningu i optymalizacji (`Seq2SeqTrainingArguments` + `Adafactor`)

* **Optymalizator `Adafactor`:** pozwala ograniczyć zużycie pamięci na stany optymalizatora (brak pełnych momentów jak w klasycznym Adamie w dużych modelach sekwencyjnych).
* **Mały batch fizyczny + akumulacja gradientów:**
  * W `run_full_training`: `per_device_train_batch_size=1`, `gradient_accumulation_steps=32` (efektywny batch = 32), `gradient_checkpointing=True` (`use_reentrant=False`).
  * W `run_transformer_adaptation`: `per_device_train_batch_size=4`, `gradient_accumulation_steps=8` (efektywny batch = 32), `num_train_epochs=6`, `learning_rate=3e-4`, `early_stopping_patience=3`.
* **Długości sekwencji w `prepare_byt5_dataset`:** `max_source_length=384`, `max_target_length=256` (wielokrotności 8) — kompromis między pomieszczeniem kontekstu i tekstu wejściowego w kodowaniu bajtowym a kosztem uwagi w VRAM.
* **Dekodowanie podczas inferencji:**
  * `TransformerRefiner.refine`: `max_new_tokens=256`, `num_beams=4`, `length_penalty=1.2`, `repetition_penalty=1.5`, `early_stopping=True`.
  * `refine_ocr_text`: `max_new_tokens=256`, `num_beams=2`, `length_penalty=1`, `repetition_penalty=1.2`, `early_stopping=True`.

### 2.3. MLflow i ładowanie metryki

Konfiguracja MLflow wykonywana jest dopiero przy uruchomieniu treningu lub adaptacji. Istniejące `MLFLOW_TRACKING_URI` jest respektowane; bez niego wybierany jest lokalny katalog `mlruns` odpowiedni dla środowiska Docker lub pracy na hoście. Import modułu nie usuwa katalogów eksperymentów. Metryka CER ładowana jest dopiero przy pierwszym wywołaniu `compute_metrics`.

## 3. Przygotowanie danych, `HybridVisualErrorGenerator` i `CurriculumCallback`

### 3.1. Źródła danych i ochrona walidacji

- **Dane rzeczywiste i syntetyczne:** zbiór treningowy łączy polskie oraz angielskie pary (pamięć podręczna z kontekstowymi parami lub generowanie z IAM), uzupełniane próbkami syntetycznymi (po maksymalnie `5000` losowanych przykładów na język, jeśli pliki są dostępne) oraz parami z Wikipedii PL/EN, w liczbie ograniczonej do maksymalnie `5000` par i co najmniej `1000` lub dwukrotności rzeczywistych par, z dodatkowym zaszumianiem w `ContextualCurriculumDataset` przez `HybridVisualErrorGenerator`. Nie ma tu jednej sztywnej proporcji danych rzeczywistych do syntetycznych — rzeczywisty udział zależy od liczby dostępnych przykładów z poszczególnych źródeł oraz mnożnika nadpróbkowania dla języka polskiego.
- **Podział przed oversamplingiem i syntetykami:** podział `95% / 5%` na rzeczywistych parach PL i EN wykonywany jest przed nadpróbkowaniem (`oversampling` polskich par, gdy ich liczba po podziale jest mniejsza niż liczba par angielskich lub mniejsza niż `250` przy braku danych EN) oraz przed dodaniem danych syntetycznych, aby zbiór walidacyjny opierał się na unikalnych przykładach rzeczywistych.
- **Kontekst poprzedniej linii:** w `predict_page_batched` oraz `ContextualCurriculumDataset` poprzednia linia (przycinana w datasetcie do ostatnich `150` znaków, z losowym pominięciem kontekstu w `20%` przypadków i ewentualnym lekkim zaszumieniem w `30%`) służy jako kontekst dla kolejnej linii z prefiksem `<pl>` lub `<en>`.

### 3.2. `HybridVisualErrorGenerator` i `CurriculumCallback`

* **`HybridVisualErrorGenerator`:** łączy błędy podstawień z macierzy pomyłek, statystyki złączeń/rozbić oraz reguły domyślne, np. `rn <-> m`, `vv <-> w`, `cl <-> d`, gubienie/wstawianie spacji (symulacja błędów segmentacji), dryf sąsiednich znaków oraz opcjonalne oznaczanie niepewnych fragmentów tagami `<unc>...</unc>`.
* **`CurriculumCallback`:** stopniowo zwiększa trudność w trakcie epok:
  * **Epoki 1–2 (`ep < 2`):** niski szum (`rate = 0.05`), bez markerów (`markers = False`) — nauka podstawowych literówek.
  * **Epoki 3–4 (`ep < 4`):** wyższy szum (`rate = 0.15`), włączone markery (`markers = True`).
  * **Kolejne epoki (`ep >= 4`):** najwyższy szum (`rate = 0.20`), włączone markery (`markers = True`).
- **`StochasticPruningCallback`:** callback wywoływany na końcu epoki, który pełni rolę stochastycznego mechanizmu kompresji inspirowanego Lottery Ticket Hypothesis. Najpierw sprawdzane są warunki bezpieczeństwa i gotowości modelu: przycinanie jest pomijane, gdy model jest opakowany w `PeftModel` (ponieważ jest już skompresowany), gdy trening jest jeszcze w początkowej fazie (epoka < 2), gdy jakość jest wciąż zbyt słaba lub na sam koniec treningu. Gdy warunki są spełnione, wywoływana jest funkcja `apply_stochastic_lth_step` w trybie `magnitude_jitter`: w warstwach `torch.nn.Linear` usuwane są ewentualne wcześniejsze maski pruningu, a następnie dla każdej warstwy losowany jest współczynnik odchylenia `jitter` z przedziału `0.8..1.2`, modyfikujący bazowy odsetek cięcia `base_amount` (domyślnie `0.1`, z ograniczeniem do maksymalnie `0.99`). Po wyznaczeniu najsłabszych wag według normy L1 natychmiast wywoływane jest `prune.remove`, co trwale zeruje wybrane wagi w tensorze `weight` i usuwa tymczasowe maski — dzięki temu uniknięto konfliktów kluczy w `state_dict` podczas ładowania najlepszego modelu oraz wnoszono kontrolowaną losowość do procesu uczenia.

## 4. Orkiestracja kaskady (`DubiousRegionSelector`, `CascadeRefinementNetwork`, `FinalInferenceEngine`)

1. **`DubiousRegionSelector`:** na podstawie rozkładu z kroków czasowych CTC wyznacza niepewne klatki (niskie `top1_p`, mały margines `top1 - top2 < 0.18`, znaki wysokiego ryzyka diakrytycznego lub z macierzy pomyłek — błędy FP/FN), pomija znaki puste oraz interpunkcję i scala bliskie kroki (`<= 3` kroki) w wycinki `[x1, x2]`, żeby przekazywać dla sieci kapsułkowej fragmenty, które docelowo mają przedstawiać 1 znak.
2. **`CascadeRefinementNetwork`:** wycina wybrane fragmenty, porządkuje i centruje glif, buduje 7-elementowy wektor geometrii oraz przekazuje dostępny wektor kontekstu CRNN. Wywołuje `CapsNet` i aktualizuje rozkład prawdopodobieństw w wybranym kroku czasowym tylko wtedy, gdy pewność kapsuły przekracza dynamiczny próg dla danego znaku (z macierzy pomyłek w czasie treningu) oraz `margin >= 0.15` (z wagą fuzji `alpha` w `[0.65, 0.88]`). W przeciwnym razie ustawia flagę niepewności. Uwaga: aktualny `CapsNet.forward` nie korzysta z przekazanego kontekstu ani rozkładu CRNN; zewnętrzna bramka nadal używa wyniku CapsNetu do decyzji.
3. **`FinalInferenceEngine.process_word`:**
   * Liczy pewność CRNN (`Power Mean` na niepustych klatkach) i progi adaptacyjne z uwzględnieniem gęstości atramentu.
   * W razie niskiej pewności uruchamia kolejno: `CLAHE` (lokalne wyrównanie kontrastu), morfologię zależną od gęstości atramentu (pomniejszenie przy nadmiarze atramentu lub pogrubienie przy brakach) oraz `TTA` (ocena przez CRNN kilkukrotnie na obrazie z drobnym, losowym przesunięciem jasności, uśrednia rozkłady prawdopodobieństw i wyznacza ostateczny tekst oraz pewność). Jeśli pewność spadnie poniżej progu wyznaczonego na danych treningowych, zwraca `[Nierozpoznano]`.
   * Dekoduje wynik po etapie kapsuł wraz z maską niepewności znaków, oznacza niepewne litery tagami `<unc>...</unc>` i przekazuje do weryfikacji przez model **Transformer**.
   * Łączy pewność wizyjną i semantyczną (wyznaczaną z ujemnej straty) dynamiczną wagą `alpha` (zależną m.in. od długości wyrazu i pewności modelu CapsNet).
4. **Mechanizm weta:** chroni przed halucynacjami i nadmiernymi zmianami `ByT5`. Odrzuca propozycję modelu językowego m.in. gdy:
   * Model **CapsNet** był bardzo pewny (>=0.95) i brak innych, niepewnych znaków,
   * Różnica długości przekracza `max(2, unc_count + 1)`, żeby walczyć z halucynacjami, Trasnformer opiera się tylko na kontekście słownym i pewnościach, więc trzeba ograniczyć je siłowo.
   * Odległość Levenshteina między tekstem wyczytanym przez modele wizyjne a propozycją Transformera przekracza dozwolony budżet zmian przy pewności modelu CapsNet powyżej **60%**,
   * Pewność propozycji językowej jest wyraźnie niższa od wizyjnej albo łączna pewność hybrydowa jest niska (< 0.35), a model wizyjny wypada co najmniej równie pewnie jak semantyczny.

# Dokumentacja Potoku Przetwarzania i Uczenia: `TransformerDictionaryRefinement.py`

Pełny potok w pliku `TransformerDictionaryRefinement.py` realizuje finalny etap kaskadowego systemu HTR, stanowiąc warstwę pośrednią oraz semantyczną łączącą modele wizyjne (`ResNetCRNN` i `CapsNet`) z bilingwalnym modelem językowym **ByT5** (od Google). Jego zadaniem jest wykrywanie niepewnych regionów predykcji, ich weryfikacja kapsułowa, oznaczanie problematycznych znaków tagami `<unc>` oraz kontekstowa rekonstrukcja tekstu z zabezpieczeniem przed halucynacjami.

## 1. Inicjalizacja środowiska, ścieżek i śledzenia eksperymentów

* **Konfiguracja środowiskowa i MLflow (`_resolve_host_path`, `_configure_mlflow`):** Skrypt automatycznie wykrywa środowisko uruchomieniowe (kontener Docker `/app` vs host Windows/Linux) i mapuje ścieżki danych, checkpointów oraz katalogu eksportowego (`EXPORT_DIR`). Logowanie metryk (w tym metryki `CER`) rejestrowane jest w eksperymencie **MLflow** (`Transformer_Semantic_Refiner`).
* **Determinizm i tokeny specjalne:** Ustawiane jest stałe ziarno losowości (`SEED = 42`). Tokenizator `ByT5Tokenizer` rozszerzany jest o zestaw znaczników sterujących:
  * `<pl>` oraz `<en>` — przełączniki języka pozwalające jednemu modelowi obsługiwać oba języki,
  * `<unc>` oraz `</unc>` — znaczniki otaczające znaki o niskiej pewności wizyjnej,
  * `~` (`LC_TOKEN`) — token pomocniczy zgodny ze słownikiem HTR.
* **Bezpieczeństwo numeryczne:** Ze względu na podatność architektury ByT5 na przepełnienia (`NaN`) w precyzji `float16`, potok wymusza `torch.bfloat16` (na obsługiwanych GPU) lub `torch.float32`.

## 2. Warstwa pośrednia: Selekcja niepewności i kaskada wizyjna

Pomostem między sekwencyjnym rozpoznawaniem słów (`CRNN`) a kontekstową korektą językową jest mechanizm „drugiego spojrzenia”:

1. **Selekcja regionów wątpliwych (`DubiousRegionSelector`):**
   * Analizuje rozkład prawdopodobieństw z kolejnych kroków czasowych CTC oraz ładuje macierz pomyłek (`smart_confusion_matrix.npy`), wyznaczając zbiory klas wysokiego ryzyka (błędy kolumnowe FP oraz wierszowe FN).
   * Pomija klatki `[blank]` oraz znaki interpunkcyjne (pozostawiając je bezpośrednio CRNN i Transformerowi).
   * Kwalifikuje klatki jako niepewne, gdy pewność Top-1 spada poniżej adaptacyjnego progu (podwyższanego do `0.85` dla polskich znaków diakrytycznych i klas ryzykownych) lub gdy margines między Top-1 a Top-2 jest mniejszy niż $0.18$. Sąsiednie niepewne kroki (odległe o $\le 3$ klatki) są scalane w spójne wycinki poziome $[x_1, x_2]$.

2. **Weryfikacja kapsułowa (`CascadeRefinementNetwork`):**
   * Wyizolowane wycinki obrazu są czyszczone i centrowane (`_clean_and_center_crop`), a następnie wyznaczany jest dla nich 7-elementowy wektor geometrii (`boundaries`: współrzędne atramentu, wysokość względna, środek ciężkości oraz proporcje aspektu).
   * Wywołanie przekazuje do `CapsNet` wycinek, wektor kontekstu CRNN (256 wartości w ścieżce eksportu), pewność, rozkład CRNN i 7-elementowe `boundaries`. W aktualnym `CapsNet.forward` z tych dodatkowych danych wykorzystywane są tylko `boundaries`; pozostałe argumenty nie wpływają na klasyfikację.
   * Jeśli pewność `CapsNet` przekracza dynamiczny próg wyznaczony z rozkładu błędów danego znaku (`_get_char_threshold`) oraz margines wynosi $\ge 0.15$, rozkład prawdopodobieństwa CRNN jest nadpisywany z wagą $\alpha \in [0.65, 0.88]$. W przeciwnym razie krok czasowy zostaje oznaczony w masce niepewności (`uncertainty_mask = 1`).

3. **Wyjaśnialność decyzji (`VisualExplainer`):**
   * Dla znaków niepewnych (`caps_conf < 0.7`) oraz polskich znaków diakrytycznych moduł wykorzystuje algorytm **Integrated Gradients** (biblioteka `Captum`, $24$ kroki całkowania) do generowania map ciepła istotności pikseli i zapisu diagnostycznego w `VISUAL_DEBUG_DIR`.

## 3. Korekta semantyczna i pełny silnik inferencyjny

1. **Model językowy i personalizacja (`TransformerRefiner`):**
   * Opakowuje bazowy `google/byt5-base` wraz z niskorangowymi adapterami **LoRA**.
   * Konstruuje prompty kontekstowe w formacie: `kontekst: <pl> {poprzednia_linia} popraw ocr: {tekst_z_tagami_unc}`.
   * Utrzymuje pamięć podręczną (`_correction_cache` na 512 wpisów) i obsługuje przełączanie adapterów LoRA per użytkownik. `SpellChecker` i `PersistentAuthorMemory` są inicjalizowane, ale nie są wywoływane w `TransformerRefiner.refine`, to pole do rozwoju, umożliwiające pełną personalizacje systemu i kwantyzacje, dla szybszej inferencji.

2. **Orkiestracja inferencji i bramki bezpieczeństwa (`FinalInferenceEngine`):**
   * **Mechanizmy ratunkowe:** Gdy pewność CRNN spada poniżej dynamicznego progu paniki (zależnego od długości wyrazu oraz gęstości atramentu `ink_ratio`), potok uruchamia kolejno: adaptacyjne wyrównywanie histogramu (**CLAHE**), morfologię zależną od ilości atramentu (ścieńczenie przy rozlanym tuszu `ink_ratio > 0.34` lub pogrubienie przy wyblakłym `ink_ratio < 0.10`) oraz **TTA** z uśrednianiem 3 zaburzonych przebiegów.
   * **Early Drop:** Wyrazy o ekstremalnie niskiej pewności (`crnn_conf < 0.15`) są natychmiast odrzucane jako `[Nierozpoznano]`, co zapobiega generowaniu bezsensownych halucynacji.
   * **Semantic Veto:** Rozstrzyga konflikty między wizją a językiem. Odrzuca propozycję Transformera, jeśli:
     * wizja jest bardzo pewna (`caps_conf > 0.95`) i nie zgłosiła żadnych znaków `<unc>`,
     * zmiana długości wyrazu przekracza budżet niepewnych znaków ($\text{unc\_count} + 1$),
     * odległość edycyjna Levenshteina przekracza liczbę znaków oznaczonych jako niepewne,
     * pewność semantyczna jest wyraźnie niższa niż pewność wizyjna.

## 4. Generowanie szumu i proces uczenia

* **Symulacja błędów HTR (`HybridVisualErrorGenerator`):** Łączy statystyczne podmiany znaków (losowane z macierzy pomyłek) z fizycznymi błędami segmentacji: złączeniami znaków (np. `rn` $\rightarrow$ `m`, `cl` $\rightarrow$ `d`), rozbiciami (`m` $\rightarrow$ `rn`, `w` $\rightarrow$ `vv`), dryfem sąsiednich liter, sklejaniem słów oraz nadsegmentacją (wstawianiem fałszywych spacji), z możliwością wzbogacenia o empiryczne statystyki z pliku `split_risk_stats.json`.
* **Przesuwne okno kontekstowe (`ContextualCurriculumDataset`):** Buduje próbki uczące łączące rzeczywiste pary z kaskady wizyjnej (zbiory **IAM**, **CVL** oraz strony polskie), próbki syntetyczne oraz strumieniowane artykuły z **Wikipedii** (PL i EN dzielone na sąsiednie fragmenty linii).
* **Architektura treningu LoRA:** Zamraża główne wagi `ByT5` i trenuje wyłącznie adaptery niskiego rzędu ($r = 16$, $\alpha = 32$) w projekcjach atencji (`q, k, v, o`) oraz warstwach Feed-Forward (`wi_0, wi_1, wo`), z odblokowaniem warstw osadzeń (`shared`, `lm_head`) dla nowych tokenów specjalnych.

| Tryb treningu | Źródła danych | Optymalizacja i regularyzacja | Zastosowanie |
| :--- | :--- | :--- | :--- |
| **Trening główny** (`run_full_training`) | Rzeczywiste pary PL + EN (IAM/CVL), próbki syntetyczne, strumień Wikipedii PL/EN (oversampling PL dla balansu) | `Seq2SeqTrainer`, `Adafactor` ($LR = 3\cdot 10^{-4}$), `bfloat16`, *gradient checkpointing*, akumulacja gradientów ($32$), opcjonalny pruning LTH (`StochasticPruningCallback`), *Early Stopping* (patience $2$) | Bilingwalny model bazowy zapisywany w `byt5_htr_refiner_final` + eksport artefaktów do `EXPORT_DIR` |
| **Adaptacja użytkownika** (`run_transformer_adaptation`) | Zbiór błędów konkretnego użytkownika (`user_transformer_hard_cases.json`), podział 90/10 | `Seq2SeqTrainer`, `Adafactor` ($LR = 3\cdot 10^{-4}$), `bfloat16`, *gradient checkpointing*, 6 epok, *Early Stopping* (patience $3$) | Tworzenie spersonalizowanego adaptera LoRA per użytkownik |

## 5. Personalizacja i wyjaśnialność

- **Personalizacja:** pozwala przełączać adaptery LoRA oraz pamięć słownikową autora dla konkretnego użytkownika, a także dotrenować adapter na zebranych błędach użytkownika bez nadpisywania głównego modelu bazowego.
- **Ciągłe uczenie w pętli zwrotnej (`HybridBayesianActiveLearning.py`):**
  - **Selekcja trudnych przypadków (`ActiveLearningManager` + MC Dropout):** przechowuje poprawki użytkownika w bazie MongoDB (kolekcja `user_corrections`, flaga `used_for_training`) i po zebraniu odpowiedniej puli (`min_samples=50`) wykorzystuje próbkowanie *Monte Carlo Dropout* (`num_passes=10`) do oceny wariancji rozkładu predykcji, wybierając do treningu wyłącznie próbki o najwyższej niepewności epistemicznej (`top_k=50`, powyżej progu `0.01`), co chroni przed katastroficznym zapominaniem.
- **Wspólne dostrajanie całej kaskady (`JointFeedbackFineTuner`):** umożliwia jednoczesną aktualizację wag wszystkich trzech modułów na podstawie pojedynczej korekty użytkownika, wykorzystując akumulację gradientów (`accumulation_steps=16`, przycinanie normy gradientu `clip_grad_norm_=5.0` dla CRNN) pod karty o małym VRAM oraz generowanie zniekształconych wariacji pisma (`FeedbackAugmentor` z `ElasticTransform`, losowym obrotem $\pm 3^\circ$, rozmyciem Gaussa i szumem), co zapobiega przeuczeniu do pojedynczego wycinka. Dobór funkcji straty i współczynników uczenia jest dopasowany do natury matematycznej każdego etapu:
  - **`CRNN` przez `CTCLoss` ($lr = 10^{-5}$):** na etapie pętli zwrotnej system dysponuje całym obrazem wyrazu oraz jego poprawną transkrypcją tekstową od użytkownika, ale nie posiada dokładnych współrzędnych poziomego początku i końca każdej litery. Funkcja `CTCLoss` (z tokenem `blank=0` i `zero_infinity=True`) pozwala optymalizować sieć bezsegmentacyjnie — sumuje prawdopodobieństwa wszystkich możliwych ścieżek wyrównania czasowego prowadzących do docelowego ciągu znaków. Niski krok uczenia ($10^{-5}$) koryguje rozpoznawanie charakteru pisma autora bez rozchwiania wyuczonych filtrów splotowych i bramek `BiLSTM`.
  - **`CapsNet` przez `MarginLoss` ($lr = 5 \cdot 10^{-7}$):** gdy segmentator (`extract_atomic_crops`) wyizoluje liczbę wycinków zgodną z długością poprawionego słowa, każdy znak oceniany jest osobno. Wywołanie może przekazać wektor kontekstu z `BiLSTM`, ale obecna metoda `CapsNet.forward` go ignoruje. Zamiast klasycznej entropii krzyżowej stosowana jest kapsułowa strata marginesowa $\mathcal{L}_{\text{margin}} = T_k \max(0, 0.9 - \|\mathbf{v}_k\|)^2 + 0.5(1 - T_k)\max(0, \|\mathbf{v}_k\| - 0.1)^2$, w której długość wektora kapsuły $\|\mathbf{v}_k\|$ wyraża prawdopodobieństwo istnienia danego glifu. Wymusza ona silną aktywację właściwej klasy ($> 0.9$) oraz tłumienie klas konkurencyjnych ($< 0.1$) bez wymuszania sumowania się wszystkich klas do jedności (co dopuszcza współwystępowanie cech przy sklejonych literach). Mały krok uczenia ($5 \cdot 10^{-7}$) chroni mechanizm routingu kapsuł przed katastroficznym zapominaniem na pojedynczych wycinkach.
  - **`ByT5-LoRA` przez `Seq2SeqLoss` / entropię krzyżową ($lr = 10^{-4}$):** gdy poprawka użytkownika różni się od predykcji wizyjnej, model językowy uczy się mapowania sekwencji wejściowej (`kontekst: <pl>/<en> {poprzednia_linia} popraw ocr: {błędny_odczyt}`) na docelowy ciąg bajtów UTF8. Warunkowa entropia krzyżowa liczona token po tokenie na wyjściu dekodera bezpośrednio maksymalizuje prawdopodobieństwo wygenerowania poprawnej formy fleksyjnej lub nazwy własnej w danym kontekście, a aktualizacja obejmuje wyłącznie niskorangowe adaptery LoRA (`requires_grad=True`), co pozwala na wyższy współczynnik uczenia ($10^{-4}$) bez naruszania wiedzy ogólnej zamrożonego modelu bazowego.
  - **Wersjonowanie i kwantyzacja ONNX INT8:** archiwizuje spersonalizowane wagi całej kaskady w wersjonowanych katalogach użytkownika (`v_YYYYMMDD_HHMM` oraz `latest`) bez nadpisywania modeli bazowych, a następnie eksportuje i dynamicznie kwantyzuje (`QUInt8`) modele `CRNN` oraz `CapsNet` do formatu `ONNX INT8` w celu przyspieszenia inferencji na CPU.
- **Wyjaśnialność:** wykorzystuje `IntegratedGradients` dla obrazu wejściowego i wskazanej klasy docelowej, zapisując porównanie obrazu z mapą istotności, gdy pewność kapsuł jest niska (`< 0.7`) lub pojawiają się polskie znaki diakrytyczne. Argument kontekstu przekazywany do wrappera Captum jest obecnie ignorowany przez `CapsNet.forward`, więc mapa nie wyjaśnia wpływu kontekstu.

# 6. Podsumowanie całego potoku kaskadowego

Zaproponowany system łączy trzy uzupełniające się podejścia do rozpoznawania pisma odręcznego, przy zachowaniu ograniczeń sprzętowych wynikających z pracy na laptopie personalnym:

* **Komplementarność modułów:** `ResNetCRNN` zapewnia globalne wyrównanie sekwencyjne CTC z zachowaniem gęstej osi poziomej; `DeepCapsNet` weryfikuje lokalną geometrię niepewnych znaków i może wykorzystać jawne `boundaries`; `ByT5LoRA` domyka analizę na poziomie bajtowym i kontekstowym, korzystając z jawnych znaczników niepewności `<unc>...</unc>`.

* **Wielofazowość i separacja celów:** Rozbicie treningu na etapy w każdym module pozwala oddzielić naukę ogólnej odporności (na deformacje, szum i błędne cięcia) od precyzyjnego dostrajania detali, porządkowania przestrzeni cech oraz adaptacji pod konkretnego użytkownika.

* **Bezpieczeństwo decyzyjne i weryfikowalność:** Kaskada opiera się na bramkowaniu pewności, adaptacyjnych progach z macierzy pomyłek, mechanizmie weta ograniczającym nadmierne nadpisywanie przez model językowy oraz mapach atrybucji `Integrated Gradients` wspierających diagnostykę błędów w celu przyspieszenia inferencji.

**Środowisko wdrożeniowe:** lokalne REST API (port `8000`) przyjmuje żądania, a worker Celery odbiera zadania z kolejki Redis i wykonuje kaskadową inferencję na GPU NVIDIA. MongoDB przechowuje metadane, MinIO pliki, a MLflow śledzi eksperymenty (`127.0.0.1:5001` na hoście, `htr_mlflow:5000` w sieci kontenerów). Usługi współdzielą katalog projektu: dane są w `data/`, wyniki w `output_data/`, a checkpointy w `output_data/checkpoints/`. Docker Compose uruchamia aplikację i usługi wspierające; `run_pipeline.sh` prowadzi trening w kolejności: kontenerowy etap `pre-gen`, generowanie danych Transformer na hoście i kontenerowy etap `post-gen`.

# 7. Wyniki ewaluacji empirycznej i analiza błędów

Poniższe zestawienie prezentuje wyniki ilościowe oraz jakościowe uzyskane dla modułów wizyjnych kaskady (`ResNetCRNN` oraz `DeepCapsNet`) na zbiorze ewaluacyjnym.

## 7.1. Ewaluacja modułu `ResNetCRNN`

Test przeprowadzono na próbie **5 104 wyrazów** z podziałem na trzy kategorie długości (`SHORT`, `MEDIUM`, `LONG`). Model osiągnął średni błąd na poziomie znaków **CER = 9,99%** oraz średni błąd na poziomie całych wyrazów **WER = 36,91%**.

| Kategoria długości wyrazu | Liczba próbek | CER [%] | WER [%] | Charakterystyka błędów |
| :--- | :---: | :---: | :---: | :--- |
| **`SHORT`** (krótkie) | 2 349 | 14,95 | 29,76 | Najniższy WER (ponad 70% słów bezbłędnych), lecz wyższy CER — pojedyncza literówka w 2–3-znakowym wyrazie generuje 33–50% błędu znakowego. |
| **`MEDIUM`** (średnie) | 1 637 | 12,33 | 48,32 | Dominują pomyłki na łącznikach kursywy oraz zlewanie sąsiednich znaków o zbliżonej wysokości. |
| **`LONG`** (długie) | 1 118 | 7,38 | 48,48 | Najniższy CER (ponad 92,6% poprawnych znaków dzięki kontekstowi `BiLSTM`), przy czym nawet 1–2 zniekształcone litery w długim wyrazie podnoszą binarny wskaźnik WER. |
| **Łącznie / Średnia** | **5 104** | **9,99** | **36,91** | Stabilna ekstrakcja szkieletu wyrazu stanowiąca bazę dla weryfikacji kapsułowej i korekty bajtowej `ByT5`. |

### Skuteczność mechanizmu wykrywania niepewności

Kluczowym zadaniem `ResNetCRNN` w architekturze kaskadowej jest nie tylko sama transkrypcja, lecz także trafne sygnalizowanie miejsc wątpliwych dla kolejnych etapów (`DeepCapsNet` oraz tagów `<unc>` w `ByT5-LoRA`):

- **Skuteczność flagowania: `73,25%`** (`1 380` trafnie oznaczonych błędów, tylko `504` przeoczone), co oznacza że blisko trzy czwarte wszystkich pomyłek wizyjnych zostaje automatycznie wychwycone i przekazane do dalszej weryfikacji.
- **Precyzja flagowania: `60,21%`** — kompromis wyznaczony przez `optimize_uncertainty_thresholds`, pozwalający wyłapać większość błędów przy zachowaniu rozsądnej liczby wywołań modułu kapsułowego i ograniczeniu ryzyka nadmiernej ingerencji korektora językowego.

### Analiza najczęstszych pomyłek wizualnych

Przegląd najcięższych rozbieżności (dystans edycyjny $5\text{–}8$) potwierdza główne ograniczenia bezsegmentacyjnego rozpoznawania kursywy opisane w założeniach projektu:

1. **Niejednoznaczność powtarzających się lasek:** w przykładach `constituencies` $\rightarrow$ `cowitulnalll` (dystans 8), `fundamentally` $\rightarrow$ `findemmtbly` (dystans 6) oraz `accomplished` $\rightarrow$ `anomplinluel` (dystans 6) ciągi liter `m, n, u, i, l, e` w szybkiej kursywie zlewają się w jednorodną falę, co prowadzi do błędnego zliczenia kroków CTC.
2. **Kompresja samogłosek w środku wyrazu:** w parach `Government` $\rightarrow$ `bomnnt` (dystans 6), `Confirmation` $\rightarrow$ `Cnfnaion` (dystans 5) oraz `Electricity` $\rightarrow$ `Cectintg` (dystans 6) niestarannie zapisane samogłoski między spółgłoskami ulegają redukcji do pojedynczego łącznika.
3. **Artefakty granic segmentacji i przeniesień:** przypadek `charac-` $\rightarrow$ `centralchara` (dystans 8) ilustruje sytuację, w której błędny podział wiersza lub sąsiedztwo innego wycinka wprowadza do klatki nadmiarowy prefiks, niemożliwy do skorygowania bez kontekstu językowego.

---

## 7.2. Ewaluacja modułu `DeepCapsNet`

Moduł sieci kapsułowej poddano ewaluacji na trzech podzbiorach wycinków znaków (`64 × 64 px`) w pełnej przestrzeni ~94 klas (obejmującej rozróżnienie wielkości liter oraz polskie znaki diakrytyczne):

| Zbiór ewaluacyjny | CER [%] | Dokładność ACC [%] | Interpretacja techniczna |
| :--- | :---: | :---: | :--- |
| **`eMNIST`** | 25,04 | 74,96 | Bazowa skuteczność klasyfikacji izolowanych znaków alfanumerycznych po standaryzacji strefowej i uwzględnieniu podobieństwa par wielkich i małych liter. |
| **`PURE`** | 26,40 | 73,60 | Wynik zbliżony do `eMNIST` potwierdza poprawną adaptację domenową do czystych wycinków wyciętych bezpośrednio z potoku `ResNetCRNN`. |
| **`Problematyczne`** | 48,97 | 51,03 | Ponad połowa najtrudniejszych przypadków, w których `CRNN` popełnił błąd (ligatury, ucięte krawędzie, sąsiedni atrament), zostaje poprawnie rozstrzygnięta wyłącznie na podstawie lokalnej geometrii 2D. |

### Wnioski z ewaluacji kaskady

Zestawienie wyników obu modułów wizyjnych wprost uzasadnia przyjętą **tezę o specjalizacji i podziale ról**:

- **Uzupełnianie się perspektywy globalnej i lokalnej:** `ResNetCRNN` osiąga niski błąd znakowy na pełnych wyrazach (`9,99%` CER), natomiast `DeepCapsNet` na wyizolowanych wycinkach trudnych (`hard_case`, gdzie CRNN miał `0%` trafności) odzyskuje **51,03%** poprawnych znaków bez dostępu do kontekstu wyrazowego. Mimo wszystko należy pamiętać, że nie wszystkie z trudnych wycinków zostaną poprawnie zgłoszone jako niepewne.
- **Konieczność domknięcia kaskady przez model Transformer:** blisko połowa wycinków z kategorii `Problematyczne` pozostaje niejednoznaczna nawet przy lokalnej analizie kapsułowej (m.in. z powodu braku fuzji `word_context` w bieżącym `CapsNet.forward` oraz nieuniknionego zachodzenia liter w kursywie). W tych przypadkach brakujące ~27% nieoflagowanych błędów CRNN oraz pozostałe niepewności z etapu kapsuł wymagają kontekstowej rekonstrukcji bajtowej w `ByT5-LoRA` nadzorowanej bramką weta.


# Przegląd metod, algorytmów i mechanizmów zastosowanych w systemie

## 1. Przetwarzanie wstępne i segmentacja obrazu strony

* **Analiza głównych składowych PCA:** wyznacza główną oś rozkładu pikseli atramentu na skanie, pozwalając obliczyć kąt przekrzywienia strony i obrócić dokument do poziomu.
* **Usuwanie cieni i linii kratki:** lokalizuje tło oraz regularne linie zeszytu (na podstawie klasteryzacji KMeans i morfologii), a następnie rekonstruuje puste tło w miejscach linii bez przerywania przecinającego je atramentu.
* **Klasteryzacja KMeans:** dzieli piksele obrazu według jasności na K skupień (np. atrament, kratka/cień, czysty papier), tworząc globalną maskę odporną na grubość liter.
* **Binaryzacja metodą Sauvoli:** oblicza indywidualny próg odcięcia dla każdego piksela na podstawie lokalnej średniej $m(x,y)$ i odchylenia standardowego $s(x,y)$ w oknie sąsiedztwa, skutecznie eliminując nierównomierne oświetlenie i przebijanie druku z drugiej strony.
* **Binaryzacja metodą Wolfa–Joliona:** rozwinięcie metody Sauvoli normalizujące próg względem najciemniejszego piksela w całym dokumencie; zachowuje słabo odciśnięty atrament lub ołówek na skanach o niskim kontraście.
* **Binaryzacja metodą Phansalkara:** modyfikacja wzoru Sauvoli z członem wykładniczym dla obszarów o bardzo niskiej jasności, zapobiegająca zamienianiu głęboko zacienionych narożników kartki w jednolite czarne plamy.
* **Analiza spójnych komponentów:** grupuje stykające się piksele maski binarnej w osobne obiekty, umożliwiając odfiltrowanie drobnego szumu skanera, wyznaczenie ramek liter oraz obliczanie przerw między wyrazami.
* **Segmentacja wierszy metodą *Seam Carving*:** wykorzystuje rzut poziomy pikseli do znalezienia przerw między linijkami i wyznacza metodą programowania dynamicznego krzywą ścieżkę cięcia przechodzącą przez obszary o najmniejszej gęstości atramentu.
* **Korekcja pochylenia:** prostuje pochyloną kursywę w wyciętym wierszu poprzez ścinanie poziome, zmniejszając zachodzenie na siebie sąsiednich liter w rzucie pionowym.
* **Standaryzacja grubości kreski oraz morfologia adaptacyjna:** sprowadza pociągnięcia pióra o różnej grubości do ujednoliconego zakresu poprzez operacje erozji i dylatacji.
* **CLAHE:** lokalne wyrównywanie histogramu z ograniczeniem wzmacniania szumu, stosowane jako mechanizm ratunkowy przy niskim kontraście wycinka wyrazu.

---

## 2. Architektura modułu sekwencyjnego (`ResNetCRNN`)

* **`ScRN_STN` (*Spatial Transformer Network* z transformacją TPS):** sieć lokalizująca przewiduje przesunięcia 20 symetrycznych punktów kontrolnych (10 na górze i 10 na dole słowa), na podstawie których wyliczana jest nieliniowa transformacja **TPS** prostująca falującą linię pisma.
* **`ResNet-18`:** głęboka sieć rezydualna z niesymetrycznym krokiem próbkowania (`stride=(2, 1)`), która redukuje wysokość obrazu $16\times$ ($64 \to 4\text{ px}$), zachowując jednak gęstą oś poziomą ($T \approx W/2$), aby nie zlewać wąskich znaków (`l, i`).
* **`DeformConv2d`:** uczy się dodatkowych wektorów przesunięć $(\Delta x, \Delta y)$ dla każdego punktu filtra $3 \times 3$, dzięki czemu pole recepcyjne dopasowuje się do kąta pochylenia i krzywizny kursywy.
* **`CRAM`:** dwuetapowy moduł uwagi kanałowej (wybór istotnych filtrów) i przestrzennej (maska istotności $3 \times 3$), który wygasza szum tła przy zachowaniu drobnych kropek i ogonków znaków diakrytycznych.
* **`VisualAttention`:** zastępuje zwykłe uśrednianie mapy cech wzdłuż wysokości uczonymi wagami `softmax`, pozwalając sieci w każdym kroku czasowym skupić się na strefie korpusu lub strefie diakrytyków.
* **`SpatialDropout1D`:** podczas treningu wyłącza całe kanały cech wzdłuż osi czasu, wymuszając na sieci odporność na indywidualny styl pisma autora.
* **`EnhancedBiLSTM`:** dwuwarstwowa, dwukierunkowa sieć pamięci długotrwałej analizująca ciąg cech od lewej do prawej i od prawej do lewej, co pozwala rozróżniać znaki na podstawie kontekstu całego wyrazu.
* **`CTCLoss`:** funkcja straty umożliwiająca trening na parach *(obraz wyrazu, transkrypcja tekstowa)* bez adnotacji granic poszczególnych liter, poprzez sumowanie prawdopodobieństw wszystkich ścieżek wyrównania z tokenem `[blank]`.
* **`Focal CTC`:** modyfikacja straty CTC skalująca błąd pojedynczego wyrazu czynnikiem $(1 - p)^\gamma$, co obniża wpływ łatwych próbek i koncentruje uczenie na trudnych wyrazach.
* **`CenterLoss` i `SeparationLoss`:** para funkcji porządkujących przestrzeń ukrytą — `CenterLoss` skupia reprezentacje tej samej litery wokół wspólnego centroidu, a `SeparationLoss` wymusza minimalny odstęp między centroidami wizualnie podobnych klas.
* **`decode_beam_search`:** dekoder wiązkowy przeszukujący najbardziej prawdopodobne ścieżki z macierzy CTC z opcjonalnym wsparciem leksykonu unigramów SJP + IAM.
* **Kalibracja temperatury:** dzieli surowe logity przez parametr T przed funkcją `softmax`, korygując nadmierną pewność sieci i wyznaczając optymalne progi pewności oraz marginesu top-2 do flagowania niepewnych znaków.
* **`CognitiveSegmentationAgent`:** analizuje profil rzutowania pionowego atramentu w pobliżu kroków CTC, aby ciąć wycinki dla `CapsNet` w najcieńszych miejscach łączników między literami.

---

## 3. Architektura sieci kapsułowej (`DeepCapsNet`)

* **`FastMorphologyFilter` i `AffineSTN`:** wstępny filtr morfologiczny domykający przerwane pociągnięcia pióra oraz lekka transformacja afiniczna centrująca pojedynczy wycinek znaku (`64 × 64 px`). Służy do ułatwiania pracy CapsNet przez przesunięcie, obrót, skalowanie oraz ścinanie, żeby wyprostować znak dla CapsNet.
* **CoordConv i `PrimaryCaps`:** wzbogaca mapę cech o jawne kanały współrzędnych $(X, Y)$ i grupuje aktywacje w 8-wymiarowe wektory kapsuł pierwotnych.
* **Funkcja aktywacji `squash`:** nieliniowość wektorowa normalizująca długość kapsuły do przedziału $[0, 1)$ (prawdopodobieństwo obecności klasy) przy zachowaniu jej kierunku (parametry geometryczne znaku: pochylenie, skala, położenie kropki lub ogonka).
* **`AttentionRouting` (Routing by Agreement):** iteracyjny algorytm uzgadniania głosów między kapsułami niższego i wyższego poziomu (3 iteracje) z projekcjami $Q$ i $K$, zastępujący tracącą relacje przestrzenne operację `MaxPool2d`.
* **`boundary_encoder`:** koduje 7-elementowy wektor znormalizowanych granic i proporcji znaku (`boundaries`) i moduluje nim normy wyjściowe kapsuł, wspierając rozróżnianie wielkich i małych liter o identycznym kształcie (`c/C`, `o/O`, `s/S`).
* **Głowice pomocnicze (`zone_head`, `geom_head`, `certainty_head`) oraz `decoder`:** wielozadaniowe wyjścia wymuszające rozpoznanie strefy pisma (górnej, środkowej, dolnej), regresję geometrii, ocenę wiarygodności oraz rekonstrukcję kształtu znaku ($32 \times 32\text{ px}$).
* **`MarginLoss` (strata marginesowa):** funkcja celu sieci kapsułowej wymuszająca długość wektora klasy poprawnej powyżej $m^+ = 0.9$ i tłumiąca klasy błędne poniżej $m^- = 0.1$, dopuszczając współwystępowanie wielu hipotez przy sklejonych literach.
* **TTA (*Test-Time Augmentation*) + MC Dropout (*Monte Carlo Dropout*):** podczas inferencji wykonuje wielokrotne przejścia przez sieć na lekko przesuniętych/ściśniętych wariantach wycinka z aktywnym dropoutem, mierząc niepewność epistemiczną modelu.

---

## 4. Korekta semantyczna, orkiestracja i wyjaśnialność (`ByT5-LoRA` + `FinalInferenceEngine`)

* **`ByT5` (*Byte-level T5*):** model sekwencyjny operujący bezpośrednio na surowych bajtach UTF-8 zamiast na podwyrazach (*subwords*), dzięki czemu radzi sobie z pojedynczymi literówkami, polską fleksją oraz błędami podziału wyrazów.
* **`LoRA` (*Low-Rank Adaptation*):** metoda efektywnego dostrajania polegająca na zamrożeniu wag bazowego modelu `ByT5` i trenowaniu wyłącznie niskorangowych macierzy adapterów ($r = 16$, $\alpha = 32$), umożliwiająca personalizację pod konkretnego użytkownika bez nadpisywania wiedzy ogólnej.
* **Optymalizator `Adafactor` i *Gradient Checkpointing*:** techniki redukujące zużycie pamięci VRAM podczas treningu dużego modelu językowego poprzez przybliżanie momentów optymalizatora oraz przeliczanie części aktywacji w locie.
* **`HybridVisualErrorGenerator`:** generator syntetycznych błędów HTR uczący korektor językowy typowych pomyłek wizyjnych (podmian z macierzy pomyłek, zlepień `rn ↔ m`, `cl ↔ d` oraz błędów spacji) wraz ze znacznikami niepewności `<unc>...</unc>`.
* **`StochasticPruningCallback` (Lottery Ticket Hypothesis z *magnitude jitter*):** podczas treningu losowo zaburza próg przycinania najsłabszych wag według normy L1, zapobiegając przeuczeniu i zwiększając odporność sieci na szum.
* **Mechanizm `Semantic Veto` i `Early Drop`:** zestaw reguł bezpieczeństwa nadzorujących model językowy — `Early Drop` odrzuca ekstremalnie nieczytelne wyrazy jako `[Nierozpoznano]`, natomiast `Semantic Veto` blokuje propozycje `ByT5`, gdy przekraczają budżet zmian wyznaczony przez tagi `<unc>` lub stoją w sprzeczności z bardzo pewnym wynikiem wizyjnym.
* **Uczenie aktywne (*Hybrid Bayesian Active Learning*) i `JointFeedbackFineTuner`:** przechowuje poprawki użytkownika w bazie MongoDB, wybiera najbardziej niepewne próbki za pomocą MC Dropout i wspólnie dostraja wszystkie trzy moduły kaskady (`CRNN`, `CapsNet`, `ByT5-LoRA`).
* **Kwantyzacja dynamiczna `ONNX INT8` (`QUInt8`):** konwertuje wytrenowane modele wizyjne do formatu ONNX z 8-bitowymi wagami całkowitoliczbowymi, przyspieszając inferencję na procesorze (CPU).
* **Wyjaśnialność (`Integrated Gradients` oraz `SHAP-IQ`):** metody atrybucji wyznaczające wpływ poszczególnych pikseli (`Captum`) oraz koalicji obszarów na siatce (`SHAP-IQ k-SII`) na decyzję sieci kapsułowej, prezentowane w interfejsie użytkownika jako mapy ciepła.