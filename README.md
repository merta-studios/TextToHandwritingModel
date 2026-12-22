# TextToHandwritingModel

## Ergebnis

Hier ist ein **in diesem Workspace trainiertes und qualitätsverbessertes System** für Online-Handschrift. Es lernt Bewegungsfolgen eines digitalen Stifts aus echten menschlichen Strokes und gibt geordnete Stroke-Daten sowie PNG/SVG-Prüfbilder aus.

Trainiert wurde ein stilkonditioniertes LSTM mit Mixture-Density-Ausgabe auf **9.360 isolierten Buchstaben-/Ziffern-/Zeichenbeispielen von 60 Schreibenden** aus **UJI Pen Characters v2**. Die Autorenaufteilung ist schreibenden-disjunkt: 5.304 Trainingsglyphen / 34 Schreibende, 936 Validierungsglyphen / 6 Schreibende und 3.120 Testglyphen / 20 Schreibende. Der ursprüngliche Lauf dauerte 34 Epochen mit Early Stopping (bestes Ergebnis bei Epoche 22; Validierungs-/Test-NLL −2,090/−2,233). Anschließend wurden sechs Fine-Tuning-Runden mit reduzierten Lernraten trainiert. Der vorherige exportierte LSTM-Checkpoint war der fünfte Fine-Tuning-Lauf (`ft5`, Epoche 11 von 31; Validierungs-NLL **−2,7123**, Test-NLL **−2,8658**).

Die sechste Runde (`ft6`, 24 Epochen, bestes Ergebnis Epoche 4) erreichte Validierungs-NLL **−2,7226**, aber Test-NLL **−2,8759** und keine durchgehend bessere visuelle Ausgabe. Sie wurde daher **nicht exportiert** und ersetzte damals den Serving-Checkpoint nicht. Reproduzierbare Details und die verworfenen Experimente stehen in [`training_report.json`](training_report.json).

Ein späterer Lauf mit Pendigits-Zusatz (`arena_pd_ft2`) erreichte auf den ursprünglichen UJI-Validierungsdaten NLL **−2,7146** (Serving: −2,7123) und auf den Testdaten **−2,8739** (Serving: −2,8658). Die kleine Validierungsverbesserung und die visuelle Stichprobe rechtfertigten keinen Export; die Pen-NLL auf Validierung verschlechterte sich zudem leicht. **Der damalige Serving-LSTM blieb unverändert ft5.**

Der aktuelle Serving-LSTM wurde durch **40 weitere Fine-Tuning-Epochen** (16 + 24) mit source-balancierten UJI-/Pendigits-Trainingsdaten und während des Trainings deaktiviertem Dropout erzeugt. Er kombiniert den Decoder aus `arena_balanced_nodrop_cont` mit dem unveränderten ft5-Style-Encoder. Das ergibt Validierungs-NLL **−3,2776** und Test-NLL **−3,5212**. Glyphenpool und Reranker bleiben unverändert; der Hybridpfad behält seine validierten Werte. Details und die verworfenen langen Läufe stehen in [`training_report.json`](training_report.json).

### Temporärer Stil-Test (nicht exportiert)

Drei synthetische digitale Referenzbilder mit unterschiedlichen Handschriften wurden mit dem vorhandenen Bild-Vektorizer und der API `/v1/style/image` getestet. Der abschlossene 48-Epochen-Lauf auf echten Daten verbesserte die UJI-NLL, und die Mischung aus neuem Decoder und unverändertem Style-Encoder behielt den Hybrid-Top-1 von **87,18 %**. Anschließend wurden temporäre Few-Shot- und direkte-Geometrie-Experimente sowie ein Encoder-only-Lauf mit eingefrorenem Decoder ausgeführt. Sie verbesserten teilweise NLL-Werte, erzielten aber keine konsistente Wiederholung der drei Referenz-Schriften und verursachten Hybrid- beziehungsweise Modell-Regressionen. Die ersten vektorisierten Few-Shot-Diagnosen waren zudem nicht dropout-kontrolliert und sind nicht mit den späteren kontrollierten Läufen vergleichbar. Daher bleibt das **Serving unverändert**. Referenzen, Vergleichsbilder, Split-Audits und sämtliche Metriken liegen nur in ignorierten `runs/`-Verzeichnissen und sind in [`training_report.json`](training_report.json) dokumentiert.

### Synthetische KI-Beispiele (Pipeline-Diagnostik)

Der aktuelle Pass enthält genau **drei synthetische, KI-generierte Referenzbeispiele** unter [`examples/synthetic/`](examples/synthetic/). Sie zeigen den Ablauf Bild-Upload, Stilprofil und Generierung für `flowing_slant`, `wide_angular` und `bold_calligraphic`; [`comparison.png`](examples/synthetic/comparison.png) und [`manifest.json`](examples/synthetic/manifest.json) enthalten die sichtbare Übersicht, Parameter und Hashes. Es wurden **keine Handschrift-Bilder des Nutzers** verwendet. Die Wide- und Bold-Referenzen benötigen wegen verbundener KI-Schrift manuell geprüfte Crops; ihre Profile sind experimentell und keine allgemeine Segmentierungslösung.

Die Ausgaben verwenden Text `Hallo Welt!`, Seed 42 und den Standard-Hybridpfad. Die visuelle Prüfung zeigt weiterhin nur begrenzte beziehungsweise unsichere Stilunterschiede. Daher sind dies **Pipeline- und Qualitätsdiagnostikbeispiele, kein Nachweis perfekter Stilübertragung**. Es wurde kein Serving-Checkpoint, Glyphenpool oder bestehender examples/-Eintrag ersetzt. Eigene Handschrift-Uploads und deren Held-out-Validierung bleiben ein späterer Schritt. Details stehen in [`examples/synthetic/README.md`](examples/synthetic/README.md).

Der PNG-Fallback in `handwriting.py` berücksichtigt jetzt auch die SVG-`stroke-width` und fängt das Fehlen der optionalen Systembibliothek `libcairo` (`OSError`) ab; dadurch bleiben die neuen Beispiel-PNGs auch ohne CairoSVG-Systembibliothek lesbar.

### Aktueller writer-disjunkter Trainingsstand

Der exportierte `wewrite`-Stand wurde nur als Ausgangscheckpunkt rekonstruiert und reproduziert die Baseline Validierungs-NLL **−3,277624** exakt. Ein writer-disjunkter UJI-/Pendigits-Probe-Lauf mit `lr=1e-8` erreichte nach Early Stopping in Epoche 3 Validierungs-NLL **−3,2789595** (Test nur zur Reportierung: −3,5193518). Die Fortsetzung mit `lr=5e-9` lief acht Epochen und erreichte `best_epoch=0`, also keine weitere Verbesserung. Ein zusätzlicher Seed-505-Lauf mit `lr=1e-8` endete ebenfalls nach acht Epochen mit `best_epoch=0`. Zwei zunächst gestoppte Läufe mit deutlich höheren Lernraten regressierten die Validierung und sind nicht als Exportkandidaten ausgewählt.

Die Hybridprüfung auf den sechs Validierungsschreibenden zeigte keinen dominanten Gewinn:

| Methode | Baseline Top-1 / Chamfer | Probe Top-1 / Chamfer |
|---|---:|---:|
| LSTM Best-of-8 | 78,53 % / 0,832 mm | 76,28 % / **0,797 mm** |
| Hybrid Best-of-4 | **87,18 %** / 0,842 mm | **87,18 %** / 0,844 mm |

Trotz der kleinen NLL-Verbesserung und des besseren LSTM-Chamfer-Werts bleibt der Hybrid-Chamfer minimal schlechter und der LSTM-Top-1 deutlich schlechter. **Es wurde daher kein neuer Serving-Checkpoint exportiert; Serving und Train-only-Glyphenbibliothek bleiben unverändert.** Alle Laufhistorie, Split-Audits, Metriken und die Entscheidung stehen in [`training_report.json`](training_report.json) unter `current_pass`.

### Deutlich lesbarere Hybrid-Inferenz

Die visuelle Verbesserung kommt aus einem zusätzlichen, qualitätsfokussierten Inferenzpfad: `fontgen/model/glyph_library.npz` und `.json` enthalten **5.304 echte Glyphen ausschließlich aus den 34 Train-Schreibern**. Der Export speichert außerdem Train-Style-Vektoren und vorab berechnete MLP-Qualitätsscores. Validierungs- und Testglyphen sowie Nutzerdaten werden nie in diesen Pool kopiert. Die Laufzeit benötigt kein PyTorch und keine Rohdaten; die bisherigen NumPy-/Pillow-Abhängigkeiten bleiben bestehen. Das LSTM bleibt für Style-Konditionierung und als Fallback für nicht abgedeckte Zeichen zuständig.

Auf den sechs Validierungs-Schreibenden wurden Session-1-Glyphen als Stil-/Kalibrierungsreferenzen und Session-2-Glyphen erst nach der Generation zur Shape-Bewertung verwendet:

| Methode | Reranker-Top-1 | Chamfer (mm, kleiner besser) |
|---|---:|---:|
| LSTM Best-of-8 (aktueller Mixed-Stand) | 78,53 % | 0,832 |
| Hybrid Best-of-4 (unverändert) | **87,18 %** | 0,842 |

Der unabhängige Zeichen-CNN wurde ausschließlich auf Train-Schreibern trainiert (früherer ft5-Vergleich: Validierungs-Top-1 76,75 %, Top-5 97,18 %); für den Mixed-Stand wurde kein neuer CNN-Judge trainiert. Die Auswahl erfolgte anhand der Metriken der Validierungs-Schreibenden und visueller Prüfung, nicht anhand der Test-Schreiber. Die finale Übersicht mit sechs weiteren Beispielen liegt unter [`examples/quality_contact.png`](examples/quality_contact.png).

Die UJI-Daten sind reale Tablet-Stifttrajektorien unter **CC BY 4.0**. Die ursprüngliche Datei liegt lokal unter `data/ujipenchars2.txt` (nicht in Git); Quellenangabe: Prat et al., UJI Pen Characters v2, UCI DOI [10.24432/C5FG8S](https://doi.org/10.24432/C5FG8S). Derselbe Quellenvermerk gilt für den exportierten Glyphenpool. Modell und Bericht liegen in `fontgen/model/` und `training_report.json`.

Für optionales zusätzliches Training steht Pendigits (Alpaydin und Alimoglu, 1998; [UCI Datensatz](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits), **CC BY 4.0**) zur Verfügung. Die verarbeiteten NPZ-Dateien liegen lokal unter `data/penstroke/` und sind nicht in Git. Sie stammen aus dem dritten Processing-Archiv [`forbesjon2/penStroke`](https://github.com/forbesjon2/penStroke), Revision `0cb0e8ec10b21617e694ca61f3c53500b8f23d93`; das Archiv ist nicht als offizieller UCI-Mirror ausgewiesen. Die Originaldatensatz-Lizenz und die Archiv-Metadaten nennen CC BY 4.0. Der Loader übernimmt nur die Pendigits-Quelle, nicht die anders gesplittete UJI-Kopie im Penstroke-Archiv. Von 10.992 Archivzeilen werden nach 21 dokumentierten Ausschlüssen 10.971 Samples geladen. Writer dürfen weder innerhalb Pendigits noch zwischen Pendigits und UJI in unterschiedlichen Splits auftreten; der Audit fand keine Split-Konflikte.

## Ausführen

```bash
python -m pip install -r requirements.txt
python neural_handwriting.py "Hallo Welt! Guten Morgen." \
  --strokes output/strokes.json --image output/handwriting.png --seed 42
```

Die Ausgabe enthält absolute, zeitlich geordnete Koordinaten, Stift-an/ab, geschätzten Druck sowie PNG und SVG. Mit `--style-json` kann ein JSON mit einem 64-dimensionalen Writer-Style-Vektor angegeben werden; ohne diese Option wird der mit dem exportierten Encoder aus den zehn Referenzglyphen `a`–`j` von `UJI_W12` berechnete Default-Style benutzt. `--candidates` wählt im Hybridpfad bis zu vier gute reale Varianten; mit `--no-hybrid` bleibt der reine LSTM-Best-of-N-Pfad für Vergleiche verfügbar. Umlaute werden in `ae/oe/ue/ss` umgeschrieben; unterstützt werden ASCII-Zeichen aus dem Trainingsalphabet.

Die Hauptbeispieldateien unter `examples/uji_handwriting.png`, `examples/uji_strokes.json` und `examples/uji_handwriting.svg` wurden nach dem aktuellen Export mit genau diesem hybridisierten Pfad, Seed 42 und acht Kandidaten neu erzeugt. `examples/quality_contact.png` enthält sechs weitere, ebenfalls neu erzeugte Hybrid-Beispiele (Seeds 0–5, vier Kandidaten).

## Eigene Handschrift / iOS

Das System kann die Handschrift eines Nutzers **zur Laufzeit** anpassen: aus gelabelten Strokes wird ein 64-dimensionaler Stilprofil berechnet; Referenzglyphen bleiben optional im Profil, damit Maßstab, Schräglage und Platzierung zusätzlich kalibriert werden können. Auch Referenzzeichen, die nicht im Ausgabetext vorkommen, werden für diese Kalibrierung mitgeneriert. Für die Hybrid-Auswahl werden keine Nutzerstrokes in den Glyphenpool geschrieben; Rohdaten bleiben request-lokal. Dafür ist kein erneutes globales Modelltraining pro Nutzer nötig. Alternativ nimmt `/v1/style/image` eine Zeilenaufnahme plus exakt passenden Transkripttext, vektorisiert die Buchstaben und erzeugt daraus dasselbe Profil. Für mehrere Zeilen gibt es `/v1/style/merge`.

API installieren und starten:

```bash
python -m pip install -r requirements-api.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

OpenAPI/Swagger ist unter `/docs` verfügbar. `ios/HandwritingClient.swift` enthält einen Swift-`URLSession`-Client für Profil aus Strichdaten, Profil aus Foto, Profil-Merge und Textgenerierung. Das iOS-Beispiel und die Koordinatenkonvention stehen in [`ios/README.md`](ios/README.md). Die Swift-App rendert das zurückgegebene SVG selbst oder zeichnet die gelieferten Pen-Punkte mit `Canvas`/CoreGraphics. **Aktuell läuft die Modell- und Hybridinferenz im Python-Service; der Swift-Code ist noch kein Offline-Core-ML-Modell.** Bei einem öffentlich erreichbaren Deployment `HANDWRITING_API_KEY` setzen und HTTPS/Auth verwenden. Rohdaten der Nutzer werden serverseitig nur während des Requests verarbeitet und nicht gespeichert.

Für Fotos muss der Nutzer den Text der jeweiligen Zeile angeben; unbekannte Seiten werden nicht automatisch per OCR transkribiert. Mehrere Zeilen aus einer Seite können einzeln verarbeitet und dann zu einem Stilprofil zusammengeführt werden. Die Bild-Vektorisierung ist eine Skeleton-Schätzung, daher liefern direkte Apple Pencil-Strokes die bessere Personalisierung.

## Was die Daten können – und was nicht

UJI enthält **isolierte Zeichen**, keine abgeschriebenen natürlichen Textzeilen. Der Hybridpfad verwendet echte, variierende Trainingsglyphen und setzt sie zu Wörtern/Zeilen zusammen; das LSTM kann fehlende Zeichen generieren. Es lernt dabei keine natürlich verbundenen kursiven Ligaturen und die Wortkomposition ist noch nicht so flüssig wie eine Hand, die einen ganzen Satz am Stück schreibt. Das ist eine klare Datensatzgrenze, keine bloße Font-Variation. Für echtes zusammenhängendes Schreiben wäre ein Online-Satzdatensatz wie IAM-OnDB nötig; dessen Rohdaten sind hier nicht enthalten.

## Selbst neu trainieren und exportieren

Die Rohdaten liegen lokal unter `data/ujipenchars2.txt` und `data/uji2.names` und sind aus Git ausgeschlossen. Auf einer frischen Kopie lassen sie sich reproduzierbar vom gepinnten öffentlichen GitHub-Mirror laden:

```bash
python fetch_uji_data.py
python -m pip install -r requirements-training.txt
PYTHONPATH=. python -c 'from training.data import load; print(len(load(rebuild=True)))'
PYTHONPATH=. python training/train.py --tag my_run --max-epochs 60 --patience 12 --device cpu --threads 3
PYTHONPATH=. python training/train_reranker.py
PYTHONPATH=. python training/export.py --tag my_run --name wewrite --ckpt best.pt
PYTHONPATH=. python training/export_hybrid.py --model wewrite
PYTHONPATH=. python training/evaluate_hybrid.py
```

Ein vorhandener PyTorch-Checkpoint kann mit `--resume` weiter trainiert werden. Dabei werden nur die Gewichte übernommen und der Optimierer mit der angegebenen Lernrate neu gestartet. Die Validierung des Ausgangscheckpoints bleibt als Referenz für Early Stopping bestehen:

```bash
PYTHONPATH=. python training/train.py --tag my_finetune --resume runs/my_run/best.pt \
  --lr 0.0002 --max-epochs 120 --patience 20 --device cpu --threads 3
```

Mit `--additional-data` werden die writer-disjunkten Pendigits-Strokes zusätzlich geladen. `--eval-uji-only` wählt Checkpoints weiterhin ausschließlich auf den ursprünglichen UJI-Validierungs-/Test-Schreibenden aus, statt die hinzugefügte Quelle zur Modellauswahl zu verwenden:

```bash
PYTHONPATH=. python training/train.py --tag my_pd_run --additional-data --eval-uji-only \
  --resume runs/my_run/best.pt --lr 0.00001 --max-epochs 6 --device cpu --threads 2
```

`training/export_hybrid.py` filtert vor dem Schreiben ausdrücklich auf `split == "train"`. `training/evaluate_hybrid.py` verwendet nur die sechs Validierungs-Schreibenden und dokumentiert, dass keine Test-Schreiber für Auswahl oder Evaluation verwendet werden. Optional kann ein unabhängiger, nur auf Train-Schreibern trainierter CNN als `--char-cnn` für die Evaluierung übergeben werden; er wird nicht zur Laufzeit benötigt. Mit `--checkpoint runs/<lauf>/best.pt` wird ein Kandidat direkt in NumPy-Inferenz bewertet, ohne ihn in das Serving zu exportieren.

Die aligned Original-/Modellvergleiche unter [`examples/aligned/`](examples/aligned/) werden mit `training/aligned_comparisons.py` erzeugt. Das Skript verwendet ausschließlich UJI-Validierungsschreiber, Session 1 für den Stil und Session 2 als Referenz; es verweigert das Überschreiben vorhandener Beispielverzeichnisse. Settings, Sample-IDs und Bild-Hashes stehen in [`examples/aligned/baseline/manifest.json`](examples/aligned/baseline/manifest.json).

Die Referenz-Trainingsschleife und Modellimplementierung sind aus dem MIT-lizenzierten WeWrite-Projekt angepasst; Lizenzkopie: [`THIRD_PARTY_LICENSES/WeWrite-MIT.txt`](THIRD_PARTY_LICENSES/WeWrite-MIT.txt). Die Trainingsdaten und der daraus exportierte Glyphenpool bleiben separat unter ihrer CC-BY-Lizenz.

Die ältere, prozedurale Vergleichsvariante ist weiter als `python handwriting.py ...` verfügbar.
