# TextToHandwritingModel

## Ergebnis

Hier ist jetzt ein **in diesem Workspace trainiertes neuronales Modell** für Online-Handschrift. Es lernt Bewegungsfolgen eines digitalen Stifts aus echten menschlichen Strokes und gibt geordnete Stroke-Daten sowie ein PNG-Prüfbild aus.

Trainiert wurde ein stilkonditioniertes LSTM mit Mixture-Density-Ausgabe auf **9.360 isolierten Buchstaben-/Ziffern-/Zeichenbeispielen von 60 Schreibenden** aus **UJI Pen Characters v2**. Die Autorenaufteilung ist schreibenden-disjunkt: 5.304 Trainingsglyphen / 34 Schreibende, 936 Validierungsglyphen / 6 Schreibende und 3.120 Testglyphen / 20 Schreibende. Der ursprüngliche Lauf dauerte 34 Epochen mit Early Stopping (bestes Ergebnis bei Epoche 22; Validierungs-/Test-NLL −2,090/−2,233). Anschließend habe ich **209 weitere Fine-Tuning-Epochen in fünf Runden** mit kleineren Lernraten trainiert; die letzten vier Runden verwendeten keine affine Augmentation. Der aktuell exportierte Checkpoint stammt aus der fünften Runde (Epoche 11 von 31) und erreicht Validierungs-NLL **−2,712** und Test-NLL **−2,866**. Auf denselben sechs Validierungs-Schreibenden erreicht die Reranker-Top-1-Genauigkeit bei Best-of-8 **87,8 %** (v1: 82,1 %, vorheriger exportierter Stand: 87,5 %). Der separat trainierte Zeichen-Reranker erreicht weiterhin **56,5 %** Validierungsgenauigkeit auf ungekannten Schreibenden. Reproduzierbare Details und die früher verworfenen Experimente: [`training_report.json`](training_report.json). Das bloße verlängern des ursprünglichen Laufs überfitte schnell; die späteren Fine-Tuning-Runden mit reduzierter Lernrate und ohne affine Augmentation waren dagegen insgesamt nachweislich besser.

Die UJI-Daten sind reale Tablet-Stifttrajektorien unter **CC BY 4.0**. Die ursprüngliche Datei liegt lokal unter `data/ujipenchars2.txt` (nicht in Git); Quellenangabe: Prat et al., UJI Pen Characters v2, UCI DOI [10.24432/C5FG8S](https://doi.org/10.24432/C5FG8S). Das Modell und der Bericht liegen in `fontgen/model/` und `training_report.json`.

## Ausführen

```bash
python -m pip install -r requirements.txt
python neural_handwriting.py "Hallo Welt! Guten Morgen." \
  --strokes output/strokes.json --image output/handwriting.png --seed 42
```

Die Ausgabe enthält absolute, zeitlich geordnete Koordinaten, Stift-an/ab, geschätzten Druck sowie PNG und SVG. Mit `--style-json` kann ein JSON mit einem 64-dimensionalen Writer-Style-Vektor angegeben werden; ohne diese Option wird der mit dem exportierten Encoder aus den zehn Referenzglyphen `a`–`j` von `UJI_W12` berechnete Default-Style benutzt. `--candidates 8` erhöht die Auswahl plausibler Glyphen auf Kosten zusätzlicher Laufzeit. Umlaute werden in `ae/oe/ue/ss` umgeschrieben; unterstützt werden ASCII-Zeichen aus dem Trainingsalphabet.

Das Beispiel unter `examples/uji_handwriting.png` wurde mit genau diesem trainierten Modell erzeugt.

## Eigene Handschrift / iOS

Das Modell kann die Handschrift eines Nutzers **zur Laufzeit** anpassen: aus gelabelten Strokes wird ein 64-dimensionales Stilprofil berechnet; Referenzglyphen bleiben optional im Profil, damit Maßstab, Schräglage und Platzierung zusätzlich kalibriert werden können. Dafür ist kein erneutes globales Modelltraining pro Nutzer nötig. Alternativ nimmt `/v1/style/image` eine Zeilenaufnahme plus exakt passenden Transkripttext, vektorisiert die Buchstaben und erzeugt daraus dasselbe Profil. Für mehrere Zeilen gibt es `/v1/style/merge`.

API installieren und starten:

```bash
python -m pip install -r requirements-api.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

OpenAPI/Swagger ist unter `/docs` verfügbar. `ios/HandwritingClient.swift` enthält einen Swift-`URLSession`-Client für Profil aus Strichdaten, Profil aus Foto, Profil-Merge und Textgenerierung. Das iOS-Beispiel und die Koordinatenkonvention stehen in [`ios/README.md`](ios/README.md). Die Swift-App rendert das zurückgegebene SVG selbst oder zeichnet die gelieferten Pen-Punkte mit `Canvas`/CoreGraphics. **Aktuell läuft die Modellinferenz im Python-Service; der Swift-Code ist noch kein Offline-Core-ML-Modell.** Bei einem öffentlich erreichbaren Deployment `HANDWRITING_API_KEY` setzen und HTTPS/Auth verwenden. Rohdaten der Nutzer werden serverseitig nur während des Requests verarbeitet und nicht gespeichert.

Für Fotos muss der Nutzer den Text der jeweiligen Zeile angeben; unbekannte Seiten werden nicht automatisch per OCR transkribiert. Mehrere Zeilen aus einer Seite können einzeln verarbeitet und dann zu einem Stilprofil zusammengeführt werden. Die Bild-Vektorisierung ist eine Skeleton-Schätzung, daher liefern direkte Apple Pencil-Strokes die bessere Personalisierung.

## Was die Daten können – und was nicht

UJI enthält **isolierte Zeichen**, keine abgeschriebenen natürlichen Textzeilen. Deshalb generiert das Modell echte, variierende menschliche Zeichen-Strokes und setzt sie zu Wörtern/Zeilen zusammen. Es lernt dabei keine natürlich verbundenen kursive Ligaturen und die Wortkomposition ist noch nicht so flüssig wie eine Hand, die einen ganzen Satz am Stück schreibt. Das ist eine klare Datensatzgrenze, keine bloße Font-Variation. Für echtes zusammenhängendes Schreiben wäre ein Online-Satzdatensatz wie IAM-OnDB nötig; dessen Rohdaten sind hier nicht enthalten. Die jetzige Lösung trainiert tatsächlich auf vorhandenen, offenen Handschrift-Strokes statt auf den früheren handgezeichneten Pseudo-Glyphen.

## Selbst neu trainieren

Die Rohdaten liegen lokal unter `data/ujipenchars2.txt` und `data/uji2.names` und sind aus Git ausgeschlossen. Auf einer frischen Kopie lassen sie sich reproduzierbar vom gepinnten öffentlichen GitHub-Mirror laden:

```bash
python fetch_uji_data.py
python -m pip install -r requirements-training.txt
PYTHONPATH=. python -c 'from training.data import load; print(len(load(rebuild=True)))'
PYTHONPATH=. python training/train.py --tag my_run --max-epochs 60 --patience 12 --device cpu --threads 3
PYTHONPATH=. python training/train_reranker.py
PYTHONPATH=. python training/export.py --tag my_run --name wewrite --ckpt best.pt
```

Ein vorhandener PyTorch-Checkpoint kann mit `--resume` weiter trainiert werden. Dabei werden nur die Gewichte übernommen und der Optimierer mit der angegebenen Lernrate neu gestartet. Die Validierung des Ausgangscheckpoints bleibt als Referenz für Early Stopping bestehen:

```bash
PYTHONPATH=. python training/train.py --tag my_finetune --resume runs/my_run/best.pt \
  --lr 0.0002 --max-epochs 120 --patience 20 --device cpu --threads 3
```

Die Referenz-Trainingsschleife und Modellimplementierung sind aus dem MIT-lizenzierten WeWrite-Projekt angepasst; Lizenzkopie: [`THIRD_PARTY_LICENSES/WeWrite-MIT.txt`](THIRD_PARTY_LICENSES/WeWrite-MIT.txt). Die Trainingsdaten bleiben separat unter ihrer CC-BY-Lizenz.

Die ältere, prozedurale Vergleichsvariante ist weiter als `python handwriting.py ...` verfügbar.
