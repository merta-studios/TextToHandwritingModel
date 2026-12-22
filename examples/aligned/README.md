# Aligned UJI reference/model comparisons

Diese neuen Beispiele zeigen **Original-Referenz und Modellversuch nebeneinander für denselben Text, dieselben Zeichen und denselben Schreiberstil**. Sie ersetzen keine der bestehenden `examples/`-Dateien. Es wurden keine Bilder oder Strokes der Handschrift des Nutzers verwendet.

## Übersicht

- [`contact_sheet.png`](baseline/contact_sheet.png): alle sechs UJI-Validierungsschreiber.
- [`baseline/manifest.json`](baseline/manifest.json): Schreibende, Sample-IDs, Style-Referenzen, Settings, Modell-Hashes und SHA-256 der Bilder.
- Einzelbilder: `baseline/<SCHREIBER>_Hallo_Welt.png`.

Jedes Bild enthält links die echte UJI-Referenz aus **Sitzung 2** und rechts den **LSTM-only-Best-of-8-Versuch**. Der Stil wird ausschließlich aus **Sitzung 1 desselben Schreibers** mit den zehn Zeichen `bcdfghijkm` berechnet. Diese Style-Zeichen sind disjunkt zum Zieltext `Hallo Welt!`; die Zielglyphen aus Sitzung 2 werden nicht als Style-Input verwendet. Die sechs Schreiber sind die held-out UJI-Validierungsschreiber `UJI_W05`, `UJI_W10`, `UPV_W23`, `UPV_W34`, `UPV_W47` und `UPV_W56`. Test-Schreiber wurden nicht verwendet.

## Reproduzierbare Settings

```text
text                 Hallo Welt!
seed                 42
temperature          0.15
candidates           8 (LSTM-only, Reranker; kein Glyphenpool)
line_width_mm        185
preview_width        1200 px pro Panel
stroke_width_mm      0.44
style references     UJI session 1: b c d f g h i j k m
reference glyphs     same writer, UJI session 2
layout               gemeinsame Referenzbreiten und identischer Random-Stream
```

Für beide Panels werden dieselben advances, Umbrüche und Jitter-Werte verwendet; die Session-2-Referenzbreiten bestimmen das gemeinsame Layout. Nur die tatsächlichen Strokes unterscheiden sich. Dadurch bleibt die Glyphenzuordnung vergleichbar, auch wenn das Modell eine andere Glyphenbreite erzeugt. Pro eindeutigem Zeichen wird ein Referenz- und ein Modellglyph verwendet und bei Wiederholungen wiederverwendet; daraus entsteht keine natürlich variable Schreibbewegung.

Das Manifest enthält außerdem den symmetrischen Chamfer-Abstand der gleichen Zielglyphen in den ursprünglichen UJI-mm-Koordinaten, ohne Kalibrierung. Die Session-2-Referenz wird erst nach der Generierung bewertet. Diese Metrik und die Bilder sind Diagnosen, keine Behauptung fehlerfreier Ausgabe.

Die committed Baseline verwendet `fontgen/model/wewrite.npz` und `wewrite.json`; deren Hashes stehen im Manifest. Die Bilder sind Geometrievisualisierungen, keine Rekonstruktion der ursprünglichen Stiftzeit. UJI liefert isolierte Glyphen und keine natürlichen verbundenen Textzeilen oder Original-Timingdaten.

## Neu erzeugen

Das Skript verweigert bewusst das Überschreiben eines vorhandenen Ausgabeverzeichnisses. Für eine Reproduktion in einem neuen ignorierten Verzeichnis:

```bash
PYTHONPATH=. .venv/bin/python training/aligned_comparisons.py \
  --output runs/aligned_reproduction
```

Optional kann ein Trainingscheckpoint ohne Export in das Serving verwendet werden:

```bash
PYTHONPATH=. .venv/bin/python training/aligned_comparisons.py \
  --checkpoint runs/<lauf>/best.pt --output runs/aligned_candidate
```

## Grenzen und Serving-Status

- Die sichtbaren Abweichungen sind reale Modell-/Schreibstilunterschiede, keine Behauptung von Nullfehlern oder Perfektion.
- Isolierte UJI-Glyphen können keine natürlich verbundenen kursiven Ligaturen oder echte Satzkomposition belegen.
- Bildvektorisierung und synthetische Referenzprofile können Segmentierung und Stroke-Reihenfolge verändern; sie rekonstruieren keine echte Stiftzeit.
- Diese Bilder sind Held-out-Diagnostik. Ein Serving-Export erfolgt nur, wenn Validierungsmetriken und visuelle Prüfung einen Kandidaten unterstützen. Die Baseline-Bilder haben **keinen Serving-Export** ausgelöst.
- Eigene Handschrift-Beispiele benötigen separate Nutzer-Uploads und eine eigene Held-out-Validierung.
