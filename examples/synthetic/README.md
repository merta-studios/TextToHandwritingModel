# Synthetische API-Beispiele (KI-generiert)

Diese drei Beispiele zeigen den kompletten experimentellen Ablauf **Bild-Upload → Stilprofil → Textgenerierung**. Es wurden **keine Bilder der Handschrift des Nutzers** und keine persönlichen Daten verwendet. Die Referenzbilder sind synthetisch mit einem KI-Bildgenerator erstellt; die generierten Handschriften stammen aus dem bereits exportierten `wewrite`-Modell.

| Beispiel | Referenztext | Referenzauswertung | Ausgabe |
|---|---|---|---|
| [`flowing_slant`](flowing_slant/handwriting.png) | `Kreative Handschrift` | Vollbild-Upload über `/v1/style/image`, 19 Samples | [`PNG`](flowing_slant/handwriting.png) · [`SVG`](flowing_slant/handwriting.svg) · [`Strokes`](flowing_slant/strokes.json) · [`Profil`](flowing_slant/profile.json) |
| [`wide_angular`](wide_angular/handwriting.png) | `Digitale Traumwelten` | Vollbild-Vektorisierung nicht möglich (11 Components für 19 Labels); experimentelles Profil nur aus manuell geprüften, bereinigten `D`/`t`-Crops, 2 Samples | [`PNG`](wide_angular/handwriting.png) · [`SVG`](wide_angular/handwriting.svg) · [`Strokes`](wide_angular/strokes.json) · [`Profil`](wide_angular/profile.json) |
| [`bold_calligraphic`](bold_calligraphic/handwriting.png) | `Magie der Schrift` | Vollbild-Vektorisierung nicht möglich (12 Components für 15 Labels); 15 manuell geprüfte Bild-Crops einzeln hochgeladen | [`PNG`](bold_calligraphic/handwriting.png) · [`SVG`](bold_calligraphic/handwriting.svg) · [`Strokes`](bold_calligraphic/strokes.json) · [`Profil`](bold_calligraphic/profile.json) |

Die Originalreferenzen liegen unter [`references/`](references/). [`comparison.png`](comparison.png) zeigt die drei Referenzen und ihre Ausgaben nebeneinander. [`manifest.json`](manifest.json) enthält SHA-256-Hashes, Parameter und die jeweiligen Einschränkungen.

## Aufruf

API starten:

```bash
python -m pip install -r requirements-api.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

Das vollbild-taugliche Flowing-Beispiel kann direkt erneut hochgeladen werden:

```bash
curl -X POST http://localhost:8000/v1/style/image \
  -F 'image=@examples/synthetic/references/flowing_slant.png' \
  -F 'transcript=Kreative Handschrift' \
  > /tmp/flowing_profile.json
```

Das Profil kann anschließend an `/v1/generate` übergeben werden. Alle drei gespeicherten Ausgaben verwenden exakt:

```json
{
  "text": "Hallo Welt!",
  "seed": 42,
  "temperature": 0.15,
  "candidates": 8,
  "line_width_mm": 185,
  "preview_width": 1200
}
```

`style_profile` ist die jeweilige `profile.json` im Beispielverzeichnis. Die Wide- und Bold-Profile sind absichtlich experimentell: Für sie wurden die manuell geprüften Crops verwendet, weil der automatische Connected-Component-Segmentierer die verbundenen KI-Schriften nicht zuverlässig in alle Transkriptzeichen zerlegen kann. Diese Crops sind keine allgemeine Segmentierungslösung und werden nicht als neuer Trainingsdatensatz exportiert.

## Grenzen und Serving-Status

- Die Bildvektorisierung schätzt Skeleton-Pfade; sie rekonstruiert keine echte Stiftzeit oder Stroke-Reihenfolge.
- Die Standard-Hybridgenerierung wählt überwiegend reale Trainingglyphes. Die drei Ausgaben sind daher **Pipeline- und Sichtdiagnostik**, kein Nachweis einer zuverlässigen Stylesübertragung.
- Ein LSTM-only- und ein reiner Embedding-Vergleich wurden nur in ignorierten `runs/` geprüft; sie wurden nicht als zusätzliche Repository-Beispiele übernommen.
- **Kein Serving-Checkpoint, Glyphenpool oder bestehender examples/-Eintrag wurde ersetzt.** Für eigene Handschrift sind separate Nutzer-Uploads und eine Held-out-Validierung erforderlich.
