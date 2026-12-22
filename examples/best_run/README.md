# Beispiele – Handwriting-Ausgabe

**Stand:** Die Trainingsdateien des besten Laufs (`arena_major_upgrade`) sind durch einen
Workspace-Reset verloren gegangen. Die hier liegenden Bilder wurden mit dem aktuell
im Repo gepackten Modell (`fontgen/model/wewrite.npz`, SHA-256 `94ed1f5f…`) erzeugt —
das ist das Basismodell, nicht der beste Lauf.

Der beste Lauf wird neu trainiert (gleiche Konfiguration wie damals). Danach werden
diese Beispiele mit dem wiederhergestellten Modell neu erzeugt und dieser Abschnitt
aktualisiert.

## Dateien

| Datei | Inhalt |
|---|---|
| `plain_hallo_welt.png/svg` | Schlichtes „Hallo Welt!“ |
| `connected_writing.png/svg` | Verbundenes Schreiben (Join-Vorschau) |
| `pangram.png/svg` | Langer englischer Satz |
| `german_greeting.png/svg` | Deutscher Gruß |
| `style_samples.png/svg` | Stil-Modus mit künstlichen Referenz-Glyphen (bekannt schwacher Pfad) |

## Ergebnisse des besten Laufs (vor dem Reset, zur Erinnerung)

- Val NLL −3.4987, Test −3.7362 (Startpunkt: −3.2776 / −3.5212)
- Hybrid Best-of-8: Top-1 80,8 %, Chamfer 0.792 mm (Start: 78,5 % / 0.832 mm)
- Aligned Style (6 Validation Writer): 0.938 mm (Start: 0.912 mm)
