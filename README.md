# musGen

Ein Transformer, der Klaviermusik unter Vorgaben erzeugt. Er wird auf [MAESTRO v3](https://magenta.withgoogle.com/datasets/maestro)
trainiert, mit der kostenlosen GPU in Google Colab. Die Vorgaben sind zuerst Metadaten (Komponist, Notendichte, Dynamik),
später Fließtext.

| Phase | Inhalt | Stand |
|---|---|---|
| 1 | Datensatz verstehen: Download, Prüfung, Audit, Komponisten-Klassen | fertig |
| 2 | Tokenisierung prüfen: Pedal, Round-Trip, Token-Cache | fertig |
| 3 | Baseline-Training mit Condition-Dropout | als Nächstes |
| 4 | Conditioning: Komponist, Dichte, Dynamik pro Fenster, CFG | offen |
| 5 | Experimente: BPE, Pedal-Tokens, Kontextlänge, Modellgröße, Tempo, mehr Daten | offen |
| 6 | Fließtext → Condition-Schema | offen |

## Befunde aus Phase 1–2

Alle 1.276 MIDI-Dateien wurden lokal gemessen.

| Befund | Folge |
|---|---|
| Jede Datei hat genau ein Tempo-Event (120 BPM), die Taktart 4/4 und keine Tonart | Das sind Platzhalter: keine Tempo- oder Takt-Tokens. Tempo und Tonart müssen später geschätzt werden. |
| Das Sustain-Pedal ist im Median 68 % der Zeit gedrückt. Die mediane Notendauer ist roh 0,09 s, mit Pedal 0,28 s | Das Pedal wird in die Notendauern eingerechnet (`sustain: "bake"`). |
| CC64 ist kontinuierlich (92 % Halbpedal-Werte) mit 13 Events/s, mehr als die Noten (9,8/s) | Keine rohen Control-Change-Tokens. |
| 50 % der Onsets folgen weniger als 62,5 ms auf den vorherigen | Zeitraster von etwa 21 ms statt der MidiTok-Voreinstellung von 62,5 ms. |
| 68 % der Varianz der Notendichte und 75 % der Velocity liegen innerhalb der Stücke (30-s-Fenster) | Labels für Dichte und Dynamik werden pro Trainingsfenster berechnet, nicht pro Stück. |
| Die Top 12 der Komponisten decken 88 % der Stunden ab, 34 Komponisten haben höchstens 3 Aufnahmen | 12 Komponisten-Klassen plus `OTHER`. Bearbeitungen wie „Bach / Busoni" landen in `OTHER`. |
| Round-Trip mit `tsd_v1` auf dem Validation-Split: 100 % der Noten zurück, Onset-Fehler im Mittel 5 ms und höchstens 10,5 ms, 0,3 % der Dauern auf 6 s gekürzt | Der Tokenizer ist praktisch verlustfrei. |
| Token-Cache: Train 21,1 Mio., Validation 2,4 Mio., Test 2,8 Mio. Tokens, rund 34–38 Tokens/s | 1024 Tokens entsprechen etwa 28 s Musik. Der Train-Split passt mit 42 MB komplett in den RAM. |

## Struktur

```
configs/tokenizer/tsd_v1.json            Tokenizer-Einstellungen (ein Experiment = eine Datei)
notebooks/01_daten_und_tokenizer.ipynb   Colab: Phase 1–2 komplett
src/musgen/
  data/maestro.py        Download + SHA256, MIDI-Extraktion (auch aus dem 101-GB-Archiv), Metadaten, Komponisten-Klassen
  data/midi.py           Laden mit symusic, Pedal einrechnen, Notenarrays in Sekunden, Ausschnitte
  data/audit.py          Datensatz-Audit
  tokenization/tokenizer.py   Config → MidiTok-Tokenizer, encode/decode
  tokenization/roundtrip.py   MIDI → Tokens → MIDI mit Fehlermaßen
  tokenization/cache.py       Token-Cache pro Split (uint16-Tokens, Offsets, Noten, Metadaten)
  audio.py               MIDI → WAV mit FluidSynth (zum Anhören in Colab)
  cli.py                 Kommandozeile für lokale Läufe
tests/                   pytest (Pedal-Logik, Tokenizer, Round-Trip, ZIP-Sicherheit)
```

## Lokal

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest

# MIDI + CSV aus dem lokalen 101-GB-Archiv ziehen (nur ~85 MB, WAVs werden übersprungen)
.venv\Scripts\python -m musgen.cli extract --zip maestro-v3.0.0.zip --out data
# oder ohne Archiv: 56-MB-MIDI-Zip herunterladen und prüfen
.venv\Scripts\python -m musgen.cli download --out data

.venv\Scripts\python -m musgen.cli audit     --data data/maestro-v3.0.0
.venv\Scripts\python -m musgen.cli roundtrip --data data/maestro-v3.0.0 --config configs/tokenizer/tsd_v1.json
.venv\Scripts\python -m musgen.cli cache     --data data/maestro-v3.0.0 --config configs/tokenizer/tsd_v1.json --out artifacts/cache
```

Die Ergebnisse landen in `artifacts/`. Das Audit dauert etwa 40 s, der Cache etwa 7 min.

## Colab

**Notebook öffnen:** In Colab *Datei → Notebook öffnen → GitHub* wählen, *Private Repos einbeziehen* anhaken
und `enricodzz/musGen` auswählen. Alternativ direkt diesen Link nutzen:
<https://colab.research.google.com/github/enricodzz/musGen/blob/main/notebooks/01_daten_und_tokenizer.ipynb>.
Für Phase 1–2 reicht die CPU-Laufzeit, so bleibt das GPU-Kontingent fürs Training.

**Code klonen:** Das Repo ist privat, deshalb braucht die Setup-Zelle einmalig einen Token.

1. Auf GitHub unter *Settings → Developer settings → Personal access tokens → Fine-grained tokens* einen Token erzeugen.
   Dort *Only select repositories → musGen* und *Contents: Read-only* wählen.
2. In Colab unter 🔑 *Secrets* ein Secret `GITHUB_TOKEN` anlegen und *Notebook access* aktivieren.

Der Token wird nie ausgegeben, auch nicht in Fehlermeldungen. Ist das Repo öffentlich, ist kein Token nötig.
Ohne GitHub: `REPO_URL = ""` setzen und den Projektordner nach `MyDrive/musGen/code` kopieren, aber **ohne** `data/`, `.venv/`, `artifacts/` und das ZIP-Archiv.

Die Ergebnisse liegen danach in `MyDrive/musGen/artifacts/` (`audit/`, `roundtrip/`, `cache/tsd_v1/`, `composer_classes.json`).

## Bekannte Stolpersteine

- **tokenizers 1.0** hat `tokenizers.trainers` entfernt, daran scheitert MidiTok 3.1.1 schon beim Import. Deshalb ist `tokenizers<1.0` gepinnt.
  Für Phase 3 ist zu prüfen, ob das in Colab vorinstallierte `transformers` damit zusammenpasst.
- **symusic 0.6.0:** `Synthesizer.render()` funktioniert nicht. Zum Anhören wird deshalb FluidSynth verwendet, das auch das Sustain-Pedal korrekt umsetzt.
- **MidiTok 3.1:** `use_time_signatures` und `use_pitchdrum_tokens` sind standardmäßig an. Die Config schaltet beide explizit aus.
- **symusic `clip(..., clip_end=True)`** entfernt Noten, die über das Ende hinausklingen, statt sie zu kürzen. `excerpt()` nutzt deshalb `clip_end=False`.
- **Windows:** Prozess-Pools sind dort langsamer als ein einzelner Prozess, weil jeder Worker MidiTok neu importiert (etwa 6 s).
  Der Standard ist dort deshalb 1 Prozess, unter Linux und in Colab werden alle Kerne genutzt.

## Daten und Lizenz

MAESTRO v3.0.0 (Google LLC) steht unter [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Daten, Caches und Hörproben gehören deshalb nicht ins Repo; die `.gitignore` schließt sie aus.
Quelle: Hawthorne et al., *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*, ICLR 2019.
