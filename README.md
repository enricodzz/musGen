# musGen

Ein Transformer, der Klaviermusik unter Vorgaben erzeugt. Er wird auf [MAESTRO v3](https://magenta.withgoogle.com/datasets/maestro)
trainiert, mit der kostenlosen GPU in Google Colab. Die Vorgaben sind zuerst Metadaten (Komponist, Notendichte, Dynamik),
später Fließtext.

| Phase | Inhalt | Stand |
|---|---|---|
| 1 | Datensatz verstehen: Download, Prüfung, Audit, Komponisten-Klassen | fertig |
| 2 | Tokenisierung prüfen: Pedal, Round-Trip, Token-Cache | fertig |
| 3 | Training: Baseline (alle Conditions `ANY`) und bedingtes Modell | fertig (`baseline_v1`, `cond_v1`) |
| 4 | Conditioning auswerten: Treffgenauigkeit, CFG, Hörvergleich | fertig (Notebook 03) |
| 5 | Experimente: Bewertung mit Kennzahlen, Kontextlänge, mehr Daten, Modellgröße, BPE, Tempo | läuft: Notebook 04, Kontext 2048 |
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

## Training und Generieren (Phase 3–4)

| Notebook | Inhalt | Laufzeit |
|---|---|---|
| `02_training.ipynb` | Training starten oder fortsetzen, Lernkurven, erste Hörproben | T4-GPU |
| `03_generieren.ipynb` | Stücke mit Vorgaben erzeugen, Komponisten-Vergleich, Test der Treffgenauigkeit | GPU oder CPU |
| `04_bewerten.ipynb` | Modelle mit Kennzahlen und festen Hörproben vergleichen | T4-GPU empfohlen |

**Configs** in `configs/train/`:

- `smoke`: Mini-Modell (0,5 Mio. Parameter), Funktionstest.
- `baseline_v1`: 19,5 Mio. Parameter, 6 Layer, d=512, Kontext 1024 Tokens (≈ 28 s Musik), 150 Mio. Tokens (≈ 7 Epochen). Alle Conditions stehen auf `ANY`.
- `cond_v1`: dasselbe Modell mit Conditions, 300 Mio. Tokens.
- `cond_v1_ctx2048`: wie `cond_v1`, aber mit 2048 Tokens Kontext. Tokens pro Schritt und insgesamt bleiben gleich, damit der Vergleich nur die Kontextlänge misst.

**Gemessen auf einer Colab-T4:** etwa 52.000 Tokens/s. `baseline_v1` brauchte rund 50 Minuten und erreichte einen Val-Loss von 2,10 (ohne Vorgaben).
Der Val-Loss sank bis zum letzten Schritt, Overfitting trat also nicht auf.

**Modell:** Llama-artiger Decoder (RoPE, RMSNorm, SwiGLU, gebundene Embeddings) in reinem PyTorch.
Das Paket `transformers` wird bewusst nicht verwendet, weil es mit dem `tokenizers`-Pin kollidieren würde.

**Sequenz:** `COMPOSER_x DENSITY_x DYNAMICS_x [BOS] TimeShift Pitch Velocity Duration …`

- **Komponist:** 12 Klassen plus `OTHER`.
- **Dichte und Dynamik:** je 5 Quantil-Stufen (Noten/s bzw. mittlere Velocity). Gemessen wird am jeweiligen Trainingsfenster, nachdem es augmentiert wurde, damit Label und Musik immer zusammenpassen.
- **Jedes Merkmal kann `ANY` sein:** Das Condition-Dict `{"composer": "Chopin", "density": "hoch", "dynamics": None}` ist die Schnittstelle, an die später auch ein Text-Parser andockt.

**Training:**

- **Optimierung:** AdamW mit Warmup und Cosine-Schedule, fp16 auf der T4 bzw. bf16 ab Ampere, Gradient Clipping.
- **Augmentation auf Token-Ebene:** Transposition ±3 Halbtöne, Velocity ±2 Stufen, Tempo ±5 %.
- **Condition-Dropout bei `cond_v1`:** 10 % der Fenster sind komplett `ANY` (für CFG), sonst wird jedes Merkmal mit 15 % Wahrscheinlichkeit zu `ANY`.
- **Checkpoints:** `best.pt` bei jeder Verbesserung, `last.pt` alle 10 Minuten und am Ende. Beide werden atomar geschrieben, ein erneuter Start setzt fort.

**Generieren:**

- **KV-Cache** beschleunigt das Sampling.
- **Gleitendes Fenster:** Der Condition-Präfix bleibt immer im Kontext.
- **TSD-Grammatik:** Es entstehen nur gültige Token-Folgen.
- **Classifier-Free Guidance** (`cfg_scale`) verstärkt die Vorgaben.
- **Stopp:** Die Generierung endet nach der gewünschten Zahl von Sekunden.
- **Gut abgedeckte Vorgaben klingen am besten:** Komponisten mit viel Trainingsmaterial und häufige Kombinationen, also leise mit wenigen Noten pro Sekunde, laut mit vielen. Je dichter die Musik, desto kürzer sollte das Stück sein: Bei Dichte „sehr niedrig“ reicht der Kontext für etwa 49 s, bei „sehr hoch“ nur für etwa 14 s. Danach vergisst das Modell immer wieder die ältere Hälfte. Beispiele stehen in Notebook 03.

## Bewerten (Phase 5)

Notebook 04 vergleicht beliebig viele fertige Läufe. Echte und erzeugte Ausschnitte sind gleich lang (1000 Tokens) und beginnen mitten in einem Stück.
Die echten stammen aus dem Test-Split.

- **Loss nach Token-Art:** TimeShift, Pitch, Velocity und Duration getrennt, jeweils mit und ohne Vorgaben.
- **Notenstatistik:** 11 Merkmale, z. B. Dichte, Tonumfang, Tonklassen-Entropie, gleichzeitig klingende Töne und Notendauer. Für jedes Merkmal wird gemessen, wie stark sich die Verteilungen von echter und erzeugter Musik überlappen.
- **Fréchet Music Distance** mit CLaMP-2-Embeddings, die Standard-Kennzahl der Literatur. Das Paket braucht `transformers` und läuft deshalb in einer eigenen Umgebung.
- **Komponisten-Treue:** Ein linearer Klassifikator auf den inneren Zuständen von `baseline_v1` prüft, ob ein erzeugtes „Chopin“-Stück als Chopin erkannt wird. Seine Trefferquote auf echter Musik ist die Obergrenze.
- **Treffsicherheit** bei Dichte und Dynamik sowie **feste Hörproben** mit gleichem Seed für alle Modelle.

Die Tabellen landen mit Zeitstempel in `MyDrive/musGen/runs/bewertung/`.

## Struktur

```
configs/tokenizer/tsd_v1.json            Tokenizer-Einstellungen (ein Experiment = eine Datei)
configs/train/*.json                     Trainings-Configs (smoke, baseline_v1, cond_v1, cond_v1_ctx2048)
notebooks/01_daten_und_tokenizer.ipynb   Colab: Phase 1–2 komplett
notebooks/02_training.ipynb              Colab: Training (GPU)
notebooks/03_generieren.ipynb            Colab: Generieren mit Vorgaben
notebooks/04_bewerten.ipynb              Colab: Modelle mit Kennzahlen vergleichen
src/musgen/
  data/maestro.py        Download + SHA256, MIDI-Extraktion (auch aus dem 101-GB-Archiv), Metadaten, Komponisten-Klassen
  data/midi.py           Laden mit symusic, Pedal einrechnen, Notenarrays in Sekunden, Ausschnitte
  data/audit.py          Datensatz-Audit
  tokenization/tokenizer.py   Config → MidiTok-Tokenizer, encode/decode
  tokenization/roundtrip.py   MIDI → Tokens → MIDI mit Fehlermaßen
  tokenization/cache.py       Token-Cache pro Split (uint16-Tokens, Offsets, Noten, Metadaten)
  model/gpt.py           Decoder (RoPE, RMSNorm, SwiGLU) mit KV-Cache
  model/generate.py      Sampling: Grammatik-Maske, gleitendes Fenster, CFG; Batch-Sampling für Auswerte-Sätze
  training/conditions.py Condition-Schnittstelle: Dict ↔ Präfix-Tokens, Stufen-Grenzen
  training/data.py       Trainingsfenster, Augmentation per Lookup-Tabelle, Condition-Labels
  training/train.py      Trainingsschleife mit Evaluation und Checkpoints
  inference.py           Checkpoint laden, Stück erzeugen, Ergebnis nachmessen
  evaluation/sets.py     gleich lange Ausschnitte: echt (Token-Cache) und erzeugt
  evaluation/metrics.py  Loss nach Token-Art, Notenstatistik, Fréchet-Distanz, Treffsicherheit
  evaluation/probe.py    Komponisten-Klassifikator auf den inneren Zuständen eines Modells
  evaluation/clamp2_embed.py   CLaMP-2-Embeddings für FMD (läuft in eigener Umgebung)
  plots.py               Lernkurven
  audio.py               MIDI → WAV mit FluidSynth (zum Anhören in Colab)
  cli.py                 Kommandozeile für lokale Läufe
tests/                   pytest (Pedal, Tokenizer, Modell, KV-Cache, Grammatik, Batches, Training mit Fortsetzen, Bewertung)
```

## Lokal

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[train,dev]"   # torch nur für Training/Tests nötig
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

```powershell
# Funktionstest des Trainings auf der CPU (~6 min) und ein Stück daraus
.venv\Scripts\python -m musgen.cli train    --config configs/train/smoke.json --cache artifacts/cache/tsd_v1
.venv\Scripts\python -m musgen.cli generate --checkpoint artifacts/runs/smoke/best.pt --out test.mid --composer chopin --density mittel --seconds 20
```

Echtes Training gehört auf die GPU in Colab: Lokal schafft die CPU nur rund 2.000 Tokens/s.

## Colab

**Notebooks öffnen:**

| | |
|---|---|
| 01 · Daten und Tokenizer (CPU) | [![In Colab öffnen](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enricodzz/musGen/blob/main/notebooks/01_daten_und_tokenizer.ipynb) |
| 02 · Training (T4-GPU) | [![In Colab öffnen](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enricodzz/musGen/blob/main/notebooks/02_training.ipynb) |
| 03 · Generieren (GPU oder CPU) | [![In Colab öffnen](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enricodzz/musGen/blob/main/notebooks/03_generieren.ipynb) |
| 04 · Bewerten (T4-GPU empfohlen) | [![In Colab öffnen](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enricodzz/musGen/blob/main/notebooks/04_bewerten.ipynb) |

Für Notebook 01 reicht die CPU-Laufzeit, so bleibt das GPU-Kontingent fürs Training.
Notebook 02 speichert Checkpoints in `MyDrive/musGen/runs/<name>/` und setzt nach einem Abbruch dort fort.
Die Setup-Zelle klont das öffentliche Repo, ein Token ist nicht nötig.

Falls das Repo später privat wird, braucht Colab einen GitHub-Token mit Lesezugriff:
Lege auf GitHub einen *fine-grained token* an, nur für `musGen` und mit *Contents: Read-only*.
Speichere ihn dann in Colab unter 🔑 *Secrets* als `GITHUB_TOKEN` und aktiviere *Notebook access*.
Die Setup-Zelle verwendet ihn automatisch und gibt ihn nie aus.

Ohne GitHub geht es auch so: `REPO_URL = ""` setzen und den Projektordner nach `MyDrive/musGen/code` kopieren, aber **ohne** `data/`, `.venv/`, `artifacts/` und das ZIP-Archiv.

Die Ergebnisse liegen danach in `MyDrive/musGen/artifacts/` (`audit/`, `roundtrip/`, `cache/tsd_v1/`, `composer_classes.json`).

## Bekannte Stolpersteine

- **tokenizers 1.0** hat `tokenizers.trainers` entfernt, daran scheitert MidiTok 3.1.1 schon beim Import. Deshalb ist `tokenizers<1.0` gepinnt.
  musgen selbst nutzt `transformers` nicht. Nur die FMD-Messung (CLaMP 2) braucht es; sie läuft deshalb in Notebook 04 in einer eigenen Umgebung mit `transformers<5`.
- **symusic 0.6.0:** `Synthesizer.render()` funktioniert nicht. Zum Anhören wird deshalb FluidSynth verwendet, das auch das Sustain-Pedal korrekt umsetzt.
- **MidiTok 3.1:** `use_time_signatures` und `use_pitchdrum_tokens` sind standardmäßig an. Die Config schaltet beide explizit aus.
- **symusic `clip(..., clip_end=True)`** entfernt Noten, die über das Ende hinausklingen, statt sie zu kürzen. `excerpt()` nutzt deshalb `clip_end=False`.
- **Windows:** Prozess-Pools sind dort langsamer als ein einzelner Prozess, weil jeder Worker MidiTok neu importiert (etwa 6 s).
  Der Standard ist dort deshalb 1 Prozess, unter Linux und in Colab werden alle Kerne genutzt.

## Daten und Lizenz

MAESTRO v3.0.0 (Google LLC) steht unter [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Daten, Caches und Hörproben gehören deshalb nicht ins Repo; die `.gitignore` schließt sie aus.
Quelle: Hawthorne et al., *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*, ICLR 2019.
