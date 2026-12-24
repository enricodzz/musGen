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
| 5 | Experimente: Bewertung mit Kennzahlen, Kontextlänge, mehr Daten, Modellgröße, BPE, Tempo | läuft: Kontext 2048 ausgewertet, PianoCoRe aufbereitet, Stufe A (`mix_v1`) bereit zum Training |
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
| `05_hoertest.ipynb` | Blinder Hörtest: 24 Proben pro Modell bewerten, Auswertung, Favoriten nachhören, Runde 2 mit echten Stücken | T4-GPU empfohlen |

**Configs** in `configs/train/`:

- `smoke`: Mini-Modell (0,5 Mio. Parameter), Funktionstest.
- `baseline_v1`: 19,5 Mio. Parameter, 6 Layer, d=512, Kontext 1024 Tokens (≈ 28 s Musik), 150 Mio. Tokens (≈ 7 Epochen). Alle Conditions stehen auf `ANY`.
- `cond_v1`: dasselbe Modell mit Conditions, 300 Mio. Tokens.
- `cond_v1_ctx2048`: wie `cond_v1`, aber mit 2048 Tokens Kontext. Tokens pro Schritt und insgesamt bleiben gleich, damit der Vergleich nur die Kontextlänge misst.
- `mix_smoke`: Mini-Modell, Funktionstest für gemischte Daten und Vorgaben pro Abschnitt.
- `mix_v1` (Stufe A): Modell, Kontext und Token-Budget wie `cond_v1_ctx2048`, aber mit Zusatzdaten (15 % MAESTRO, 85 % PianoCoRe),
  Herkunfts-Token, 36 Komponisten-Klassen und Dichte/Dynamik pro 10-s-Abschnitt. So misst der Vergleich, was Daten und Vorgaben bringen.
- `mix_v1_ft`: Feintuning von `mix_v1` nur auf MAESTRO, 30 Mio. Tokens mit kleinerer Lernrate (`init_from: "mix_v1"`).

**Gemessen auf einer Colab-T4:** etwa 52.000 Tokens/s. `baseline_v1` brauchte rund 50 Minuten und erreichte einen Val-Loss von 2,10 (ohne Vorgaben).
Der Val-Loss sank bis zum letzten Schritt, Overfitting trat also nicht auf.

**Modell:** Llama-artiger Decoder (RoPE, RMSNorm, SwiGLU, gebundene Embeddings) in reinem PyTorch.
Das Paket `transformers` wird bewusst nicht verwendet, weil es mit dem `tokenizers`-Pin kollidieren würde.

**Sequenz:** `COMPOSER_x DENSITY_x DYNAMICS_x [BOS] TimeShift Pitch Velocity Duration …`

- **Komponist:** 12 Klassen plus `OTHER`.
- **Dichte und Dynamik:** je 5 Quantil-Stufen (Noten/s bzw. mittlere Velocity). Gemessen wird am jeweiligen Trainingsfenster, nachdem es augmentiert wurde, damit Label und Musik immer zusammenpassen.
- **Jedes Merkmal kann `ANY` sein:** Das Condition-Dict `{"composer": "Chopin", "density": "hoch", "dynamics": None}` ist die Schnittstelle, an die später auch ein Text-Parser andockt.

**Sequenz der `mix`-Modelle:** `SOURCE_x COMPOSER_x [BOS] DENSITY_a DYNAMICS_b … TimeShift DENSITY_c DYNAMICS_d …`

- **Vorgaben pro Abschnitt:** Dichte und Dynamik stehen nicht im Präfix, sondern als zwei Steuer-Tokens am Anfang jedes 10-s-Abschnitts,
  direkt nach dem TimeShift, der in den Abschnitt führt. Sie beschreiben den folgenden Abschnitt. Ein Wert im Condition-Dict gilt für das
  ganze Stück, eine Liste ergibt einen Verlauf, z. B. `{"dynamics": ["sehr niedrig", "mittel", "sehr hoch"]}`. Die Zeit wird in ganzen
  Ticks gezählt, so liegen die Grenzen beim Training und beim Generieren an derselben Stelle.
- **Stufengrenzen** kommen aus den vollständigen Abschnitten der MAESTRO-Fenster, so behalten die Stufen ihre Bedeutung.
  Sie liegen niedriger als bei `cond_v1`, weil dort jedes Fenster einmal zählt und dichte Passagen damit mehr Gewicht bekommen.
- **Herkunft** (`source`): MAESTRO, Aria-AMT, Transkun V2, ByteDance oder ATEPP. Beim Generieren steht sie auf MAESTRO.
- **Komponisten:** alle mit mindestens 10 Stunden in den kombinierten Daten, 36 Klassen plus `OTHER`.
- Steuer- und Präfix-Tokens sind nie Lernziele. Ältere Checkpoints laufen unverändert weiter.

**Training:**

- **Optimierung:** AdamW mit Warmup und Cosine-Schedule, fp16 auf der T4 bzw. bf16 ab Ampere, Gradient Clipping.
- **Augmentation auf Token-Ebene:** Transposition ±3 Halbtöne, Velocity ±2 Stufen, Tempo ±5 %.
- **Condition-Dropout bei `cond_v1`:** 10 % der Fenster sind komplett `ANY` (für CFG), sonst wird jedes Merkmal mit 15 % Wahrscheinlichkeit zu `ANY`.
  Bei `mix_v1` zusätzlich: jeder einzelne Abschnitt mit 10 %, die Herkunft mit 10 %. Das komplette `ANY` lässt die Herkunft stehen, wie der CFG-Zweig.
- **Gemischte Daten:** Configs mit `data` ziehen jedes Fenster aus einem der Caches, gewichtet. Das beste Modell wird am MAESTRO-Val-Loss gemessen.
- **Feintuning:** `init_from` startet mit Gewichten und Vorgaben-Spezifikation eines anderen Laufs, mit frischem Optimizer und Lernraten-Verlauf.
- **Checkpoints:** `best.pt` bei jeder Verbesserung, `last.pt` alle 10 Minuten und am Ende. Beide werden atomar geschrieben, ein erneuter Start setzt fort.

**Generieren:**

- **KV-Cache** beschleunigt das Sampling.
- **Gleitendes Fenster:** Der Condition-Präfix bleibt immer im Kontext.
- **TSD-Grammatik:** Es entstehen nur gültige Token-Folgen.
- **Classifier-Free Guidance** (`cfg_scale`) verstärkt die Vorgaben.
- **Steuer-Tokens** (`mix`-Modelle) fügt der Sampler selbst ein, sobald ein TimeShift einen neuen Abschnitt erreicht; der CFG-Zweig ohne Vorgaben bekommt an derselben Stelle `ANY`.
  Ist der Kontext voll, baut der Sampler das gekürzte Fenster wie ein Trainingsfenster neu auf: Steuer-Tokens am Fensteranfang und
  Abschnitte ab dort gezählt, jeweils mit den Vorgaben des Stück-Abschnitts, in dem die Mitte liegt.
- **Prompt:** `Generator.piece(..., prompt=tokens)` setzt einen vorgegebenen Anfang fort, z. B. die ersten 10 s eines echten Stücks.
  Bei den `mix`-Modellen bekommt der Prompt seine Steuer-Tokens an denselben Stellen wie im Training.
- **Pausen-Grenze:** `max_silence=3.0` verbietet TimeShifts, nach denen länger als 3 s kein Ton mehr klingt (auch vor dem ersten Ton).
  In MAESTRO sind 99,9 % aller Pausen kürzer als 3,8 s.
- **Stopp:** Die Generierung endet nach der gewünschten Zahl von Sekunden.
- **Gut abgedeckte Vorgaben klingen am besten:** Komponisten mit viel Trainingsmaterial und häufige Kombinationen, also leise mit wenigen Noten pro Sekunde, laut mit vielen. Je dichter die Musik, desto kürzer sollte das Stück sein: Bei Dichte „sehr niedrig“ reicht der Kontext für etwa 49 s, bei „sehr hoch“ nur für etwa 14 s. Danach vergisst das Modell immer wieder die ältere Hälfte. Beispiele stehen in Notebook 03.

## Bewerten (Phase 5)

Notebook 04 vergleicht beliebig viele fertige Läufe. Echte und erzeugte Ausschnitte sind gleich lang (1000 Tokens) und beginnen mitten in einem Stück.
Die echten stammen aus dem Test-Split.

- **Loss nach Token-Art:** TimeShift, Pitch, Velocity und Duration getrennt, jeweils mit und ohne Vorgaben.
- **Notenstatistik:** 12 Merkmale, z. B. Dichte, Tonumfang, Tonklassen-Entropie, gleichzeitig klingende Töne, Notendauer und längste Pause. Für jedes Merkmal wird gemessen, wie stark sich die Verteilungen von echter und erzeugter Musik überlappen.
- **Fréchet Music Distance** mit CLaMP-2-Embeddings, die Standard-Kennzahl der Literatur. Das Paket braucht `transformers` und läuft deshalb in einer eigenen Umgebung.
- **Komponisten-Treue:** Ein linearer Klassifikator auf den inneren Zuständen von `baseline_v1` prüft, ob ein erzeugtes „Chopin“-Stück als Chopin erkannt wird. Seine Trefferquote auf echter Musik ist die Obergrenze.
- **Treffsicherheit** bei Dichte und Dynamik sowie **feste Hörproben** mit gleichem Seed für alle Modelle.

Die Tabellen landen mit Zeitstempel in `MyDrive/musGen/runs/bewertung/`.

**Erste Ergebnisse** (baseline_v1, cond_v1, cond_v1_ctx2048):

- **Kontext 2048 nutzt das Modell:** Val-Loss 2,03 auf vollen Fenstern gegen 2,07 bei cond_v1, vor allem bei Tonhöhen und Rhythmus. Lange Hörproben halten besser zusammen.
- **Dafür folgt ctx2048 den Vorgaben schlechter:** Dichte und Dynamik genau getroffen in 45–47 % statt 62–77 %, Komponisten seltener erkannt. Ein Mittelwert über eine Minute sagt wenig über die einzelne Stelle; Vorgaben pro Abschnitt sollen das beheben.
- **Komponisten-Vorgaben wirken:** Erzeugte Stücke werden oft häufiger erkannt als echte. Ausnahme ist Mozart mit nur 3,9 Trainingsstunden.
- **Allen Modellen fehlen die Extreme:** zu kurze Noten, weniger gleichzeitig klingende Töne, kleinerer Tonumfang. Ein Grund ist wahrscheinlich top-p 0,95, das die seltensten Tokens abschneidet.

**Stufe A** (mix_v1, mix_v1_ft):

- **Bester Loss:** 1,98 auf vollen Fenstern gegen 2,03 bei ctx2048, mit und ohne Vorgaben gleich viel besser. Der Gewinn kommt also aus den Daten.
  Das Feintuning auf MAESTRO bringt nur noch 0,007.
- **Vorgaben pro Abschnitt wirken am besten:** Dichte 73–76 % und Dynamik 84–86 % genau getroffen, fast immer höchstens eine Stufe daneben.
- **Aber die Musik klingt schlechter:** noch kürzere Noten (Median 0,21–0,23 s, echt 0,32 s), weniger gleichzeitig klingende Töne (3,3–3,5 statt 5,7),
  FMD 66–76 gegen 58 bei cond_v1, Komponisten seltener erkannt. Beim Hören „mau“ bis „wirr“, teils mit langen Pausen.
- **An den Daten liegt es nicht:** Die PianoCoRe-Transkriptionen haben eher längere Noten als MAESTRO und lange Pausen mitten im Stück
  nicht häufiger. Viele beginnen aber mit Stille (ByteDance: 58 % mit mindestens 2 s). Verdacht für die kurzen Noten: das Sampling.
  Das prüft Notebook 05.

## Hörtest (Notebook 05)

Kennzahlen sagen nicht, ob Musik gefällt. Notebook 05 erzeugt pro Modell 24 Stücke in drei Einstellungen (Temperatur 1,0; Temperatur 0,85;
Fortsetzung eines 10-s-Anfangs aus dem MAESTRO-Test) und spielt sie blind und gemischt vor. Bewertet wird von 1 bis 5 per Knopf, jede
Bewertung wird sofort in `MyDrive/musGen/hoertest/<TEST>/` gespeichert, unterbrechen geht jederzeit. Die Auswertung zeigt die Mittel pro
Modell und Einstellung, die Favoriten und welche Merkmale der Musik mit den Bewertungen zusammenhängen.

- **Klang:** Klavier aus MuseScore General (MIT-Lizenz, SHA-256-geprüft) statt des dünnen General-MIDI-Klaviers, wenn FluidSynth es abspielen kann.
- **Fair:** alle Proben gleich laut, die Stille vor dem ersten Ton abgeschnitten, lange Pausen begrenzt (`MAX_PAUSE`).
- **Ohne Hören:** Notenstatistik pro Modell für top-p 0,95 und 1,0 sowie Temperatur 0,85, ohne Pausen-Grenze.
- **Danach:** Favoriten nicht mehr blind nachhören, bei Fortsetzungen auch nur den Teil des Modells. Dazu die Merkmale gut und
  schlecht bewerteter Proben neben echter Musik, ein Geschmacks-Score (Ridge-Regression auf den 12 Merkmalen, ehrlich per
  Leave-one-out geprüft) und eine Schätzung aus den vorhandenen Bewertungen, ob „beste von 4 nach Score“ geholfen hätte.
- **Runde 2 (optional):** echte Anfänge als Obergrenze und 12 Proben aus Runde 1 unerkannt noch einmal (wie verlässlich sind
  die Bewertungen?). Gegen die Standard-Einstellung treten an: top-p 1,0, CFG 1,0 und „beste von 8 nach Geschmacks-Score“.

**Ergebnis Runde 1** (120 Proben, ein Hörer):

- **Temperatur 0,85 gefällt deutlich schlechter:** Mittel 2,8 gegen 3,4. Das ist das klarste Ergebnis. Fortsetzung und
  Standard liegen gleichauf.
- **Die Modelle liegen dicht beieinander** (3,0–3,5). `baseline_v1` liegt vorn, bei 24 Proben pro Modell ist das aber nicht
  belegt. Den besseren Loss der mix-Modelle hört man nicht.
- **Gefallen hat:** mehr verschiedene Tonklassen, größerer Tonumfang, längere Noten, weniger Noten pro Sekunde. Gerade bei der
  Notendauer liegen die Modelle am weitesten von echter Musik entfernt.

## Zusatzdaten: PianoCoRe (Phase 5)

[PianoCoRe 1.0](https://zenodo.org/records/19186016) sammelt rund 250.000 Klavier-Aufnahmen. Außer den ASAP-Zeilen (das sind MAESTRO-Aufnahmen)
ist alles aus Audio transkribiert. Die Auswahl in `configs/data/pianocore_v1.json` wird ein eigener Token-Cache neben dem von MAESTRO,
mit demselben Tokenizer. Der MAESTRO-Cache bleibt unverändert.

| | Train | Validierung |
|---|---|---|
| Aufnahmen | 25.467 | 528 |
| Werke | 4.427 | 528 |
| Stunden | 2.117 | 54 |
| Tokens | 235 Mio. | 6 Mio. |

Zum Vergleich MAESTRO-Train: 585 Werke, 159 Stunden, 21 Mio. Tokens.

- **Auswahl:** Tier B mit dem Etikett „high quality“. Im Train-Split höchstens 10 Aufnahmen pro Werk, die mit der besten Qualitätswertung zuerst.
  Beliebte Werke kommen in PianoCoRe bis zu 1.878-mal vor; ohne Grenze wären es 15.000 Stunden mit viel Wiederholung.
  Die Rangfolge steht im Cache (Spalte `rank`), ein Training kann also auch weniger Aufnahmen pro Werk nehmen.
  Validierung: eine Aufnahme pro Werk aus dem Test-Split von PianoCoRe.
- **MAESTRO-Testwerke fliegen raus**, in allen Einspielungen: 456 Werke. Werkverzeichnisnummern (Op., BWV, D., K., S., Hob., WoO, L.)
  lösen die meisten Titel auf, die übrigen stehen von Hand geprüft in `configs/data/pianocore_maestro_heldout.csv`.
  Ist ein Titel aus MAESTRO-Validierung oder -Test weder automatisch noch in der Tabelle abgedeckt, bricht die Auswahl ab.
  Alle Treffer schreibt der Befehl nach `data/pianocore/pianocore_v1/heldout_matches.csv`.
- **Quellen im Train-Split:** Aria-AMT 1.246 h, Transkun V2 507 h, ByteDance 226 h, ATEPP 138 h. Die Spalte `source` in `pieces.csv`
  ist die Grundlage für ein Herkunfts-Token.
- **Audit aller 25.995 Dateien:** Jede hat eine Spur und ein festes Tempo von 120 BPM, wie bei MAESTRO. Das Pedal ist im Median 60 % der Zeit
  gedrückt (MAESTRO: 68 %). Aria-AMT und ByteDance rechnen es schon in die Notenlängen ein, Transkun und ATEPP nicht;
  nach dem Einrechnen liegen die Notendauern nah beieinander, bei ATEPP etwas kürzer.
- **Round-Trip** auf 200 Dateien aus allen Quellen: alle Noten zurück, Onset-Fehler im Mittel 5 ms. PianoCoRe hat 31 Tokens/s (MAESTRO: 37)
  und ist ruhiger: Unter MAESTROs Stufengrenzen fallen 30 % der Fenster in Dichte „sehr niedrig“.

Erzeugt wird der Cache lokal mit `python -m musgen.cli pianocore` oder in Notebook 01, Abschnitt 7. Er landet in
`artifacts/cache/tsd_v1_pianocore_v1/` und ist rund 850 MB groß. Auf einem Laptop mit 8 Threads dauert das Tokenisieren knapp eine Stunde.

## Struktur

```
configs/tokenizer/tsd_v1.json            Tokenizer-Einstellungen (ein Experiment = eine Datei)
configs/train/*.json                     Trainings-Configs (smoke, baseline_v1, cond_v1, cond_v1_ctx2048)
configs/data/pianocore_v1.json           Auswahl der PianoCoRe-Zusatzdaten
configs/data/pianocore_maestro_heldout.csv   MAESTRO-Testwerke, die keine Werkverzeichnisnummer auflöst (von Hand geprüft)
notebooks/01_daten_und_tokenizer.ipynb   Colab: Phase 1–2 komplett
notebooks/02_training.ipynb              Colab: Training (GPU)
notebooks/03_generieren.ipynb            Colab: Generieren mit Vorgaben
notebooks/04_bewerten.ipynb              Colab: Modelle mit Kennzahlen vergleichen
notebooks/05_hoertest.ipynb              Colab: blinder Hörtest mit Bewertung 1-5
src/musgen/
  data/maestro.py        Download + SHA256, MIDI-Extraktion (auch aus dem 101-GB-Archiv), Metadaten, Komponisten-Klassen
  data/midi.py           Laden mit symusic, Pedal einrechnen, auf 120 BPM vereinheitlichen, Notenarrays, Ausschnitte
  data/pianocore.py      PianoCoRe: Download + MD5, Abgleich mit MAESTRO-Testwerken, Auswahl, Extraktion
  data/audit.py          Datensatz-Audit
  tokenization/tokenizer.py   Config → MidiTok-Tokenizer, encode/decode
  tokenization/roundtrip.py   MIDI → Tokens → MIDI mit Fehlermaßen
  tokenization/cache.py       Token-Cache pro Split (uint16-Tokens, Offsets, Noten, Metadaten)
  model/gpt.py           Decoder (RoPE, RMSNorm, SwiGLU) mit KV-Cache
  model/generate.py      Sampling: Grammatik-Maske, gleitendes Fenster, CFG, Steuer-Tokens pro Abschnitt; Batch-Sampling für Auswerte-Sätze
  training/conditions.py Condition-Schnittstelle: Dict ↔ Präfix- und Steuer-Tokens, Stufen-Grenzen, Herkunft
  training/data.py       Trainingsfenster, Augmentation per Lookup-Tabelle, Condition-Labels, Abschnitte, Mischung mehrerer Caches
  training/train.py      Trainingsschleife mit Evaluation und Checkpoints, gemischte Daten, Feintuning (init_from)
  inference.py           Checkpoint laden, Stück erzeugen, Ergebnis nachmessen
  evaluation/sets.py     gleich lange Ausschnitte: echt (Token-Cache) und erzeugt
  evaluation/metrics.py  Loss nach Token-Art, Notenstatistik, Fréchet-Distanz, Treffsicherheit
  evaluation/probe.py    Komponisten-Klassifikator auf den inneren Zuständen eines Modells
  evaluation/clamp2_embed.py   CLaMP-2-Embeddings für FMD (läuft in eigener Umgebung)
  evaluation/listening.py  Hörtest: Plan, Prompts, Proben, Bewertungen, Auswertung
  plots.py               Lernkurven
  audio.py               MIDI → WAV/MP3 mit FluidSynth, besserer Soundfont, gleiche Lautheit
  cli.py                 Kommandozeile für lokale Läufe
tests/                   pytest (Pedal, Tokenizer, Modell, KV-Cache, Grammatik, Batches, Training mit Fortsetzen, Bewertung, PianoCoRe,
                         Vorgaben pro Abschnitt, gemischte Daten, Feintuning)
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
# PianoCoRe als Zusatzdaten: Metadaten + MIDI-Archiv laden (3,1 GB, MD5-geprüft), auswählen, auspacken, tokenisieren
.venv\Scripts\python -m musgen.cli pianocore --config configs/data/pianocore_v1.json --maestro data/maestro-v3.0.0 --workers 8
# nur die Auswahl und die Liste der ausgeschlossenen MAESTRO-Testwerke, ohne Download des Archivs
.venv\Scripts\python -m musgen.cli pianocore --steps select
```

```powershell
# Funktionstest des Trainings auf der CPU (~6 min) und ein Stück daraus
.venv\Scripts\python -m musgen.cli train    --config configs/train/smoke.json --cache artifacts/cache/tsd_v1
.venv\Scripts\python -m musgen.cli generate --checkpoint artifacts/runs/smoke/best.pt --out test.mid --composer chopin --density mittel --seconds 20

# Configs mit gemischten Daten bekommen den Ordner, der beide Caches enthält (~10 min auf der CPU)
.venv\Scripts\python -m musgen.cli train    --config configs/train/mix_smoke.json --cache artifacts/cache
# Verlauf: eine Komma-Liste gibt eine Stufe pro 10-s-Abschnitt vor
.venv\Scripts\python -m musgen.cli generate --checkpoint artifacts/runs/mix_smoke/best.pt --out verlauf.mid --composer chopin --dynamics "sehr niedrig,mittel,sehr hoch" --seconds 30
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
| 05 · Hörtest (T4-GPU empfohlen) | [![In Colab öffnen](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enricodzz/musGen/blob/main/notebooks/05_hoertest.ipynb) |

Für Notebook 01 reicht die CPU-Laufzeit, so bleibt das GPU-Kontingent fürs Training.
Notebook 02 speichert Checkpoints in `MyDrive/musGen/runs/<name>/` und setzt nach einem Abbruch dort fort.
Die Setup-Zelle klont das öffentliche Repo, ein Token ist nicht nötig.

Falls das Repo später privat wird, braucht Colab einen GitHub-Token mit Lesezugriff:
Lege auf GitHub einen *fine-grained token* an, nur für `musGen` und mit *Contents: Read-only*.
Speichere ihn dann in Colab unter 🔑 *Secrets* als `GITHUB_TOKEN` und aktiviere *Notebook access*.
Die Setup-Zelle verwendet ihn automatisch und gibt ihn nie aus.

Ohne GitHub geht es auch so: `REPO_URL = ""` setzen und den Projektordner nach `MyDrive/musGen/code` kopieren, aber **ohne** `data/`, `.venv/`, `artifacts/` und das ZIP-Archiv.

Die Ergebnisse liegen danach in `MyDrive/musGen/artifacts/` (`audit/`, `roundtrip/`, `cache/tsd_v1/`, `composer_classes.json`).

Abschnitt 7 von Notebook 01 baut den PianoCoRe-Cache `cache/tsd_v1_pianocore_v1/`. Mit den 2 Threads der Colab-CPU dauert das voraussichtlich
mehrere Stunden. Schneller: den lokal gebauten Ordner `artifacts/cache/tsd_v1_pianocore_v1` nach `MyDrive/musGen/artifacts/cache/` hochladen.
Das Notebook erkennt einen vollständigen Cache an seiner `summary.json` und überspringt dann das Tokenisieren.

## Bekannte Stolpersteine

- **tokenizers 1.0** hat `tokenizers.trainers` entfernt, daran scheitert MidiTok 3.1.1 schon beim Import. Deshalb ist `tokenizers<1.0` gepinnt.
  musgen selbst nutzt `transformers` nicht. Nur die FMD-Messung (CLaMP 2) braucht es; sie läuft deshalb in Notebook 04 in einer eigenen Umgebung mit `transformers<5`.
- **symusic 0.6.0:** `Synthesizer.render()` funktioniert nicht. Zum Anhören wird deshalb FluidSynth verwendet, das auch das Sustain-Pedal korrekt umsetzt.
- **MidiTok 3.1:** `use_time_signatures` und `use_pitchdrum_tokens` sind standardmäßig an. Die Config schaltet beide explizit aus.
- **symusic `clip(..., clip_end=True)`** entfernt Noten, die über das Ende hinausklingen, statt sie zu kürzen. `excerpt()` nutzt deshalb `clip_end=False`.
- **Windows:** Prozess-Pools sind dort langsamer als ein einzelner Prozess, weil jeder Worker MidiTok neu importiert (etwa 6 s).
  Der Standard ist dort deshalb 1 Prozess, unter Linux und in Colab werden alle Kerne genutzt.

## Daten und Lizenz

MAESTRO v3.0.0 (Google LLC) und PianoCoRe 1.0 stehen beide unter [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Daten, Caches und Hörproben gehören deshalb nicht ins Repo; die `.gitignore` schließt sie aus.

- **MAESTRO:** Hawthorne et al., *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*, ICLR 2019.
- **PianoCoRe:** *PianoCoRe: Combined and Refined Piano MIDI Dataset*, TISMIR 2026, [doi:10.5334/tismir.333](https://doi.org/10.5334/tismir.333), Daten auf [Zenodo](https://zenodo.org/records/19186016).
