# Cleaned Bach and OpenScore two-voice data

Ready-to-load NumPy sequences, pinned original MusicXML sources, work-level splits,
preprocessing code, a NumPy loader, and independent validation are included.
See **DATA_REPORT.md** for measured retention and exclusion counts.

## Dataset decisions

- Bach: **soprano + bass**, with two audited nonstandard part-name mappings.
- Quartets: **violin I + cello**. Ambiguous duplicate cello parts are flagged.
- Grid: **4 steps per quarter note**, a sixteenth-note grid in musical time.
- Encoding: MIDI pitch / HOLD / REST. Actual ties sustain; untied repetitions attack.
- Keep contiguous valid runs of at least **two notated measures**, including partial
  measures. Invalid bars are never stitched together.
- Retain solo passages, including a voice resting for an entire segment. Discard
  runs in which both voices are silent throughout.
- End segments at repeat/final barlines and numeric measure-number decreases.
  Equal numbers with suffixes, such as 14 and 14a, do not themselves cause a cut.
- No transposition, octave folding, pitch/rhythm rounding or synthetic bass muting.

These are two-part reductions of larger scores, not independently composed duets.

## Quick start

Loading the prepared data requires **only NumPy**. From the extracted directory:

```python
import json
from pathlib import Path
import numpy as np

root = Path('.')
rows = [json.loads(s) for s in (root / 'manifest.jsonl').read_text().splitlines()]
row = next(r for r in rows if r['dataset'] == 'bach' and r['split'] == 'train')
with np.load(root / row['path'], allow_pickle=False) as data:
    tokens = data['tokens'].astype(np.int64)  # [T, 2]
    previous_pair = tokens[:-1]
    next_pair = tokens[1:]
    target_meter_numerator = data['meter_numerator'][1:]
    target_bar_position = data['bar_position'][1:]
```

The first pair may serve as a conditioning prompt. Predict targets using past tokens
and supplied meter context. **`sounding_pitch[t]` is AFTER action `tokens[t]`; shift
it when using it as model state. Feeding it while predicting that same action leaks
the target.**

`scripts/load_dataset.py` provides manifest loading, fixed-length windows, and balanced
corpus -> work -> window sampling without music21. Crops return the sounding state
immediately before the window, so leading HOLDs remain meaningful. Optional
`standalone=True` materializes initial HOLDs as pitch tokens for self-contained
examples and reports synthetic boundary attacks. Stored arrays are not modified.

## Token contract

| Value | Meaning |
|---|---|
| 0..127 | New note attack at that MIDI pitch |
| 128 | REST: silence for this frame |
| 129 | HOLD: continue an active note |

Every silent frame is REST. HOLD is legal only while a note is active.
`[60,129,129,129]` is one quarter-note C4; `[60,129,60,129]` is two eighth-note attacks.
The stored vocabulary uses raw MIDI IDs; explicitly adapt an older narrow melody
vocabulary. There is no stored padding token. Mask padding out of any minibatch loss.

If flattening a full-vocabulary joint action, cast before multiplication:
`joint = tokens[:,0].astype(np.int32) * 130 + tokens[:,1]`.

## Arrays and metadata

| NPZ key | Shape/type | Meaning |
|---|---|---|
| `tokens` | `[T,2]` uint8 | The two selected parts |
| `sounding_pitch` | `[T,2]` int16 | Sounding pitch after each action; -1 for silence |
| `meter_numerator`, `meter_denominator` | `[T]` int16 | Written meter |
| `bar_index` | `[T]` int32 | Source upper-part measure index |
| `bar_position` | `[T]` int32 | Tick position in the nominal bar, including pickups |
| `key_fifths` | `[T]` int16 | Written key signature at bar start; 99 means unavailable |

Key signatures are not inferred tonics/modes. The representation models notated
pitches and durations; dynamics, articulation, ornaments, fermatas and expressive
tempo are not realized as performance events.

`manifest.jsonl` records relative paths, source/work/group/split IDs, source-time
bounds, bar IDs and checksums. Rational times are `[numerator, denominator]` in
quarter-note units. `synthetic_initial_attacks` identifies notes that began before a
segment and are explicitly restarted at its new boundary. All internal attacks and
sustains match the normalized source events.

`source_events.jsonl` contains canonical source notes **before grid filtering**, plus
per-bar exclusion reasons and parser diagnostics. Train from the NPZ files, not all
events in this audit file. `schema.json` gives the complete format contract.

## Cleaning and splitting

Exclude affected bars for chords/double stops, within-part overlaps, grace notes,
unsupported pitches, broken ties, off-grid note boundaries, or invalid/misaligned
measure information. Exact rational times are used. Tuplets are excluded only when
their actual times miss the grid. Written repeats are not expanded.

When music21 fails on known display-only defects, a parse copy removes metronome
markings with empty beat-unit text and hidden-notation display flags that trigger
parser bugs. Original files remain unchanged. A structural fingerprint verifies
that other XML content, including pitches, durations, ties, meter and sound directives,
is unchanged; every action is recorded under `parser_repairs` in the source audit.

`train.txt`, `valid.txt`, and `test.txt` contain relative NPZ paths. Allocation targets
80/10/10 retained source files with whole groups kept together; frame proportions
can differ. Bach groups join parent BWV works, normalized hymn titles and variants.
Quartet groups keep all files/movements of one work together. Identical full
two-voice event streams merge groups. Crops and later augmentation inherit splits.
Hymn text titles are a conservative proxy, not definitive tune identities, so this
does not prove that every related melody under different titles was identified.

For mixed pretraining, retain the Bach/quartet source label and report validation
separately. Sampling the corpus first prevents long quartets from dominating solely
through their many windows. Use the same CE checkpoint, splits and encoding for
the CE, Psi-learning and PPO comparison.

## Rebuild and validate

Preprocessing requires Python 3.11+ and the pinned music21 dependency. Original
sources are included, so rebuilding needs no source download.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_music.py \
  --bach-manifest sources/bach/source_manifest.json \
  --quartet-manifest sources/quartets/source_manifest.json \
  --output rebuilt --ticks-per-quarter 4 --min-bars 2 --workers 4
python validation/validate_dataset.py --root rebuilt --report rebuilt/validation.json
python -m unittest discover -s validation -p 'test_prepare_music.py'
```

Use a fresh output directory: the preprocessor does not delete stale old NPZ files.
Changing the grid creates a different dataset requiring validation. Preserve this
release's group assignments if comparing grid variants. Acquisition scripts under
`sources/` are optional; their pinned sources are already present.

The independent validator decodes tokens into note intervals and compares them with
the clipped source events. It also checks hashes, sounding states, meter/pickup
phases, rejected bars, boundary attacks and split consistency. It does not call the
encoder to construct its expected answer. Source-based regressions cover ties,
reattacks, pickups, rests, meter changes, off-grid rhythms, overlaps, solo passages,
numbered half-bars, corruption and split leakage. The actual full-export validation
result is included as `validation.json`.

## Sources

- Bach: music21 **10.5.2**, default Riemenschneider catalogue, 350 distinct source
  files. The software licence does not replace corpus-encoding notices; original
  score bytes/notices and provenance are preserved under `sources/bach/`.
- OpenScore StringQuartets: commit
  `2614b0b2958dd1ce3f52e172a43e5f4d0e29570f`, **CC0-1.0**. Original licence and
  citation metadata are under `sources/quartets/provenance/`.

https://pypi.org/project/music21/10.5.2/
https://music21.org/music21docs/moduleReference/moduleCorpusChorales.html
https://github.com/OpenScore/StringQuartets
https://fourscoreandmore.org/openscore/stringquartets/
