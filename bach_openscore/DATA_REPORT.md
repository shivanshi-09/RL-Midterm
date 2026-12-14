# Cleaning report: Bach and OpenScore two-voice data

## Result

All **8,110** exported sequences passed the independent validator. The package contains **1,201,321 joint time steps**, or **2,402,642 per-voice tokens**, on a grid of four steps per quarter note.

| Measure | Bach | String quartets |
|---|---:|---:|
| Original score files | 350 | 196 |
| Source files with retained data | 350 | 195 |
| Parent work groups represented | 304 | 178 |
| Clean sequences | 530 | 7,580 |
| Source measures parsed | 5,572 | 130,534 |
| Source measures retained | 5,562 | 91,700 |
| Joint time steps | 76,386 | 1,124,935 |
| Encoded note attacks | 39,299 | 585,389 |

Measures include pickups and complementary partial measures. Encoded attack counts include explicitly annotated attacks needed to initialize a segment that starts inside a source sustain. No augmentation has been applied.

## Training splits

Allocation keeps source/composition groups together and targets approximately 80/10/10 retained source files. It is not a random split of overlapping windows.

| Dataset / split | Source files | Sequences | Joint time steps |
|---|---:|---:|---:|
| Bach / train | 280 | 431 | 61,670 |
| Bach / valid | 35 | 53 | 7,308 |
| Bach / test | 35 | 46 | 7,408 |
| Quartets / train | 156 | 5,998 | 903,145 |
| Quartets / valid | 20 | 785 | 104,631 |
| Quartets / test | 19 | 797 | 117,159 |

Bach grouping uses whole parent BWV works and shared normalized hymn text titles. Quartet files/movements stay with their parent work. Identical complete selected-note event streams join groups. These checks protect the known relationships; they do not establish perfect tune-family independence under every alternative hymn title.

## Natural texture

Fractions below refer to retained time steps and include pauses where both voices rest.

| Dataset | Two active voices | One active voice | Both silent |
|---|---:|---:|---:|
| Bach | 98.09% | 0.18% | 1.74% |
| Quartets | 66.42% | 27.38% | 6.20% |

The quartet material supplies substantial naturally monophonic passages. No part was artificially muted. Use a source label and balanced sampling when mixing the corpora; quartet data contain many more frames.

## Meter and sequence lengths

### Bach

- 4 retained sequences contain a meter change; 5 transitions occur inside retained sequences.
- Median sequence length: 128 frames; range: 20–640 frames.
- Sequences at least 64 / 128 / 256 frames: 515 / 284 / 61.
- Retained meter frame counts: 4/4: 65,312, 3/4: 10,156, 3/2: 576, 12/8: 342.

### Quartets

- 243 retained sequences contain a meter change; 480 transitions occur inside retained sequences.
- Median sequence length: 72 frames; range: 8–6,928 frames.
- Sequences at least 64 / 128 / 256 frames: 4,187 / 2,476 / 1,167.
- Retained meter frame counts: 4/4: 274,440, 3/4: 266,080, 2/2: 208,272, 2/4: 168,422, 6/8: 118,871, 3/8: 31,757, 12/8: 19,316, 3/2: 14,566, 6/4: 9,576, 9/8: 8,208, 9/4: 1,620, 4/8: 1,056, 5/4: 560, 12/16: 531, 4/2: 416, 15/8: 360, 2/8: 332, 5/8: 310, 12/4: 96, 27/8: 54, 8/16: 40, 7/4: 28, 1/2: 24.

These are transitions inside the retained data segments, not a claim of a complete scholarly movement segmentation. Numeric resets and explicit final/repeat barlines are used as conservative structural boundaries. A fixed number of frames does not correspond to the same number of bars in every meter.

## Exclusions and source repairs

The converter removes affected measures, not their surrounding valid music. It does not silently round timing or replace chords with arbitrary single notes. The detailed ledger is `excluded_measures.csv`; every source outcome is in `source_status.csv`. Rejection reason counts are non-exclusive because a measure can have several issues.

| Rejection reason | Bach measures | Quartet measures |
|---|---:|---:|
| broken_tie | 0 | 1,423 |
| chord | 0 | 12,470 |
| different_meters_between_parts | 0 | 248 |
| grace_note | 3 | 5,730 |
| invalid_measure_phase | 1 | 46 |
| mid_measure_meter_change | 0 | 192 |
| missing_meter | 0 | 269 |
| off_grid_bar_length | 0 | 14 |
| off_grid_note_boundary | 3 | 15,537 |
| off_grid_pickup_phase | 0 | 8 |
| overfull_measure | 1 | 46 |
| overlapping_notes | 0 | 1,268 |
| unaligned_measure_boundaries | 0 | 5,515 |

Additional valid runs below the two-notated-measure minimum are omitted. Runs in which both parts remain silent throughout are omitted; a single active voice is retained.

One entire source is excluded: **Janáček String Quartet No. 1, `sq7158117`**, because two source parts are named Violoncello. The package preserves that original score and flags the ambiguity rather than merging or choosing a cello silently.

Twelve original files triggered music21 parser errors involving malformed displayed metronome units or hidden-notation display flags. Minimal in-memory repairs make all twelve parse; eleven have an unambiguous selected pair and enter the cleaned data. The remaining one is the duplicate-cello source above. Original source bytes are untouched. Structural fingerprints confirm that the permitted display edits leave other score content unchanged. Per-source actions are recorded in `source_events.jsonl`; the separate parser-repair audit is under `validation/`.

## Validation evidence

- All 8,110 NPZ files passed checksums, shape/type checks, token decoding and comparison with source note intervals.
- Sounding pitches, bar positions, pickup phases, meter, boundary reattacks, exclusions and split lists were checked.
- Source and composition-group identifiers are disjoint across train, validation and test.
- Ten source-based regression tests passed, covering ties, repeated notes, silence, pickups, meter changes, unsupported rhythms, overlapping voices, solo passages and measure-number suffixes.
- Fresh parsing of representative original Bach and quartet files exactly matched regenerated cached output.

See `validation.json`, `validation/fresh_parse_check.json`, and the executable validator and regression tests.

## Source versions and interpretation

Bach comes from music21 10.5.2, default Riemenschneider catalogue (371 catalogue entries resolving to 350 unique files). OpenScore comes from commit `2614b0b2958dd1ce3f52e172a43e5f4d0e29570f` (196 files in 179 work directories). Original score bytes, source manifests and attribution are included.

This is a dataset of selected written note events. Dynamics, performance tempo, ornament realization, articulation and fermata lengthening are not represented. Filtering changes the retained rhythmic/style distribution, especially in quartets. The raw sources and code support a separately validated rebuild on a finer grid.
