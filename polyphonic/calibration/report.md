# Reward calibration: real Bach vs prior samples

172 non-overlapping 4/4 windows from train, valid (16-frame prompt + 128 frames), 4 prior samples each. Real Bach beats a prior sample on total reward in 70.5% of pairs.

| Metric | Bach | Prior |
|---|---:|---:|
| music_reward | 214.8745 | 184.7645 |
| soprano_note_density | 0.2418 | 0.2339 |
| bass_note_density | 0.2952 | 0.2895 |
| lockstep_fraction | 0.6271 | 0.6444 |
| soprano_flat_rhythm_bars | 0.6105 | 0.6235 |
| bass_flat_rhythm_bars | 0.6570 | 0.4172 |
| soprano_bar_repeats | 0.0233 | 0.0392 |
| bass_bar_repeats | 0.0000 | 0.0349 |
| bass_busier_bar_fraction | 0.5182 | 0.5574 |
| soprano_ngram_repeat_fraction | 0.0165 | 0.0023 |
| bass_ngram_repeat_fraction | 0.0023 | 0.0002 |
| reward_soprano_ngram | -5.4651 | -0.6831 |
| reward_bass_ngram | -0.9884 | -0.1017 |
| reward_bass_leap | 1.0174 | 1.4826 |
| consonant_attack_fraction | 0.7949 | 0.7894 |
| dissonant_attack_fraction | 0.1407 | 0.1465 |
| parallels | 0.0116 | 0.6410 |
| crossing_fraction | 0.0000 | 0.0001 |
| wide_spacing_fraction | 0.1468 | 0.1404 |
| soprano_out_of_key_fraction | 0.0232 | 0.1094 |
| bass_out_of_key_fraction | 0.0686 | 0.1439 |
| soprano_repetition_rate | 0.0000 | 0.0000 |
| bass_repetition_rate | 0.0000 | 0.0000 |
| soprano_unique_pitches | 7.8198 | 9.7340 |
| bass_unique_pitches | 12.5349 | 13.6686 |
| both_sounding_fraction | 0.9809 | 0.9803 |

Per-episode reward by component. `share` is the component's fraction of the prior's total absolute reward, i.e. how much it dominates the signal.

| Component | Bach | Prior | Bach - prior | share |
|---|---:|---:|---:|---:|
| soprano_key | -0.738 | -3.660 | +2.922 | 1.3% |
| soprano_tonic | 7.256 | 5.712 | +1.544 | 2.0% |
| soprano_repetition | 0.000 | 0.000 | +0.000 | 0.0% |
| soprano_autocorrelation | -3.273 | -3.373 | +0.100 | 1.2% |
| soprano_motif | 16.352 | 16.101 | +0.251 | 5.7% |
| soprano_repeated_motif | 0.000 | 0.000 | +0.000 | 0.0% |
| soprano_interval | 71.115 | 61.862 | +9.253 | 21.8% |
| soprano_leap | 1.047 | 1.250 | -0.203 | 0.6% |
| soprano_extrema | 2.547 | 3.501 | -0.955 | 1.2% |
| soprano_flat | -0.384 | -0.569 | +0.185 | 0.2% |
| soprano_fluctuation | 10.300 | 11.007 | -0.707 | 3.9% |
| soprano_bar_repetition | -2.326 | -3.924 | +1.599 | 1.4% |
| soprano_rhythm | -1.831 | -1.871 | +0.039 | 0.7% |
| soprano_ngram | -5.465 | -0.683 | -4.782 | 0.2% |
| bass_key | -2.570 | -5.708 | +3.138 | 2.0% |
| bass_tonic | 7.797 | 5.285 | +2.512 | 1.9% |
| bass_repetition | 0.000 | 0.000 | +0.000 | 0.0% |
| bass_autocorrelation | -2.583 | -2.397 | -0.186 | 0.8% |
| bass_motif | 22.655 | 21.877 | +0.778 | 7.7% |
| bass_repeated_motif | 0.000 | 0.000 | +0.000 | 0.0% |
| bass_interval | 72.965 | 61.303 | +11.662 | 21.6% |
| bass_leap | 1.017 | 1.483 | -0.465 | 1.7% |
| bass_extrema | 3.384 | 3.977 | -0.593 | 1.4% |
| bass_flat | -0.009 | -0.068 | +0.059 | 0.0% |
| bass_fluctuation | 13.941 | 14.282 | -0.341 | 5.0% |
| bass_bar_repetition | 0.000 | -3.488 | +3.488 | 1.2% |
| bass_rhythm | -1.971 | -1.251 | -0.719 | 0.4% |
| bass_ngram | -0.988 | -0.102 | -0.887 | 0.0% |
| consonance | 26.469 | 24.638 | +1.831 | 8.8% |
| parallel | -0.058 | -3.205 | +3.147 | 1.1% |
| crossing | 0.000 | -0.024 | +0.024 | 0.0% |
| spacing | -9.406 | -8.847 | -0.559 | 3.1% |
| lockstep | -10.367 | -8.342 | -2.024 | 2.9% |
| lead | 0.000 | 0.000 | +0.000 | 0.0% |

Key estimation: 350 pieces, modes {'minor': 155, 'major': 195}; final bass note is the estimated tonic in 270 and the dominant in 33.

## Degenerate patterns

Same prompts, continued by a fixed pattern in the piece's key. Each must score below real Bach (214.9) and the prior (184.8).

| Pattern | Music reward |
|---|---:|
| held tonic drone | -1104.6 |
| tonic/dominant whole notes | -734.9 |
| one bar looped (v2-like) | -1568.6 |
| 3-note ostinato, rhythm jitter (v3-like) | -469.6 |
| soprano neighbour-note oscillation | -894.5 |
| sixteenth-note scale runs | -3307.3 |

## Earlier PPO runs

Saved test episodes (prior vs PPO, paired) re-scored under this reward.

| Run | Policy | Music reward | Note density S / B | Lockstep | Flat-rhythm bars S / B | Bar repeats S / B | Repeated 4-grams S / B |
|---|---|---:|---:|---:|---:|---:|---:|
| runs/ppo_seed42/comparison | Prior | 187.6 | 0.23 / 0.29 | 0.65 | 0.70 / 0.41 | 0.02 / 0.02 | 0.002 / 0.001 |
| runs/ppo_seed42/comparison | PPO | 44.4 | 0.91 / 0.92 | 0.95 | 7.51 / 7.49 | 0.00 / 0.00 | 0.012 / 0.005 |
| runs/ppo_v2_seed42/comparison | Prior | 187.6 | 0.23 / 0.29 | 0.65 | 0.70 / 0.41 | 0.02 / 0.02 | 0.002 / 0.001 |
| runs/ppo_v2_seed42/comparison | PPO | -971.7 | 0.25 / 0.26 | 1.00 | 6.20 / 5.99 | 4.51 / 4.48 | 0.472 / 0.463 |
| runs/ppo_v3_seed42/comparison | Prior | 187.6 | 0.23 / 0.29 | 0.65 | 0.70 / 0.41 | 0.02 / 0.02 | 0.002 / 0.001 |
| runs/ppo_v3_seed42/comparison | PPO | 175.7 | 0.29 / 0.33 | 0.65 | 1.16 / 0.39 | 0.02 / 0.03 | 0.043 / 0.165 |
