# Two-voice PPO on the Bach prior

PPO fine-tuning of the supervised Bach soprano/bass prior with the two-voice reward in
[`polyphonic_reward_table.pdf`](polyphonic_reward_table.pdf), regularized by KL to the
frozen prior (the Sequence Tutor objective, optimized on-policy).

## Files

| File | Role |
|---|---|
| `bach_prior.py`, `train_bach_prior.py` | Supervised prior: model, data loader, MIDI export, trainer |
| `checkpoints/bach_prior_seed42.pt` | Trained prior (epoch 64, validation joint NLL 1.295) |
| `bach_openscore_two_voice.zip` | Dataset (Git-ignored; place it in this directory) |
| `harmony_rewards.py` | Reward: per-voice r^MT + flat + fluct, and harmony terms |
| `bach_env.py` | Prompts, per-piece keys, prior input construction |
| `ppo_harmony.py` | Rollout, GAE, PPO update, critic, paired evaluation |
| `rl_harmony.py` | CLI: `train`, `compare`, `generate` (compare/generate accept PPO and Psi checkpoints) |
| `psi_harmony.py` | Psi learning (Sequence Tutor) with the same reward: episode replay, dueling Psi, `train` |
| `run_psi.pbs` | PBS job for Psi training + final comparison |
| `calibrate_rewards.py` | Reward sanity check: real Bach vs prior samples |
| `test_harmony_rewards.py`, `test_ppo_harmony.py`, `test_psi_harmony.py` | 47 unit tests |
| `render_wav.py` | MIDI → WAV (simple organ synth) for listening |
| `make_plots.py` | Presentation figures (PNG) from the saved runs → `plots/` |
| `run.pbs` | PBS job for training + final comparison |

## Episode

A 16-frame prompt (one 4/4 bar starting on a bar line) from a real Bach segment, then
128 generated frames (8 bars); the reward horizon is 144 frames. The prompt is context
only and never rewarded. Only 4/4 material is used (3,104 / 328 / 318 train / valid /
test prompts) because the reward's bar-based rules assume 16-frame bars. Pitches are
not transposed: the tonic and key rules use the piece's key — tonic from the key
signature, major vs relative minor by Krumhansl–Kessler over the whole piece
(the final bass note agrees in 270/350 pieces; 33 end on the dominant).

## Objective

The policy starts as an exact copy of the prior; a second, frozen copy gives
log p_prior. Per generated frame:

    r_t = r_music_t + c * (log p_prior(a_t) - log pi_old(a_t))

whose expectation is r_music − c·KL(π‖prior). c starts at 1.0 and is adapted every
iteration to hold the per-frame KL near 0.2 nats (`--kl-target`, proportional
controller; `--kl-target 0` keeps c fixed), with c never below 0.1 (`--kl-min`). v1–v3
used a target of 0.4 and a floor of 0.01: in v3, c sat at the floor for iterations
100–300 while the policy drifted, and finished at 0.385 nats/frame, about 36% of the
prior's 1.06-nat entropy. PPO: GAE (γ=0.99, λ=0.95), clip 0.2, 4
epochs of 64-episode minibatches, early stop at approximate KL 0.02, Adam 1e-4
(policy) / 3e-4 (critic), gradient clip 1. (v1–v3 used 16-episode minibatches and
policy lr 1e-5: approximate KL and clip fraction stayed at 0.0000 for all 1,000
iterations, so each update barely moved the policy.) The critic is a separate copy of the prior's
encoder with a linear head predicting normalized returns; it trains alone for the
first 2 iterations. 256 episodes per iteration, 300 iterations (77k episodes; v3 used 64 × 1,000). Every iteration's training diagnostics go to `train_log.jsonl`. Every 25 iterations:
evaluation on 256 fixed validation episodes and a policy snapshot in
`snapshots/iter_XXXX.pt` (usable with `compare`/`generate`).

## Psi learning (`psi_harmony.py`, `qsub run_psi.pbs`)

The off-policy alternative from Sequence Tutor, on the same reward, prompts and
evaluation. Psi(s, a) is trained toward

    log p_prior(a | s) + r / c + γ · logsumexp_a' Psi_target(s', a')

whose fixed point maximizes Σγ^t r_t / c − KL(π‖prior); the policy is softmax(Psi).
c = 1 is fixed (no controller; PPO v4's adaptive c ended at 1.14) and γ = 0.99 so that
bar-level rules count (at the monophonic run's γ = 0.5, a penalty one bar ahead is
weighted 0.5^16). Replay holds 2,048 whole episodes; each update samples 32 and
recomputes all recurrent states from the start, and every generated frame is a TD
sample (Huber loss). 128 new episodes and 32 updates per iteration, 600 iterations:
76,800 episodes, the same as PPO v4.

**Parameterization.** Reading Psi directly from the copied prior's logits (`--parameterization
plain`) failed: at γ = 0.99 the soft state values are ~100 while the logits start at
prior scale, and pulling all 16,900 logits up corrupted their differences, i.e. the
policy (music reward 184 → 91, objective 184 → 32 over 150 iterations). The default
`dueling` form Psi(s, a) = V(s) + log π(a | s) is exact at the soft optimum
(logsumexp_a Psi = V), so the target and fixed point are unchanged; V is a separate
network (PPO's critic architecture, from the prior's encoder) and its target network
gives the bootstrap. V = mean + std · output, with mean/std fixed from the warmup
episodes' discounted returns (66 / 41), which are exact soft values while π = prior.
A 150-iteration check reached music reward 250 at KL 0.19–0.22 per frame.

## Reward: differences from the PDF

Coefficients and the κ table are as in the PDF. Differences:

- Key (in-scale) and motif/repeated-motif rules are kept per voice; the PDF omits them.
- Tonic and key rules use the piece's key, not C. Minor keys accept natural, harmonic
  and melodic minor pitch classes. Interval/rest bonuses keyed to "C or G" use tonic
  and dominant.
- REST after REST continues silence; it is not a repeated note-off.
- Harmony terms apply only when both voices sound.
- **Note-count-neutral scoring** (after the first run, `runs/ppo_seed42`, learned
  sixteenth-note runs because several terms paid per onset or per frame). Each is a
  `RewardConfig` flag, on by default:
  - `autocorrelation_at_end`: once at episode end, lags of 1–3 notes on the onset
    sequence (was: every frame, on per-frame sounding pitch);
  - `motif_per_bar`: once per bar on that bar, complexity bonus capped at 4 distinct
    pitches (was: every frame);
  - `contour_per_bar`: flat/fluct once per bar if the voice had an onset in it
    (was: every onset);
  - `consonance_per_frame`: a consonance earns the same per frame struck or held;
    dissonant attacks keep weight 1 (was: attacks 1, held 0.25);
  - `hold_bonus_frames = 4`: the interval rule's per-frame bonus for holding a note
    (largest on tonic/dominant) is paid only for the first 4 frames (a quarter) of
    each note (was: unlimited, so a held tonic drone scored ~508, twice real Bach).
- Interval rule: a semitone step scores like a whole step (0.08) and a minor third like
  a major third (0.09); upstream gave both 0 (`semitone_bonus`, `minor_third_bonus`).
- **Texture rules** (after the second run, `runs/ppo_v2_seed42`, looped one bar in
  lockstep quarter notes):
  - repeated-motif bonus removed (`repeated_motif_bonus = 0`; upstream +4);
  - bar repetition, per voice: −100 when a bar equals the previous bar or is used more
    than twice in total (notes, rhythm and holds compared);
  - rhythm, per voice at each bar line: −3 if the last 8 gaps between onsets are all
    equal (one note length only; 8% of Bach checks, 83% of the v2 run's);
  - lockstep: beats where both voices attack with the same rhythm; above 65% of beats
    (Bach averages 63%) penalized linearly, −40 per episode at 100%;
  - lead (`lead_weight`, off): −w per bar where the bass has more onsets than the
    soprano. Off because Bach's bass is the busier voice in 52% of bars.
- **Ostinato rules** (after the third run, `runs/ppo_v3_seed42`, the soprano rocked
  between two notes a step apart and the bass looped three notes, D3–E3–A2, in 713 of
  1,000 test episodes, in every key, splitting one quarter note per bar into eighths so
  no bar repeated exactly):
  - pitch n-gram, per voice: −10 at each onset whose last 4 onset pitches already
    occurred twice in the episode (prompt counted as history). Pitches only, so rhythm
    changes do not avoid it; exact pitches, so transposed sequences are free. Real Bach
    pays −6.5 per episode;
  - leap-resolution bonus capped at 2 per voice per episode (`max_leap_bonuses`). The
    loop "resolved" its E3→A2 leap by climbing back to E3 every cycle, which raised the
    bass leap reward from 2 to 22 per episode.

With these switched off (`hold_bonus_frames = 0`, `ngram_penalty = 0`, `max_leap_bonuses = 0`), key C major, and flat/fluct off, `VoiceRules` reproduces
`../monophonic/music_rewards.py` exactly (tested).

## Calibration (`python calibrate_rewards.py`)

Real continuations vs 4 prior samples on 172 non-overlapping 4/4 windows, plus the
first run's 1,000 test episodes re-scored. Full table: `calibration/report.md`.

| | Reward | Lockstep beats |
|---|---:|---:|
| Real Bach | 215 | 0.63 |
| Prior | 185 | 0.64 |
| First run's PPO (sixteenth-note runs) | 44 | 0.95 |
| Second run's PPO (one-bar loop) | −972 | 1.00 |
| Third run's PPO (3–4-note ostinatos) | 176 | 0.65 |
| Held tonic drone | −1,105 | |
| Tonic/dominant whole notes | −735 | |
| One bar looped | −1,569 | |
| 3-note ostinato with rhythm jitter | −470 | |
| Soprano neighbour-note oscillation | −895 | |
| Sixteenth-note scale runs | −3,307 | |

Real Bach beats a prior sample in 70.5% of pairs (75.3% before the ostinato rules,
65% under the original dense reward).

The last four rows are degenerate continuations of the same prompts; each must score
below both Bach and the prior.

## Run

Build the isolated env once with `./setup_env.sh` (conda env `polyphonic`: Python 3.11 + uv, pinned `requirements.txt`), then `conda activate polyphonic`.

```bash
python -m unittest test_harmony_rewards test_ppo_harmony
python calibrate_rewards.py
qsub run.pbs                       # train, then compare on test prompts
python rl_harmony.py compare --checkpoint runs/ppo_v4_seed42/best.pt --output-dir runs/ppo_v4_seed42/comparison
python rl_harmony.py generate --checkpoint runs/ppo_v4_seed42/best.pt --count 10
```

Training resumes from `runs/ppo_v4_seed42/last.pt` automatically. `compare` evaluates
the prior and the PPO policy on the same test prompts with identical random numbers
(1,000 episodes) and writes `report.md`, `comparison.json`, and SOPRANO/BASS MIDI files.
