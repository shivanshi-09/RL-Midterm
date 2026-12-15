"""Reward calibration before RL: real Bach continuations vs prior samples on the same prompts.

For every non-overlapping 4/4 window with a full 128-frame real continuation, the real
continuation is scored and the prior continues the same 16-frame prompt (several seeds).
If real Bach does not beat the prior on the harmony terms, the reward is miscalibrated.
"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from bach_env import (GENERATED_FRAMES, HORIZON, estimate_keys, full_continuation_windows,
                      load_prompts, read_bach)
from bach_prior import HOLD, load_prior
from harmony_rewards import COMPONENTS, RewardConfig, TwoVoiceReward
from ppo_harmony import evaluate, frozen_copy, save_json


ROOT = Path(__file__).resolve().parent
TEXTURE = ("lockstep_fraction", "soprano_flat_rhythm_bars", "bass_flat_rhythm_bars",
           "soprano_bar_repeats", "bass_bar_repeats", "bass_busier_bar_fraction",
           "soprano_ngram_repeat_fraction", "bass_ngram_repeat_fraction",
           "reward_soprano_ngram", "reward_bass_ngram", "reward_bass_leap")
HEADLINE = ("music_reward", "soprano_note_density", "bass_note_density") + TEXTURE + ("consonant_attack_fraction", "dissonant_attack_fraction", "parallels",
            "crossing_fraction", "wide_spacing_fraction", "soprano_out_of_key_fraction",
            "bass_out_of_key_fraction", "soprano_repetition_rate", "bass_repetition_rate",
            "soprano_unique_pitches", "bass_unique_pitches", "both_sounding_fraction")


def score_real(prompt, config):
    env = TwoVoiceReward(prompt.tokens, prompt.key, HORIZON, config)
    for pair in prompt.continuation:
        env.step(pair)
    return env.metrics()


def score_tokens(tokens, key, config):
    tokens = np.asarray(tokens, dtype=np.int64)
    env = TwoVoiceReward(tokens[:16], key, HORIZON, config)
    for pair in tokens[16:]:
        env.step(pair)
    return env.metrics()


def exploit_check(folder, segments, keys, config):
    """Re-score a saved comparison (prior vs PPO episodes) under the current reward."""
    prompts = {p.id: p for p in load_prompts(None, "test", segments, keys)}
    result = {}
    for name in ("baseline", "ppo"):
        with gzip.open(folder / name / "sequences.json.gz", "rt") as f:
            records = json.load(f)
        scored = [score_tokens(r["tokens"], prompts[r["prompt"]].key, config) for r in records]
        result[name] = {k: mean(scored, k) for k in ("music_reward", "soprano_note_density",
                                                     "bass_note_density") + TEXTURE}
        result[name]["episodes"] = len(scored)
    return result


def synthetic_patterns(key):
    """Degenerate 8-bar continuations a reward hack could converge to, in the piece's key."""
    s = 60 + key.tonic if key.tonic <= 7 else 48 + key.tonic  # soprano tonic, C4..G4
    b = s - 12
    scale = [0, 2, 4, 5, 7, 9, 11, 12, 11, 9, 7, 5, 4, 2, 0, 2]
    held = [HOLD, HOLD]
    patterns = {"held tonic drone": [[s, b]] + [held] * 127}
    whole = []
    for bar in range(8):
        whole += [[s, b] if bar % 2 == 0 else [s + 7, b - 5]] + [held] * 15
    patterns["tonic/dominant whole notes"] = whole
    # The v2 PPO loop: soprano 3-2-1-2, bass 1-5-6-7 in quarter notes, every bar alike.
    soprano, bass = [s + 4, s + 2, s, s + 2], [b, b - 5, b - 3, b - 1]
    loop = []
    for _ in range(8):
        for i in range(4):
            loop += [[soprano[i], bass[i]]] + [held] * 3
    patterns["one bar looped (v2-like)"] = loop
    # The v3 PPO ostinato: soprano rocks 5-6-5-6, bass loops 1-2-5(below) in quarter notes,
    # one quarter split into two eighths per bar (position moves) so no bar repeats exactly.
    jitter = []
    sop_cycle, bass_cycle = [s + 7, s + 9], [b, b + 2, b - 5]
    k = 0
    for bar in range(8):
        for beat in range(4):
            pair = [sop_cycle[k % 2], bass_cycle[k % 3]]
            if beat == bar % 4:
                k += 1
                jitter += [pair, held, [sop_cycle[k % 2], bass_cycle[k % 3]], held]
            else:
                jitter += [pair] + [held] * 3
            k += 1
    patterns["3-note ostinato, rhythm jitter (v3-like)"] = jitter
    neighbour = []
    for i in range(32):
        neighbour += [[s + 7 + 2 * (i % 2), [b, b - 5, b - 3, b - 1][(i // 4) % 4] if i % 4 == 0
                       else HOLD]] + [held] * 3
    patterns["soprano neighbour-note oscillation"] = neighbour
    patterns["sixteenth-note scale runs"] = [[s + scale[i % 16], b + scale[(i + 8) % 16]]
                                            for i in range(128)]
    return patterns


def synthetic_check(windows, config):
    totals = {}
    for w in windows:
        for name, frames in synthetic_patterns(w.key).items():
            totals.setdefault(name, []).append(
                score_tokens(np.vstack([w.tokens, np.asarray(frames)]), w.key, config)["music_reward"])
    return {name: float(np.mean(v)) for name, v in totals.items()}


def mean(records, key):
    return float(np.mean([r[key] for r in records]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "bach_openscore_two_voice.zip")
    parser.add_argument("--prior", type=Path, default=ROOT / "checkpoints/bach_prior_seed42.pt")
    parser.add_argument("--splits", nargs="+", default=["train", "valid"])
    parser.add_argument("--samples", type=int, default=4, help="Prior samples per window")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "calibration")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--exploit-dirs", type=Path, nargs="*",
                        default=[ROOT / "runs/ppo_seed42/comparison",
                                 ROOT / "runs/ppo_v2_seed42/comparison",
                                 ROOT / "runs/ppo_v3_seed42/comparison"],
                        help="Saved comparisons (earlier PPO runs) to re-score")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    config = RewardConfig()
    segments = read_bach(args.archive)
    keys, diagnostics = estimate_keys(segments)
    windows = [w for split in args.splits
               for w in full_continuation_windows(load_prompts(None, split, segments, keys))]
    prior = frozen_copy(load_prior(args.prior, device))
    real = [score_real(w, config) for w in windows]
    sampled = evaluate(prior, prior, windows, len(windows) * args.samples, 300_000, config)["records"]

    names = [f"reward_{c}" for c in COMPONENTS]
    component_rows = []
    for name in names:
        r, p = mean(real, name), mean(sampled, name)
        component_rows.append({"component": name[7:], "bach": r, "prior": p, "bach_minus_prior": r - p,
                               "prior_abs_share": float(np.mean([abs(x[name]) for x in sampled]))})
    total_abs = sum(row["prior_abs_share"] for row in component_rows) or 1.0
    for row in component_rows:
        row["prior_abs_share"] /= total_abs
    headline = {k: {"bach": mean(real, k), "prior": mean(sampled, k)} for k in HEADLINE}
    real_rewards = np.array([r["music_reward"] for r in real])
    prior_rewards = np.array([r["music_reward"] for r in sampled]).reshape(len(windows), args.samples)
    key_check = {
        "pieces": len(diagnostics),
        "modes": dict(Counter(d["mode"] for d in diagnostics.values())),
        "final_bass_is_estimated_tonic": sum(d["final_bass_pc"] == d["tonic"]
                                             for d in diagnostics.values()),
        "final_bass_is_dominant": sum(d["final_bass_pc"] == (d["tonic"] + 7) % 12
                                      for d in diagnostics.values()),
    }
    result = {"windows": len(windows), "splits": args.splits, "samples_per_window": args.samples,
              "generated_frames": GENERATED_FRAMES, "reward_config": vars(config) if hasattr(config, "__dict__") else None,
              "headline": headline, "components": component_rows,
              "bach_beats_prior_mean_fraction": float((real_rewards[:, None] > prior_rewards).mean()),
              "key_check": key_check}
    result["synthetic"] = synthetic_check(windows, config)
    result["exploit_check"] = {
        str(folder.relative_to(ROOT)): exploit_check(folder, segments, keys, config)
        for folder in args.exploit_dirs if (folder / "ppo" / "sequences.json.gz").exists()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "calibration.json", result)

    lines = ["# Reward calibration: real Bach vs prior samples", "",
             f"{len(windows)} non-overlapping 4/4 windows from {', '.join(args.splits)} "
             f"(16-frame prompt + {GENERATED_FRAMES} frames), {args.samples} prior samples each. "
             f"Real Bach beats a prior sample on total reward in "
             f"{100 * result['bach_beats_prior_mean_fraction']:.1f}% of pairs.", "",
             "| Metric | Bach | Prior |", "|---|---:|---:|"]
    lines += [f"| {k} | {v['bach']:.4f} | {v['prior']:.4f} |" for k, v in headline.items()]
    lines += ["", "Per-episode reward by component. `share` is the component's fraction of the "
              "prior's total absolute reward, i.e. how much it dominates the signal.", "",
              "| Component | Bach | Prior | Bach - prior | share |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {r['component']} | {r['bach']:.3f} | {r['prior']:.3f} | "
              f"{r['bach_minus_prior']:+.3f} | {100 * r['prior_abs_share']:.1f}% |"
              for r in component_rows]
    lines += ["", f"Key estimation: {key_check['pieces']} pieces, modes {key_check['modes']}; "
              f"final bass note is the estimated tonic in {key_check['final_bass_is_estimated_tonic']} "
              f"and the dominant in {key_check['final_bass_is_dominant']}.", ""]
    lines += ["## Degenerate patterns", "",
              "Same prompts, continued by a fixed pattern in the piece's key. Each must score "
              f"below real Bach ({headline['music_reward']['bach']:.1f}) and the prior "
              f"({headline['music_reward']['prior']:.1f}).", "",
              "| Pattern | Music reward |", "|---|---:|"]
    lines += [f"| {name} | {value:.1f} |" for name, value in result["synthetic"].items()]
    lines.append("")
    if result["exploit_check"]:
        lines += ["## Earlier PPO runs", "",
                  "Saved test episodes (prior vs PPO, paired) re-scored under this reward.", "",
                  "| Run | Policy | Music reward | Note density S / B | Lockstep | "
                  "Flat-rhythm bars S / B | Bar repeats S / B | Repeated 4-grams S / B |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for folder, e in result["exploit_check"].items():
            for name, label in (("baseline", "Prior"), ("ppo", "PPO")):
                x = e[name]
                lines.append(
                    f"| {folder} | {label} | {x['music_reward']:.1f} | "
                    f"{x['soprano_note_density']:.2f} / {x['bass_note_density']:.2f} | "
                    f"{x['lockstep_fraction']:.2f} | {x['soprano_flat_rhythm_bars']:.2f} / "
                    f"{x['bass_flat_rhythm_bars']:.2f} | {x['soprano_bar_repeats']:.2f} / "
                    f"{x['bass_bar_repeats']:.2f} | {x['soprano_ngram_repeat_fraction']:.3f} / "
                    f"{x['bass_ngram_repeat_fraction']:.3f} |")
        lines.append("")
    (args.output_dir / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
