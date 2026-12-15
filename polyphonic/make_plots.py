"""Presentation figures for the two-voice PPO runs (PNG, one file per figure).

    python make_plots.py                      # all figures into plots/
    python make_plots.py --episodes 0 21      # piano-roll episodes (test-set index)

Reads only saved artifacts: runs/*/history.json (evaluations every 25 iterations),
runs/*/train_log.jsonl (every iteration; v4 onward), runs/*/comparison/ (paired
prior-vs-PPO test episodes) and calibration/calibration.json. A run that is missing
an artifact is skipped in the figures that need it, so this works mid-training.
"""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parent
REST, HOLD = 128, 129
PROMPT_FRAMES, FRAMES_PER_BAR = 16, 16

# One fixed color per run, in the reference palette's categorical order; the newest
# run takes slot 1. The prior and Bach are references, drawn in neutral inks.
RUNS = [  # (folder, label, color, description in the piano roll); bottom-up story order
    ("psi_seed42", "Psi", "#ee7fac", "Psi learning, v4 reward, c = 1, γ = 0.99"),
    ("ppo_v4_seed42", "PPO v4", "#257de0", "n-gram penalty, leap cap, KL 0.2"),
    ("ppo_v3_seed42", "PPO v3", "#f47230", "3–4-note ostinato"),
    ("ppo_v2_seed42", "PPO v2", "#00b894", "one bar looped"),
    ("ppo_seed42", "PPO v1", "#f2a600", "sixteenth-note runs"),
]
PRIOR_COLOR, BACH_COLOR = "#8a8a8a", "#191919"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
POSITIVE, NEGATIVE = "#257de0", "#ec4647"   # diverging poles (blue <-> red)
VOICE_COLORS = {"soprano": "#257de0", "bass": "#f47230"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 11,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "legend.frameon": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


# ----------------------------------------------------------------------------- data

def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def history(folder):
    """Evaluations with an `episodes` axis (runs differ in episodes per iteration)."""
    h = load_json(ROOT / "runs" / folder / "history.json")
    config = load_json(ROOT / "runs" / folder / "config.json")
    if not h or not config:
        return None
    per_iteration = config["config"]["episodes"]
    for e in h:
        e["episodes"] = e["iteration"] * per_iteration
    return h


def train_log(folder):
    path = ROOT / "runs" / folder / "train_log.jsonl"
    if not path.exists():
        return None
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def smooth(values, window):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.concatenate([np.full(window - 1, values[0]), values])
    return np.convolve(padded, kernel, mode="valid")


def available(figure, needs):
    runs = [r for r in RUNS if needs(r[0])]
    if not runs:
        print(f"skip {figure}: no run has the data yet")
    return runs


def save(fig, out, name):
    fig.savefig(out / name, facecolor="white")
    plt.close(fig)
    print("wrote", out / name)


def end_labels(ax, ends):
    """Name each line at its end; labels closer than ~5.5% of the axis are pushed apart.

    Call after the axis limits are final. ends: (x, y, text, color) per line.
    """
    low, high = ax.get_ylim()
    gap, shift = 0.055 * (high - low), 0.015 * np.subtract(*ax.get_xlim()[::-1])
    previous = None
    for x, y, text, color in sorted(ends, key=lambda e: e[1]):
        ax.plot([x], [y], "o", color=color, ms=6, mec="white", mew=1.5, zorder=5)
        label_y = y if previous is None else max(y, previous + gap)
        previous = label_y
        ax.text(x + shift, label_y, text, va="center", color=TEXT, fontsize=10,
                fontweight="bold")


# --------------------------------------------------------------------- figure 1

def fig_training(out, folder="ppo_v4_seed42"):
    """Music reward, KL, KL coefficient and entropy, per iteration, as small multiples."""
    log, evals = train_log(folder), history(folder)
    if not log and not evals:
        print(f"skip training curves: {folder} has no train_log.jsonl or history.json")
        return
    config = load_json(ROOT / "runs" / folder / "config.json")["config"]
    label, color = next((r[1], r[2]) for r in RUNS if r[0] == folder)
    psi = config.get("algorithm") == "psi"
    fig, axes = plt.subplots(4, 1, figsize=(9, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.4, 1, 0.8, 0.8]})
    panels = [("music_reward", "Music reward per episode"),
              ("kl", "KL to prior per frame (nats)"),
              ("td_abs", "Mean |TD error| per frame") if psi else ("kl_coef", "KL coefficient c"),
              ("entropy", "Policy entropy per frame (nats)")]
    for ax, (key, title) in zip(axes, panels):
        if log:
            rows = [r for r in log if r.get(key) is not None]   # no TD error during warmup
            x = [r["iteration"] for r in rows]
            y = [r[key] for r in rows]
            ax.plot(x, y, color=color, alpha=0.25, lw=1)
            ax.plot(x, smooth(y, 10), color=color, label=f"{label} training rollouts (10-iter mean)")
        if evals and key in ("music_reward", "kl"):
            ax.plot([e["iteration"] for e in evals], [e[key] for e in evals], "o", ms=5,
                    color=color, mec="white", mew=1.5, label="validation (256 episodes)")
        ax.set_title(title)
    reference = evals[0] if evals else None
    if reference:
        axes[0].axhline(reference["music_reward"], color=PRIOR_COLOR, ls="--", lw=1.5)
        axes[0].annotate("prior", (0, reference["music_reward"]), xytext=(2, -12),
                         textcoords="offset points", color=TEXT_2, fontsize=10)
        axes[3].axhline(reference["entropy"], color=PRIOR_COLOR, ls="--", lw=1.5)
        axes[3].annotate("prior", (0, reference["entropy"]), xytext=(2, -12),
                         textcoords="offset points", color=TEXT_2, fontsize=10)
    if config.get("kl_target"):
        axes[1].axhline(config["kl_target"], color=TEXT_2, ls=":", lw=1.5)
        axes[1].annotate(f"target {config['kl_target']}", (0, config["kl_target"]), xytext=(2, 5),
                         textcoords="offset points", color=TEXT_2, fontsize=10)
    if config.get("kl_min"):
        axes[2].axhline(config["kl_min"], color=TEXT_2, ls=":", lw=1.5)
        axes[2].annotate(f"floor {config['kl_min']}", (0, config["kl_min"]), xytext=(2, 5),
                         textcoords="offset points", color=TEXT_2, fontsize=10)
    axes[0].legend(loc="lower right", fontsize=9)
    axes[-1].set_xlabel(f"{'Psi' if psi else 'PPO'} iteration ({config['episodes']} new episodes each)")
    title = (f"{label} training: fixed c = {config['c']}, γ = {config['gamma']}, no KL controller"
             if psi else f"{label} training: reward rises while the KL controller holds the "
             "policy near the prior")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    save(fig, out, f"1_training_{label.replace(' ', '_')}.png")


# --------------------------------------------------------------------- figure 2

def fig_diversity(out, bach):
    """Distinct pitches per voice over training, every run, vs Bach and the prior."""
    runs = available("diversity", lambda f: history(f))
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    for ax, voice in zip(axes, ("soprano", "bass")):
        key = f"{voice}_unique_pitches"
        prior, ends = None, []
        for folder, label, color, _ in runs:
            h = history(folder)
            x = np.array([e["episodes"] for e in h]) / 1000
            y = [e[key] for e in h]
            prior = y[0]
            ax.plot(x, y, color=color)
            ends.append((x[-1], y[-1], label, color))
        ax.axhline(prior, color=PRIOR_COLOR, ls="--", lw=1.5)
        ax.annotate("prior", (0, prior), xytext=(2, 5), textcoords="offset points",
                    color=TEXT_2, fontsize=10)
        if bach:
            ax.axhline(bach[key], color=BACH_COLOR, ls=":", lw=1.5)
            ax.annotate("real Bach", (0, bach[key]), xytext=(2, -13),
                        textcoords="offset points", color=TEXT_2, fontsize=10)
        ax.set_title(f"{voice.capitalize()}: distinct pitches per 8-bar episode")
        ax.set_xlabel("Training episodes (thousands)")
        ax.set_xlim(left=0, right=ax.get_xlim()[1] * 1.08)
        end_labels(ax, ends)
    fig.suptitle("Pitch variety during training (validation prompts)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.01, -0.02, "Prior: iteration 0 of each run. Real Bach: the 172 calibration "
             "windows (train/valid), so it is a reference level, not the same prompts.",
             fontsize=9, color=TEXT_2)
    fig.tight_layout()
    save(fig, out, "2_pitch_variety.png")


def fig_kl_runs(out):
    """KL to the prior over training, all runs (validation evaluations)."""
    runs = available("KL across runs", lambda f: history(f))
    if not runs:
        return
    zoomed = [r for r in runs if r[1] != "v1"]
    panels = [(runs, "All runs")] + ([(zoomed, "Without v1 (zoomed)")] if zoomed != runs else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.4), squeeze=False)
    for ax, (subset, title) in zip(axes[0], panels):
        ends = []
        for folder, label, color, _ in subset:
            h = history(folder)
            x = np.array([e["episodes"] for e in h]) / 1000
            y = [e["kl"] for e in h]
            ax.plot(x, y, color=color)
            ends.append((x[-1], y[-1], label, color))
        ax.set_title(title)
        ax.set_xlabel("Training episodes (thousands)")
        ax.set_ylabel("nats per frame")
        ax.set_xlim(left=0, right=ax.get_xlim()[1] * 1.08)
        ax.set_ylim(bottom=0)
        end_labels(ax, ends)
    fig.suptitle("KL to the prior per frame (validation)", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=TEXT)
    fig.tight_layout()
    save(fig, out, "2b_kl_across_runs.png")


# --------------------------------------------------------------------- figure 3

def prompt_tokens_and_bach(prompt_id):
    """Real Bach frames (prompt + continuation) for a test prompt, from the dataset."""
    from bach_env import estimate_keys, load_prompts, read_bach
    archive = ROOT / "bach_openscore_two_voice.zip"
    if not archive.exists():
        return None
    segments = read_bach(archive)
    keys, _ = estimate_keys(segments)
    prompt = next(p for p in load_prompts(None, "test", segments, keys) if p.id == prompt_id)
    return np.vstack([prompt.tokens, prompt.continuation]), prompt.key


def notes_from_tokens(tokens):
    """[T, 2] frames -> per voice list of (start, length, pitch)."""
    voices = []
    for v in range(2):
        notes, start, pitch = [], None, None
        for t, token in enumerate(np.asarray(tokens)[:, v]):
            if token == HOLD:
                continue
            if pitch is not None:
                notes.append((start, t - start, pitch))
            start, pitch = (t, int(token)) if token < 128 else (None, None)
        if pitch is not None:
            notes.append((start, len(tokens) - start, pitch))
        voices.append(notes)
    return voices


def fig_piano_rolls(out, episode, bach_cache):
    rows, base, prompt_id = [], None, None
    for folder, label, color, mode in reversed(RUNS):  # top to bottom: v1 ... v4, Psi
        records = load_json(ROOT / "runs" / folder / "comparison/ppo/sequences.json.gz")
        if not records or episode >= len(records):
            continue
        if prompt_id is None:
            prompt_id = records[episode]["prompt"]
            base = load_json(ROOT / "runs" / folder / "comparison/baseline/sequences.json.gz")
        if records[episode]["prompt"] != prompt_id:
            raise ValueError(f"{folder}: episode {episode} has a different prompt")
        rows.append((label, mode, records[episode]["tokens"]))
    if not rows:
        print("skip piano rolls: no comparison episodes")
        return
    head = [("Prior", "supervised model, no RL", base[episode]["tokens"])] if base else []
    if prompt_id not in bach_cache:
        bach_cache[prompt_id] = prompt_tokens_and_bach(prompt_id)
    real = bach_cache[prompt_id]
    key_name = ""
    if real is not None:
        tokens, key = real
        head.insert(0, ("Real Bach", "the actual continuation", tokens))
        names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        key_name = f", {names[key.tonic]} {key.mode}"
    rows = head + rows
    pitches = [p for _, _, t in rows for voice in notes_from_tokens(t) for _, _, p in voice]
    low, high = min(pitches) - 1, max(pitches) + 1
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.75 * len(rows)), sharex=True)
    for ax, (title, mode, tokens) in zip(np.atleast_1d(axes), rows):
        ax.grid(False)
        ax.axvspan(0, PROMPT_FRAMES, color="#f3f3f3", zorder=0)
        for bar in range(0, len(tokens) + 1, FRAMES_PER_BAR):
            ax.axvline(bar, color=GRID, lw=0.8, zorder=1)
        for voice, notes in zip(("soprano", "bass"), notes_from_tokens(tokens)):
            for start, length, pitch in notes:
                ax.add_patch(Rectangle((start + 0.1, pitch - 0.42), length - 0.2, 0.84,
                                       color=VOICE_COLORS[voice], lw=0, zorder=2))
        ax.set_ylim(low, high)
        ax.set_yticks([p for p in range(low, high + 1) if p % 12 == 0])
        ax.set_yticklabels([f"C{p // 12 - 1}" for p in range(low, high + 1) if p % 12 == 0])
        ax.set_title(f"{title}  ", loc="left")
        ax.set_title(mode, loc="right", fontsize=10, fontweight="normal", color=TEXT_2)
    ax.set_xlim(0, len(rows[0][2]))
    ax.set_xticks(range(0, len(rows[0][2]) + 1, FRAMES_PER_BAR))
    ax.set_xticklabels([str(i) for i in range(len(range(0, len(rows[0][2]) + 1, FRAMES_PER_BAR)))])
    ax.set_xlabel("Bar (shaded: the prompt, given to every model)")
    fig.legend(handles=[Patch(color=VOICE_COLORS["soprano"], label="soprano"),
                        Patch(color=VOICE_COLORS["bass"], label="bass")],
               loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"Same prompt, every model: {prompt_id.split('_s')[0].replace('bach_', '')}"
                 f"{key_name}", x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    save(fig, out, f"3_piano_rolls_episode{episode:03d}.png")


# --------------------------------------------------------------------- figure 4

def fig_calibration(out, calibration):
    """Reward of Bach, the prior, saved PPO episodes and hand-built degenerate patterns."""
    if not calibration:
        print("skip calibration: run calibrate_rewards.py first")
        return
    rows = [("Real Bach", calibration["headline"]["music_reward"]["bach"], BACH_COLOR),
            ("Prior samples", calibration["headline"]["music_reward"]["prior"], PRIOR_COLOR)]
    for folder, label, color, _ in RUNS:
        for path, check in calibration.get("exploit_check", {}).items():
            if Path(path).parts[1] == folder:
                rows.append((f"{label} episodes", check["ppo"]["music_reward"], color))
    for name, value in calibration["synthetic"].items():
        rows.append((name[0].upper() + name[1:], value, "#c4c4c4"))
    prior = rows[1][1]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.7, edgecolor="white",
            linewidth=2)
    ax.axvline(0, color="#bdbdbd", lw=1)
    ax.axvline(prior, color=TEXT_2, ls="--", lw=1.2)
    for yi, (_, value, _) in zip(y, rows):
        ax.annotate(f"{value:,.0f}", (value, yi), xytext=(5 if value >= 0 else -5, 0),
                    textcoords="offset points", ha="left" if value >= 0 else "right",
                    va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Music reward per 8-bar episode (current reward)")
    lo = min(r[1] for r in rows)
    ax.set_xlim(lo * 1.15, max(r[1] for r in rows) * 1.6 + 50)
    ax.set_title("Reward calibration: every degenerate pattern must score below the prior "
                 "(dashed)")
    fig.tight_layout()
    save(fig, out, "4_reward_calibration.png")


# --------------------------------------------------------------------- figure 5

def fig_components(out):
    """PPO minus prior, per reward component, for each run with a comparison."""
    runs = available("reward components", lambda f: load_json(
        ROOT / "runs" / f / "comparison/comparison.json"))
    labels = [r[1] for r in runs]
    pick = ("PPO v4", "Psi") if "Psi" in labels else ("PPO v3", "PPO v4")
    runs = [r for r in runs if r[1] in pick] or runs[:2]
    if not runs:
        return
    reports = {r[1]: load_json(ROOT / "runs" / r[0] / "comparison/comparison.json") for r in runs}
    keys = sorted({k for rep in reports.values() for k in rep["baseline"]
                   if k.startswith("reward_") and not k.endswith("_std")})
    deltas = {label: {k: rep["ppo"].get(k, 0.0) - rep["baseline"].get(k, 0.0) for k in keys}
              for label, rep in reports.items()}
    keys = [k for k in keys if max(abs(d[k]) for d in deltas.values()) >= 0.5]
    keys.sort(key=lambda k: max(deltas.values(), key=lambda d: abs(d[k]))[k])
    fig, axes = plt.subplots(1, len(reports), figsize=(5.5 * len(reports), 0.32 * len(keys) + 1.5),
                             sharey=True, squeeze=False)
    y = np.arange(len(keys))
    for ax, (label, delta) in zip(axes[0], deltas.items()):
        values = [delta[k] for k in keys]
        ax.barh(y, values, color=[POSITIVE if v >= 0 else NEGATIVE for v in values],
                height=0.7, edgecolor="white", linewidth=1)
        ax.axvline(0, color="#bdbdbd", lw=1)
        for yi, v in zip(y, values):
            if abs(v) >= 5:
                ax.annotate(f"{v:+.0f}", (v, yi), xytext=(4 if v >= 0 else -4, 0),
                            textcoords="offset points", ha="left" if v >= 0 else "right",
                            va="center", fontsize=9, color=TEXT)
        ax.grid(axis="y", visible=False)
        total = reports[label]["delta_ppo_minus_baseline"]["music_reward"]
        ax.set_title(f"{label} − prior (total {total:+.0f})")
        ax.set_xlabel("Change in reward per episode")
        span = max(abs(v) for v in values) * 1.3
        ax.set_xlim(-span, span)
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels([k[7:].replace("_", " ") for k in keys], fontsize=9)
    fig.suptitle("Where the reward gain comes from (test prompts, paired with the prior)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    save(fig, out, "5_reward_components.png")


# --------------------------------------------------------------------- figure 6

def fig_ngrams(out, calibration):
    """Share of 4-note pitch patterns used a third time or more."""
    rows = []
    if calibration:
        bach = calibration["headline"]
        if "soprano_ngram_repeat_fraction" in bach:
            rows.append(("Real Bach", BACH_COLOR,
                         [bach[f"{v}_ngram_repeat_fraction"]["bach"] for v in ("soprano", "bass")]))
    prior_done = False
    for folder, label, color, _ in reversed(RUNS):
        report = load_json(ROOT / "runs" / folder / "comparison/comparison.json")
        values = None
        if report and "soprano_ngram_repeat_fraction" in report["ppo"]:
            values = [report["ppo"][f"{v}_ngram_repeat_fraction"] for v in ("soprano", "bass")]
            base = [report["baseline"][f"{v}_ngram_repeat_fraction"] for v in ("soprano", "bass")]
        elif calibration:
            for path, check in calibration.get("exploit_check", {}).items():
                if Path(path).parts[1] == folder and "soprano_ngram_repeat_fraction" in check["ppo"]:
                    values = [check["ppo"][f"{v}_ngram_repeat_fraction"] for v in ("soprano", "bass")]
                    base = [check["baseline"][f"{v}_ngram_repeat_fraction"] for v in ("soprano", "bass")]
        if values is None:
            continue
        if not prior_done:
            rows.append(("Prior", PRIOR_COLOR, base))
            prior_done = True
        rows.append((label, color, values))
    if len(rows) < 2:
        print("skip n-gram figure: no data")
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.8 / len(rows)
    for i, (label, color, values) in enumerate(rows):
        x = np.arange(2) + (i - (len(rows) - 1) / 2) * width
        ax.bar(x, np.array(values) * 100, width=width, color=color, edgecolor="white",
               linewidth=2, label=label)
        for xi, v in zip(x, values):
            ax.annotate(f"{100 * v:.1f}", (xi, 100 * v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=9, color=TEXT)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Soprano", "Bass"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("% of onsets")
    ax.set_title("Onsets repeating a 4-note pitch pattern for the third time or more")
    ax.legend(loc="upper left", ncol=min(len(rows), 3), fontsize=9)
    ax.set_ylim(0, max(max(r[2]) for r in rows) * 100 * 1.35)
    fig.tight_layout()
    save(fig, out, "6_repeated_patterns.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "plots")
    parser.add_argument("--episodes", type=int, nargs="*", default=[0, 21],
                        help="Test-episode indices for piano rolls (samples/ uses 0 and 21)")
    parser.add_argument("--training-runs", nargs="*", default=["ppo_v4_seed42", "psi_seed42"])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    calibration = load_json(ROOT / "calibration/calibration.json")
    bach = ({k: v["bach"] for k, v in calibration["headline"].items()} if calibration else None)
    for folder in args.training_runs:
        fig_training(args.output_dir, folder)
    fig_diversity(args.output_dir, bach)
    fig_kl_runs(args.output_dir)
    cache = {}
    for episode in args.episodes:
        fig_piano_rolls(args.output_dir, episode, cache)
    fig_calibration(args.output_dir, calibration)
    fig_components(args.output_dir)
    fig_ngrams(args.output_dir, calibration)


if __name__ == "__main__":
    main()
