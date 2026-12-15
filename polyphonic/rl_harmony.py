"""Train, compare, or sample two-voice PPO on the Bach soprano/bass prior."""

import argparse
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from bach_env import (GENERATED_FRAMES, HORIZON, PROMPT_FRAMES, estimate_keys, load_prompts,
                      meter_array, read_bach)
from bach_prior import ENCODING, export_midi
from harmony_rewards import RewardConfig, reward_metadata
from ppo_harmony import (Critic, RunningStats, adapt_kl_coef, evaluate, frozen_copy, gae,
                         load_bach_prior, ppo_update, rollout, save_json)


ROOT = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = ROOT / "bach_openscore_two_voice.zip"
DEFAULT_PRIOR = ROOT / "checkpoints/bach_prior_seed42.pt"


def setup(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", 0)  # first visible GPU (PBS sets CUDA_VISIBLE_DEVICES)
    if device.type == "cuda" and args.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    return device


def load_data(archive):
    segments = read_bach(archive)
    keys, diagnostics = estimate_keys(segments)
    return segments, keys, diagnostics


def save_checkpoint(path, policy, critic, prior, policy_optimizer, critic_optimizer, stats,
                    config, metadata, iteration, frames, history, best, rng, kl_coef):
    payload = {"kl_coef": kl_coef, "format_version": 1, "algorithm": "ppo", "encoding": ENCODING,
               "model_config": config["model_config"],
               "model_state": policy.state_dict(), "critic_state": critic.state_dict(),
               "prior_state": prior.state_dict(),
               "policy_optimizer": policy_optimizer.state_dict(),
               "critic_optimizer": critic_optimizer.state_dict(),
               "return_stats": stats.state_dict(), "config": config, "metadata": metadata,
               "iteration": iteration, "frames": frames, "history": history,
               "best_objective": best, "numpy_rng": json.dumps(rng.bit_generator.state),
               "torch_rng": torch.get_rng_state()}
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def train(args):
    device = setup(args)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    resume = args.resume or (output / "last.pt" if (output / "last.pt").exists() else None)
    if resume is None:
        prior, source = load_bach_prior(args.prior, device)
        config = {"iterations": args.iterations, "episodes": args.episodes,
                  "epochs": args.epochs, "minibatch_episodes": args.minibatch_episodes,
                  "clip": args.clip, "target_kl": args.target_kl, "gamma": args.gamma,
                  "lam": args.lam, "c": args.c, "kl_target": args.kl_target,
                  "kl_rate": args.kl_rate, "kl_min": args.kl_min, "policy_lr": args.policy_lr,
                  "critic_lr": args.critic_lr, "max_grad_norm": args.max_grad_norm,
                  "entropy_coef": args.entropy_coef, "critic_warmup": args.critic_warmup,
                  "eval_every": args.eval_every, "eval_count": args.eval_count,
                  "eval_seed": 100_000, "seed": args.seed, "model_config": source["model_config"],
                  "prompt_frames": PROMPT_FRAMES, "generated_frames": GENERATED_FRAMES,
                  "reward": asdict(RewardConfig(**json.loads(args.reward_config.read_text()))
                                   if args.reward_config else RewardConfig())}
        metadata = {"prior_path": str(args.prior.resolve()), "prior_epoch": int(source.get("epoch", -1)),
                    "archive": str(args.archive.resolve()), "device": str(device),
                    "torch_version": str(torch.__version__),
                    "reward": reward_metadata(RewardConfig(**config["reward"]))}
        prior = frozen_copy(prior)
        policy = frozen_copy(prior).requires_grad_(True)
        critic = Critic.from_prior(prior, config["model_config"])
        stats = RunningStats()
        iteration, frames, history, best = 0, 0, [], -math.inf
        rng = np.random.default_rng(args.seed)
        kl_coef = config["c"]
        saved = None
    else:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved.get("algorithm") != "ppo" or saved["encoding"] != ENCODING:
            raise ValueError("Resume requires a PPO checkpoint for the Bach encoding")
        config, metadata = saved["config"], saved["metadata"]
        config["iterations"] = args.iterations  # only the budget may change on resume
        from bach_prior import BachPrior
        prior = BachPrior(**config["model_config"]).to(device)
        prior.load_state_dict(saved["prior_state"])
        prior = frozen_copy(prior)
        policy = BachPrior(**config["model_config"]).to(device)
        policy.load_state_dict(saved["model_state"])
        critic = Critic(**config["model_config"]).to(device)
        critic.load_state_dict(saved["critic_state"])
        stats = RunningStats()
        stats.load_state_dict(saved["return_stats"])
        iteration, frames = saved["iteration"], saved["frames"]
        history, best = saved["history"], saved["best_objective"]
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        kl_coef = saved.get("kl_coef", config["c"])
    policy.eval()  # dropout off: rollout and update probabilities must agree
    critic.train()
    rewards = RewardConfig(**config["reward"])
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=config["policy_lr"])
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config["critic_lr"])
    if saved is not None:
        policy_optimizer.load_state_dict(saved["policy_optimizer"])
        critic_optimizer.load_state_dict(saved["critic_optimizer"])
    segments, keys, _ = load_data(args.archive)
    train_prompts = load_prompts(None, "train", segments, keys)
    valid_prompts = load_prompts(None, "valid", segments, keys)
    save_json(output / "config.json", {"config": config, "metadata": metadata,
                                       "train_prompts": len(train_prompts),
                                       "valid_prompts": len(valid_prompts)})
    start = time.monotonic()

    def checkpoint(name):
        save_checkpoint(output / name, policy, critic, prior, policy_optimizer, critic_optimizer,
                        stats, config, metadata, iteration, frames, history, best, rng, kl_coef)

    def snapshot():
        """Policy-only checkpoint per evaluation, for listening to intermediate policies."""
        folder = output / "snapshots"
        folder.mkdir(exist_ok=True)
        path = folder / f"iter_{iteration:04d}.pt"
        torch.save({"format_version": 1, "algorithm": "ppo", "encoding": ENCODING,
                    "model_config": config["model_config"], "model_state": policy.state_dict(),
                    "config": config, "prior_path": metadata["prior_path"],
                    "iteration": iteration, "frames": frames, "kl_coef": kl_coef}, path)

    def assess(diagnostic):
        nonlocal best
        result = evaluate(policy, prior, valid_prompts, config["eval_count"], config["eval_seed"],
                          rewards, config["c"])
        summary = result["summary"]
        history.append({"iteration": iteration, "frames": frames, "kl_coef": kl_coef,
                        "elapsed_seconds": time.monotonic() - start, **summary,
                        "training": diagnostic})
        improved = summary["objective"] > best
        if improved:
            best = summary["objective"]
            checkpoint("best.pt")
        checkpoint("last.pt")
        snapshot()
        save_json(output / "history.json", history)
        print(json.dumps({"eval": True, "iteration": iteration, "frames": frames,
                          "music_reward": round(summary["music_reward"], 3),
                          "objective": round(summary["objective"], 3),
                          "kl": round(summary["kl"], 4), "kl_coef": round(kl_coef, 4),
                          "note_density": round((summary["soprano_note_density"]
                                                 + summary["bass_note_density"]) / 2, 3),
                          "best": improved}), flush=True)

    print(f"PPO on {device}; prior={metadata['prior_path']}; "
          f"{len(train_prompts)} train / {len(valid_prompts)} valid prompts", flush=True)
    diagnostic = {}
    try:
        if not history:
            assess({})
        while iteration < config["iterations"]:
            policy.eval()
            chosen = [train_prompts[i] for i in rng.integers(len(train_prompts), size=config["episodes"])]
            uniforms = rng.random((config["episodes"], GENERATED_FRAMES))
            out, envs = rollout(policy, prior, chosen, uniforms, rewards, critic, stats=stats)
            kl_reward = kl_coef * (out["log_prior"] - out["log_policy"])
            total = out["music"] + kl_reward
            advantages, returns = gae(total, out["values"], config["gamma"], config["lam"])
            stats.update(returns.cpu().numpy())
            batch = {"tokens": out["tokens"], "log_policy": out["log_policy"],
                     "advantages": advantages, "returns": returns}
            update = ppo_update(policy, critic, policy_optimizer, critic_optimizer, batch, stats,
                                config, rng, train_policy=iteration >= config["critic_warmup"])
            iteration += 1
            frames += config["episodes"] * GENERATED_FRAMES
            music = np.mean([env.metrics()["music_reward"] for env in envs])
            rollout_kl = float(out["kl"].mean())
            diagnostic = {"music_reward": float(music), "kl": rollout_kl, "kl_coef": kl_coef,
                          "entropy": float(out["entropy"].mean()),
                          "return_mean": float(returns.mean()), **update}
            line = json.dumps({"iteration": iteration, "frames": frames, **diagnostic,
                               "elapsed_s": round(time.monotonic() - start, 1)})
            with open(output / "train_log.jsonl", "a") as f:  # every iteration, for plots
                f.write(line + "\n")
            print(json.dumps({"iteration": iteration, "frames": frames,
                              **{k: round(v, 4) if isinstance(v, float) else v
                                 for k, v in diagnostic.items()},
                              "elapsed_s": round(time.monotonic() - start, 1)}), flush=True)
            kl_coef = adapt_kl_coef(kl_coef, rollout_kl, config["kl_target"], config["kl_rate"],
                                    low=config.get("kl_min", 0.01))
            if iteration % config["eval_every"] == 0 or iteration == config["iterations"]:
                assess(diagnostic)
        save_json(output / "status.json", {"status": "complete", "iteration": iteration,
                                          "frames": frames, "best_objective": best})
    except (Exception, KeyboardInterrupt) as error:
        checkpoint("interrupted.pt")
        save_json(output / "failure.json", {"iteration": iteration, "frames": frames,
                                           "error": repr(error), "last_training": diagnostic})
        raise


def load_policy(path, device):
    from bach_prior import BachPrior
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["encoding"] != ENCODING:
        raise ValueError("Checkpoint encoding does not match the Bach prior")
    policy = BachPrior(**saved["model_config"]).to(device)
    policy.load_state_dict(saved["model_state"])
    reference = BachPrior(**saved["model_config"]).to(device)
    if "prior_state" in saved:
        reference.load_state_dict(saved["prior_state"])
    elif "prior_path" in saved:  # per-evaluation snapshot
        prior = torch.load(saved["prior_path"], map_location="cpu", weights_only=True)
        reference.load_state_dict(prior["model_state"])
    else:  # the supervised prior itself
        reference.load_state_dict(saved["model_state"])
    return frozen_copy(policy), frozen_copy(reference), saved


def export(records, destination, count):
    destination.mkdir(parents=True, exist_ok=True)
    with gzip.open(destination / "sequences.json.gz", "wt") as f:
        json.dump(records, f)
    for i, record in enumerate(records[:count]):
        tokens = np.asarray(record["tokens"], dtype=np.int64)
        export_midi(destination / f"episode_{i:03d}.mid", tokens, meter_array(len(tokens)))


def compare(args):
    device = setup(args)
    policy, prior, saved = load_policy(args.checkpoint, device)
    if saved.get("algorithm") not in ("ppo", "psi"):
        raise ValueError("Comparison requires a PPO or Psi checkpoint")
    config = saved["config"]
    rewards = RewardConfig(**config["reward"])
    output = args.output_dir
    if (output / "comparison.json").exists():
        raise ValueError("Comparison already exists; choose a new output directory")
    segments, keys, _ = load_data(args.archive)
    prompts = load_prompts(None, args.split, segments, keys)
    common = {"count": args.count, "seed_start": args.seed_start, "config": rewards,
              "c": config["c"], "temperature": args.temperature}
    baseline = evaluate(prior, prior, prompts, **common)
    tuned = evaluate(policy, prior, prompts, **common)
    # Tuned episodes go to OUTPUT_DIR/ppo/ for either algorithm (make_plots reads that path).
    report = {"algorithm": saved["algorithm"],
              "checkpoint": str(args.checkpoint.resolve()), "iteration": saved["iteration"],
              "frames": saved["frames"], "split": args.split, "count": args.count,
              "seed_start": args.seed_start, "temperature": args.temperature, "c": config["c"],
              "baseline": baseline["summary"], "ppo": tuned["summary"],
              "delta_ppo_minus_baseline": {k: tuned["summary"][k] - baseline["summary"][k]
                                           for k in baseline["summary"]},
              "paired_standard_errors": {}}
    for key in ("music_reward", "objective", "kl", "entropy"):
        diffs = np.array([b[key] - a[key] for a, b in zip(baseline["records"], tuned["records"])])
        report["paired_standard_errors"][key] = float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
    export(baseline["records"], output / "baseline", args.num_samples)
    export(tuned["records"], output / "ppo", args.num_samples)
    save_json(output / "comparison.json", report)
    write_report(report, output)
    print(json.dumps({k: report[k] for k in ("iteration", "baseline", "ppo")}, indent=2))


def write_report(report, output):
    labels = [("music_reward", "Music reward per episode"), ("objective", "Reward - c * KL"),
              ("kl", "KL to prior per frame"), ("entropy", "Entropy per frame"),
              ("prior_log_probability", "Prior log probability per frame"),
              ("consonant_attack_fraction", "Consonant attacks"),
              ("dissonant_attack_fraction", "Dissonant attacks"), ("parallels", "Parallel 5ths/8ves"),
              ("crossing_fraction", "Voice crossing frames"),
              ("wide_spacing_fraction", "Spacing > 2 octaves frames"),
              ("soprano_out_of_key_fraction", "Soprano out of key"),
              ("bass_out_of_key_fraction", "Bass out of key"),
              ("soprano_unique_pitches", "Soprano distinct pitches"),
              ("bass_unique_pitches", "Bass distinct pitches"),
              ("soprano_repetition_rate", "Soprano repetition rate"),
              ("bass_repetition_rate", "Bass repetition rate"),
              ("soprano_ngram_repeat_fraction", "Soprano repeated pitch 4-grams"),
              ("bass_ngram_repeat_fraction", "Bass repeated pitch 4-grams"),
              ("duplicate_episode_rate", "Duplicate episodes")]
    name = {"ppo": "PPO", "psi": "Psi learning"}[report.get("algorithm", "ppo")]
    rows = [f"# Two-voice {name} vs Bach prior", "",
            f"{report['count']} paired episodes on {report['split']} prompts, temperature "
            f"{report['temperature']}. Checkpoint: iteration {report['iteration']} "
            f"({report['frames']:,} generated frames).", "",
            f"| Metric | Prior | {name} | Difference |", "|---|---:|---:|---:|"]
    for key, label in labels:
        rows.append(f"| {label} | {report['baseline'][key]:.4f} | {report['ppo'][key]:.4f} | "
                    f"{report['delta_ppo_minus_baseline'][key]:+.4f} |")
    rows += ["", "Reward components (per episode):", "",
             f"| Component | Prior | {name} |", "|---|---:|---:|"]
    for key in sorted(k for k in report["baseline"] if "reward_" in k):
        rows.append(f"| {key} | {report['baseline'][key]:.3f} | {report['ppo'][key]:.3f} |")
    (output / "report.md").write_text("\n".join(rows) + "\n")


def generate(args):
    device = setup(args)
    policy, prior, saved = load_policy(args.checkpoint, device)
    rewards = RewardConfig(**saved["config"]["reward"]) if "config" in saved else RewardConfig()
    segments, keys, _ = load_data(args.archive)
    prompts = load_prompts(None, args.split, segments, keys)
    result = evaluate(policy, prior, prompts, args.count, args.seed_start, rewards,
                      temperature=args.temperature)
    export(result["records"], args.output_dir, args.count)
    save_json(args.output_dir / "summary.json", result["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "compare", "generate"):
        p = commands.add_parser(name)
        p.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
        p.add_argument("--device", default="auto")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--gpu-memory-fraction", type=float,
                       help="Cap this process's share of GPU memory, e.g. 0.05")
        if name == "train":
            p.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
            p.add_argument("--output-dir", type=Path, default=ROOT / "runs/ppo_v4_seed42")
            p.add_argument("--resume", type=Path, help="Defaults to OUTPUT_DIR/last.pt if present")
            p.add_argument("--iterations", type=int, default=300)
            p.add_argument("--episodes", type=int, default=256)
            p.add_argument("--epochs", type=int, default=4)
            p.add_argument("--minibatch-episodes", type=int, default=64)
            p.add_argument("--clip", type=float, default=0.2)
            p.add_argument("--target-kl", type=float, default=0.02)
            p.add_argument("--gamma", type=float, default=0.99)
            p.add_argument("--lam", type=float, default=0.95)
            p.add_argument("--c", type=float, default=1.0,
                           help="Initial KL coefficient; also the fixed c of the selection "
                                "objective reward - c * KL")
            p.add_argument("--kl-target", type=float, default=0.2,
                           help="Per-frame KL to the prior that the adaptive coefficient "
                                "holds; 0 keeps c fixed")
            p.add_argument("--kl-rate", type=float, default=0.1)
            p.add_argument("--kl-min", type=float, default=0.1,
                           help="Floor of the adaptive KL coefficient (v3 used 0.01 and "
                                "collapsed to it early)")
            p.add_argument("--policy-lr", type=float, default=1e-4)
            p.add_argument("--critic-lr", type=float, default=3e-4)
            p.add_argument("--max-grad-norm", type=float, default=1.0)
            p.add_argument("--entropy-coef", type=float, default=0.0)
            p.add_argument("--critic-warmup", type=int, default=2,
                           help="Initial iterations that train only the critic")
            p.add_argument("--eval-every", type=int, default=25, help="Iterations")
            p.add_argument("--eval-count", type=int, default=256)
            p.add_argument("--reward-config", type=Path, help="JSON overriding RewardConfig fields")
        else:
            p.add_argument("--checkpoint", type=Path, required=name == "compare",
                           default=None if name == "compare" else DEFAULT_PRIOR)
            p.add_argument("--output-dir", type=Path, default=ROOT / f"generated/{name}")
            p.add_argument("--split", default="test")
            p.add_argument("--count", type=int, default=1000 if name == "compare" else 10)
            p.add_argument("--seed-start", type=int, default=200_000)
            p.add_argument("--temperature", type=float, default=1.0)
            if name == "compare":
                p.add_argument("--num-samples", type=int, default=20)
    args = parser.parse_args()
    {"train": train, "compare": compare, "generate": generate}[args.command](args)


if __name__ == "__main__":
    main()
