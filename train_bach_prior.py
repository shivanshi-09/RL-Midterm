"""Train and evaluate the supervised Bach soprano/bass prior."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from bach_prior import (ENCODING, REST, VOCAB_SIZE, BachPrior, collate, continue_segment,
                        example, export_midi, load_bach, load_prior, note_intervals)


ROOT = Path(__file__).resolve().parent


def batches(segments, batch_size, rng=None):
    if rng is None:
        rows = [(s, 0, len(s.tokens)) for s in sorted(segments, key=lambda s: len(s.tokens))]
    else:
        rows = []
        for segment in segments:
            length = len(segment.tokens)
            # Shift chunk boundaries each epoch while scoring every target once.
            cuts = [0, *range(int(rng.integers(1, 65)), length, 64), length]
            rows.extend((segment, start, stop) for start, stop in zip(cuts, cuts[1:]))
        rng.shuffle(rows)
    for start in range(0, len(rows), batch_size):
        yield [example(s, a, b, burn_in=16) for s, a, b in rows[start:start + batch_size]]


def run_epoch(model, segments, batch_size, device, optimizer=None, rng=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(5, dtype=torch.float64, device=device)
    with torch.set_grad_enabled(training):
        for examples in batches(segments, batch_size, rng):
            previous, sounding, meter, targets, scored = collate(examples, device)
            true_pair = targets[scored]
            joint = true_pair[:, 0] * VOCAB_SIZE + true_pair[:, 1]
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hidden, _ = model.encode(previous, sounding, meter)
                logits = model.joint_logits(hidden[scored], sounding[scored])
                losses = F.cross_entropy(logits, joint, reduction="none")
                loss = losses.mean()
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                attack = (true_pair < REST).any(dim=-1)
                totals[0] += joint.numel()
                totals[1] += losses.sum()
                totals[2] += attack.sum()
                totals[3] += losses[attack].sum()
                totals[4] += (logits.argmax(dim=-1) == joint).sum()
    frames, nll, attacks, attack_nll, correct = totals.tolist()
    if not np.isfinite(nll):
        raise FloatingPointError("Nonfinite joint negative log likelihood")
    return {"frames": int(frames), "joint_nll": nll / frames,
            "attack_frames": int(attacks), "attack_joint_nll": attack_nll / attacks,
            "joint_accuracy": correct / frames}


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_samples(model, segments, output, seed, count):
    if count == 0:
        return []
    samples = output / "samples"
    samples.mkdir()
    rng = np.random.default_rng(seed)
    works = set()
    records = []
    for index in rng.permutation(len(segments)):
        segment = segments[index]
        if len(segment.tokens) < 64 or segment.work in works:
            continue
        works.add(segment.work)
        sample_seed = seed + len(records)
        stop = min(len(segment.tokens), 80)
        prompt = 16
        tokens = continue_segment(model, segment, prompt, stop, sample_seed)
        prefix = f"{len(records) + 1:02d}"
        files = {"generated": f"{prefix}_generated.mid", "reference": f"{prefix}_reference.mid"}
        export_midi(samples / files["generated"], tokens, segment.meter[:stop])
        export_midi(samples / files["reference"], segment.tokens[:stop], segment.meter[:stop])
        active = np.zeros(tokens.shape, dtype=bool)
        for voice in range(2):
            for start, end, _ in note_intervals(tokens[:, voice]):
                active[start:end, voice] = True
        records.append({"segment": segment.id, "seed": sample_seed, "prompt_frames": prompt,
                        "generated_frames": stop - prompt, "midi": files,
                        "frames_both_active": int(active[prompt:].all(axis=1).sum()),
                        "tokens": tokens.tolist()})
        if len(records) == count:
            break
    save_json(samples / "samples.json", records)
    return records


def train(args):
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_num_threads(min(torch.get_num_threads(), 8))

    splits, manifest_hash = load_bach(args.archive)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    model_config = {"hidden_size": args.hidden_size, "embedding_size": 24, "dropout": 0.15}
    config = vars(args) | {"archive": str(args.archive), "output_dir": str(output),
                           "device": str(device), "context_frames": 16, "target_chunk_frames": 64,
                           "manifest_sha256": manifest_hash, "model_config": model_config}
    save_json(output / "config.json", config)
    model = BachPrior(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = []
    best, best_epoch = None, 0
    checkpoint_path = output / "best.pt"
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, splits["train"], args.batch_size, device, optimizer, rng)
        valid = run_epoch(model, splits["valid"], args.batch_size, device)
        history.append({"epoch": epoch, "train": train_metrics, "valid": valid})
        if best is None or valid["joint_nll"] < best["joint_nll"]:
            best, best_epoch = valid, epoch
            temp = checkpoint_path.with_suffix(".tmp")
            torch.save({"format_version": 1, "algorithm": "supervised_ce", "encoding": ENCODING,
                        "model_config": model_config, "model_state": model.state_dict(),
                        "manifest_sha256": manifest_hash, "epoch": epoch, "seed": args.seed,
                        "validation": best}, temp)
            temp.replace(checkpoint_path)
        save_json(output / "history.json", history)
        print(f"Epoch {epoch:2d} | train {train_metrics['joint_nll']:.4f} | "
              f"valid {valid['joint_nll']:.4f} | best {best_epoch:2d} | "
              f"{time.monotonic() - started:.1f}s", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    prior = load_prior(checkpoint_path, device)
    test = run_epoch(prior, splits["test"], args.batch_size, device)
    samples = write_samples(prior, splits["test"], output, args.seed + 100_000, args.samples)
    report = {"best_epoch": best_epoch, "epochs_run": len(history), "validation": best,
              "test": test, "midi_sample_pairs": len(samples),
              "segments": {split: len(data) for split, data in splits.items()},
              "elapsed_seconds": time.monotonic() - started}
    save_json(output / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path,
                        default=ROOT / "bach_openscore/bach_openscore_two_voice.zip")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/bach_prior_seed42")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=14)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--samples", type=int, default=6)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.hidden_size) < 1:
        parser.error("epochs, patience, batch size and hidden size must be positive")
    if args.samples < 0 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("samples must be nonnegative and learning rate must be finite and positive")
    train(args)


if __name__ == "__main__":
    main()
