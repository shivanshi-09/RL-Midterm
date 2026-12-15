"""Bach prompts, per-piece keys, and BachPrior input construction for RL episodes.

An episode continues a 16-frame (one 4/4 bar) prompt from a real Bach segment for 128
generated frames, so the reward horizon is 144 frames = 9 bars. Generated frames use
4/4 with bar position continuing from the prompt (which starts on a bar line).
"""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import torch

from bach_prior import BOS, HOLD, REST
from harmony_rewards import Key


ARCHIVE_ROOT = "bach_openscore_two_voice/"
PROMPT_FRAMES = 16
GENERATED_FRAMES = 128
HORIZON = PROMPT_FRAMES + GENERATED_FRAMES
STEPS_PER_BAR = 16
# Krumhansl-Kessler key profiles.
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass(frozen=True)
class Prompt:
    id: str            # "<segment id>@<start frame>"
    source: str        # source piece id
    split: str
    key: Key
    tokens: np.ndarray        # [PROMPT_FRAMES, 2]; an initial HOLD is materialized as an attack
    continuation: np.ndarray  # real Bach frames after the prompt in 4/4, up to GENERATED_FRAMES


def read_bach(archive_path):
    """All Bach segments with key signatures, verified against the manifest checksums."""
    segments = []
    with ZipFile(archive_path) as archive:
        for line in archive.read(ARCHIVE_ROOT + "manifest.jsonl").splitlines():
            row = json.loads(line)
            if row["dataset"] != "bach":
                continue
            payload = archive.read(ARCHIVE_ROOT + row["path"])
            if sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch for {row['path']}")
            with np.load(BytesIO(payload), allow_pickle=False) as data:
                segments.append({
                    "id": row["id"], "source": row["source_id"], "split": row["split"],
                    "start": row["start"],
                    "tokens": data["tokens"].astype(np.int64),
                    "sounding": data["sounding_pitch"].astype(np.int64),
                    "meter": np.column_stack([data[k].astype(np.int64) for k in (
                        "meter_numerator", "meter_denominator", "bar_position")]),
                    "key_fifths": int(data["key_fifths"][0]),
                })
    if not segments:
        raise ValueError("No Bach segments in archive")
    return segments


def estimate_keys(segments):
    """Per source piece: tonic from the key signature, mode by Krumhansl-Kessler.

    Only the two keys the signature allows (major and its relative minor) compete,
    scored on a duration-weighted pitch-class histogram of both voices of the piece.
    Returns {source: Key} and per-piece diagnostics (including a final-bass check).
    """
    histograms = defaultdict(lambda: np.zeros(12))
    signatures, last = {}, {}
    for s in segments:
        if s["key_fifths"] == 99:
            raise ValueError(f"Missing key signature for {s['id']}")
        if signatures.setdefault(s["source"], s["key_fifths"]) != s["key_fifths"]:
            raise ValueError(f"Inconsistent key signature in {s['source']}")
        voiced = s["sounding"][s["sounding"] >= 0]
        histograms[s["source"]] += np.bincount(voiced % 12, minlength=12)
        start = s["start"][0] / s["start"][1]
        if s["source"] not in last or start > last[s["source"]][0]:
            bass = s["sounding"][:, 1]
            last[s["source"]] = (start, int(bass[bass >= 0][-1]) if (bass >= 0).any() else None)
    keys, diagnostics = {}, {}
    for source, histogram in histograms.items():
        major = (7 * signatures[source]) % 12
        minor = (major + 9) % 12
        scores = {"major": float(np.corrcoef(histogram, np.roll(MAJOR_PROFILE, major))[0, 1]),
                  "minor": float(np.corrcoef(histogram, np.roll(MINOR_PROFILE, minor))[0, 1])}
        mode = max(scores, key=scores.get)
        keys[source] = Key(major if mode == "major" else minor, mode)
        final_bass = last[source][1]
        diagnostics[source] = {"key_fifths": signatures[source], "mode": mode, "scores": scores,
                               "tonic": keys[source].tonic,
                               "final_bass_pc": None if final_bass is None else final_bass % 12}
    return keys, diagnostics


def _prompt_at(segment, start, key):
    """A prompt at a bar line, or None if the bar is not complete 4/4."""
    meter = segment["meter"]
    stop = start + PROMPT_FRAMES
    if stop > len(meter):
        return None
    expected = np.arange(PROMPT_FRAMES)
    window = meter[start:stop]
    if not ((window[:, 0] == 4).all() and (window[:, 1] == 4).all()
            and (window[:, 2] == expected).all()):
        return None
    tokens = segment["tokens"][start:stop].copy()
    for v in range(2):
        if tokens[0, v] == HOLD:  # standalone prompt: restart the sustained note
            tokens[0, v] = segment["sounding"][start, v]
    length = 0
    while (length < GENERATED_FRAMES and stop + length < len(meter)
           and tuple(meter[stop + length, :2]) == (4, 4)
           and meter[stop + length, 2] == (PROMPT_FRAMES + length) % STEPS_PER_BAR):
        length += 1
    return Prompt(f"{segment['id']}@{start}", segment["source"], segment["split"], key,
                  tokens, segment["tokens"][stop:stop + length].copy())


def load_prompts(archive_path, split, segments=None, keys=None):
    """Every bar-aligned 4/4 prompt in a split, in a deterministic order."""
    segments = segments or read_bach(archive_path)
    if keys is None:
        keys, _ = estimate_keys(segments)
    prompts = []
    for segment in sorted(segments, key=lambda s: s["id"]):
        if segment["split"] != split:
            continue
        for start in np.flatnonzero(segment["meter"][:, 2] == 0):
            prompt = _prompt_at(segment, int(start), keys[segment["source"]])
            if prompt is not None:
                prompts.append(prompt)
    if not prompts:
        raise ValueError(f"No 4/4 prompts in split {split}")
    return prompts


def full_continuation_windows(prompts):
    """Non-overlapping prompts whose real continuation covers all generated frames."""
    chosen, taken = [], defaultdict(int)
    for prompt in prompts:
        segment, start = prompt.id.rsplit("@", 1)
        start = int(start)
        if len(prompt.continuation) == GENERATED_FRAMES and start >= taken[segment]:
            chosen.append(prompt)
            taken[segment] = start + HORIZON
    return chosen


def sounding_after(tokens):
    """[B, T, 2] actions -> sounding pitch after each action (-1 silence)."""
    result = torch.empty_like(tokens)
    current = torch.full_like(tokens[:, 0], -1)
    for t in range(tokens.shape[1]):
        action = tokens[:, t]
        current = torch.where(action == HOLD, current, torch.where(action == REST, -1, action))
        result[:, t] = current
    return result


def meter_frames(batch, start, stop, device):
    """4/4 meter features for frames [start, stop): numerator, denominator, bar position."""
    position = torch.arange(start, stop, device=device) % STEPS_PER_BAR
    meter = torch.stack((torch.full_like(position, 4), torch.full_like(position, 4), position), -1)
    return meter.unsqueeze(0).expand(batch, -1, -1)


def model_inputs(tokens):
    """Teacher-forced BachPrior inputs predicting every action in tokens [B, T, 2].

    Position t sees the previous action, the sounding state before action t, and the
    meter of frame t, exactly as during training (bach_prior.example with context 0).
    """
    batch, length, _ = tokens.shape
    previous = torch.cat((torch.full_like(tokens[:, :1], BOS), tokens[:, :-1]), 1)
    sounding = sounding_after(tokens)
    before = torch.cat((torch.full_like(sounding[:, :1], -1), sounding[:, :-1]), 1)
    return previous, before, meter_frames(batch, 0, length, tokens.device)


def meter_array(length):
    """numpy meter [T, 3] for MIDI export of an episode."""
    position = np.arange(length) % STEPS_PER_BAR
    return np.column_stack((np.full(length, 4), np.full(length, 4), position))
