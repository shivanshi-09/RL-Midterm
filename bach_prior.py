"""Causal two-voice NoteRNN for the prepared Bach soprano/bass data."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import mido
import numpy as np
import torch
from torch import nn


REST, HOLD, BOS = 128, 129, 130
VOCAB_SIZE = 130
STEPS_PER_QUARTER = 4
ENCODING = {
    "version": 1,
    "corpus": "bach",
    "voices": ["soprano", "bass"],
    "steps_per_quarter": STEPS_PER_QUARTER,
    "rest": REST,
    "hold": HOLD,
    "bos_input_only": BOS,
    "joint_action": "soprano * 130 + bass",
}


@dataclass(frozen=True)
class Segment:
    id: str
    work: str
    tokens: np.ndarray
    sounding: np.ndarray
    meter: np.ndarray


def load_bach(archive_path):
    """Read the official splits directly from the release ZIP."""
    splits = {name: [] for name in ("train", "valid", "test")}
    group_splits = {}
    root = "bach_openscore_two_voice/"
    with ZipFile(archive_path) as archive:
        manifest = archive.read(root + "manifest.jsonl")
        for line in manifest.splitlines():
            row = json.loads(line)
            if row["dataset"] != "bach":
                continue
            split = row["split"]
            if group_splits.setdefault(row["split_group"], split) != split:
                raise ValueError(f"Split leakage for {row['split_group']}")
            payload = archive.read(root + row["path"])
            if sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch for {row['path']}")
            with np.load(BytesIO(payload), allow_pickle=False) as data:
                tokens = data["tokens"].astype(np.int64)
                after = data["sounding_pitch"].astype(np.int64)
                meter = np.column_stack([data[key] for key in (
                    "meter_numerator", "meter_denominator", "bar_position")])
            before = np.vstack([[-1, -1], after[:-1]])
            expected = np.where(tokens == HOLD, before, np.where(tokens == REST, -1, tokens))
            if (np.any(tokens < 0) or np.any(tokens > HOLD)
                    or np.any((tokens == HOLD) & (before < 0))
                    or not np.array_equal(expected, after)):
                raise ValueError(f"Inconsistent voice state for {row['path']}")
            splits[split].append(Segment(row["id"], row["work_group"], tokens, after, meter))
    if not all(splits.values()):
        raise ValueError("Expected Bach train, validation and test segments")
    return splits, sha256(manifest).hexdigest()


def example(segment, start, stop, burn_in=0):
    """Build a window scoring [start, stop), with causal context for every frame."""
    context = max(0, start - burn_in)
    prefix = slice(max(0, context - 1), stop - 1)
    previous = segment.tokens[prefix]
    sounding = segment.sounding[prefix]
    if context == 0:
        previous = np.vstack([[BOS, BOS], previous])
        sounding = np.vstack([[-1, -1], sounding])
    targets = segment.tokens[context:stop]
    mask = np.arange(context, stop) >= start
    return previous, sounding, segment.meter[context:stop], targets, mask


def collate(examples, device):
    length = max(len(item[-1]) for item in examples)
    batch_size = len(examples)
    previous = np.full((batch_size, length, 2), BOS, dtype=np.int64)
    sounding = np.full_like(previous, -1)
    meter = np.zeros((batch_size, length, 3), dtype=np.int64)
    meter[..., :2] = 4
    targets = np.zeros_like(previous)
    mask = np.zeros((batch_size, length), dtype=bool)
    for row, (p, s, m, t, scored) in enumerate(examples):
        stop = len(scored)
        previous[row, :stop] = p
        sounding[row, :stop] = s
        meter[row, :stop] = m
        targets[row, :stop] = t
        mask[row, :stop] = scored
    return tuple(torch.from_numpy(x).to(device) for x in (previous, sounding, meter, targets, mask))


class BachPrior(nn.Module):
    """One categorical distribution per frame over all soprano/bass action pairs."""

    def __init__(self, hidden_size=128, embedding_size=24, dropout=0.15):
        super().__init__()
        self.soprano = nn.Embedding(BOS + 1, embedding_size)
        self.bass = nn.Embedding(BOS + 1, embedding_size)
        self.soprano_pitch = nn.Embedding(129, embedding_size)
        self.bass_pitch = nn.Embedding(129, embedding_size)
        self.lstm = nn.LSTM(4 * embedding_size + 6, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_size, VOCAB_SIZE * VOCAB_SIZE)
        with torch.no_grad():
            self.lstm.bias_ih_l0[hidden_size:2 * hidden_size].fill_(1)
            self.lstm.bias_hh_l0[hidden_size:2 * hidden_size].zero_()
        actions = torch.arange(VOCAB_SIZE * VOCAB_SIZE)
        self.register_buffer("soprano_hold", actions // VOCAB_SIZE == HOLD, persistent=False)
        self.register_buffer("bass_hold", actions % VOCAB_SIZE == HOLD, persistent=False)

    def encode(self, previous, sounding, meter, state=None):
        """Encode previous actions and sounding pitches at the target meter position."""
        numerator, denominator, position = meter.unbind(-1)
        beat_frames = 16 / denominator
        phase = torch.stack((numerator / 12, denominator / 8,
                             position / (numerator * beat_frames),
                             (position % beat_frames) / beat_frames,
                             position == 0, position % beat_frames == 0), dim=-1)
        features = torch.cat((self.soprano(previous[..., 0]), self.bass(previous[..., 1]),
                              self.soprano_pitch(sounding[..., 0] + 1),
                              self.bass_pitch(sounding[..., 1] + 1), phase), dim=-1)
        return self.lstm(features, state)

    def joint_logits(self, hidden, sounding):
        logits = self.projection(self.dropout(hidden))
        illegal = ((sounding[..., 0, None] < 0) & self.soprano_hold
                   | (sounding[..., 1, None] < 0) & self.bass_hold)
        return logits.masked_fill(illegal, -torch.inf)

    def forward(self, previous, sounding, meter, state=None):
        hidden, state = self.encode(previous, sounding, meter, state)
        return self.joint_logits(hidden, sounding), state


def load_prior(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["encoding"] != ENCODING:
        raise ValueError("Checkpoint encoding does not match the Bach prior")
    model = BachPrior(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


@torch.inference_mode()
def continue_segment(model, segment, prompt_frames, stop, seed):
    """Continue a source prompt with a supplied target meter schedule."""
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    previous, sounding, meter, _, _ = example(segment, 0, stop)
    previous, sounding, meter = (
        torch.from_numpy(x).unsqueeze(0).to(device) for x in (previous, sounding, meter))
    hidden, state = model.encode(previous[:, :prompt_frames], sounding[:, :prompt_frames],
                                 meter[:, :prompt_frames])
    last_action = torch.from_numpy(segment.tokens[prompt_frames - 1]).view(1, 1, 2).to(device)
    active = sounding[:, prompt_frames:prompt_frames + 1]
    result = segment.tokens[:stop].copy()
    for step in range(prompt_frames, stop):
        logits, state = model(last_action, active, meter[:, step:step + 1], state)
        joint = torch.multinomial(logits[0].float().softmax(-1), 1, generator=rng)
        last_action = torch.cat((joint // VOCAB_SIZE, joint % VOCAB_SIZE), dim=-1).view(1, 1, 2)
        active = torch.where(last_action == HOLD, active,
                             torch.where(last_action == REST, -1, last_action))
        result[step] = last_action.view(2).cpu().numpy()
    return result


def note_intervals(voice):
    """Decode a standalone voice to (start frame, end frame, pitch) intervals."""
    notes = []
    active = None
    for step, action in enumerate(voice):
        if action == HOLD:
            if active is None:
                raise ValueError(f"HOLD without a sounding note at frame {step}")
            continue
        if active is not None:
            notes.append((start, step, active))
            active = None
        if 0 <= action < REST:
            active, start = int(action), step
        elif action != REST:
            raise ValueError(f"Invalid action {action}")
    if active is not None:
        notes.append((start, len(voice), active))
    return notes


def export_midi(path, tokens, meter, qpm=80):
    """Write named voice tracks and verify their exact timing after reading them back."""
    midi = mido.MidiFile(type=1, ticks_per_beat=480)
    ticks = midi.ticks_per_beat // STEPS_PER_QUARTER
    conductor = midi.add_track("Meter and tempo")
    conductor.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(qpm)))
    signatures = np.flatnonzero(np.r_[True, np.any(meter[1:, :2] != meter[:-1, :2], axis=1)])
    previous_tick = 0
    for step in signatures:
        num, den = map(int, meter[step, :2])
        conductor.append(mido.MetaMessage("time_signature", numerator=num, denominator=den,
                                         time=int(step) * ticks - previous_tick))
        previous_tick = int(step) * ticks
    conductor.append(mido.MetaMessage("end_of_track", time=len(tokens) * ticks - previous_tick))
    expected = {}
    for channel, name in enumerate(("SOPRANO", "BASS")):
        track = midi.add_track(name)
        expected[name] = note_intervals(tokens[:, channel])
        tick = 0
        for start, end, pitch in expected[name]:
            track.append(mido.Message("note_on", note=pitch, velocity=80,
                                      channel=channel, time=start * ticks - tick))
            track.append(mido.Message("note_off", note=pitch, velocity=0,
                                      channel=channel, time=(end - start) * ticks))
            tick = end * ticks
        track.append(mido.MetaMessage("end_of_track", time=len(tokens) * ticks - tick))
    midi.save(path)
    actual = defaultdict(list)
    for channel, track in enumerate(mido.MidiFile(path).tracks[1:]):
        actual[track.name] = []
        tick, active = 0, None
        for message in track:
            tick += message.time
            if message.type not in ("note_on", "note_off"):
                continue
            if message.channel != channel or tick % ticks:
                raise AssertionError("MIDI voice channel or grid changed")
            if message.type == "note_on" and active is None:
                active = (tick // ticks, message.note)
            elif message.type == "note_off" and active and active[1] == message.note:
                actual[track.name].append((active[0], tick // ticks, active[1]))
                active = None
            else:
                raise AssertionError("Overlapping or unmatched MIDI note")
        if active is not None or tick != len(tokens) * ticks:
            raise AssertionError("MIDI voice track ended at the wrong frame")
    if actual != expected:
        raise AssertionError("MIDI notes differ from source tokens")
