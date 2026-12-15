"""Render MIDI files to WAV with a simple organ-like additive synth (numpy + stdlib only).

Usage: python render_wav.py samples/*.mid   ->  writes samples/<name>.wav
"""

import sys
from pathlib import Path
import wave

import mido
import numpy as np


RATE = 44_100
HARMONICS = (1.0, 0.5, 0.25, 0.12)  # soft organ timbre


def notes(path):
    """(start_s, end_s, pitch) for every note in the file, tempo changes respected."""
    result, active, now = [], {}, 0.0
    for message in mido.MidiFile(path):  # iteration yields delta times in seconds
        now += message.time
        if message.type == "note_on" and message.velocity > 0:
            active[(message.channel, message.note)] = now
        elif message.type in ("note_off", "note_on"):
            start = active.pop((message.channel, message.note), None)
            if start is not None:
                result.append((start, now, message.note))
    return result, now


def render(path):
    events, length = notes(path)
    audio = np.zeros(int((length + 0.5) * RATE))
    for start, end, pitch in events:
        n = int((end - start) * RATE)
        t = np.arange(n) / RATE
        freq = 440.0 * 2 ** ((pitch - 69) / 12)
        tone = sum(a * np.sin(2 * np.pi * freq * (k + 1) * t) for k, a in enumerate(HARMONICS))
        attack, release = min(n, int(0.01 * RATE)), min(n, int(0.03 * RATE))
        envelope = np.ones(n)
        envelope[:attack] = np.linspace(0, 1, attack)
        envelope[n - release:] *= np.linspace(1, 0, release)
        i = int(start * RATE)
        audio[i:i + n] += tone * envelope
    audio /= max(np.abs(audio).max(), 1e-9) / 0.8
    output = Path(path).with_suffix(".wav")
    with wave.open(str(output), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((audio * 32767).astype(np.int16).tobytes())
    return output, length


if __name__ == "__main__":
    for name in sys.argv[1:]:
        output, seconds = render(name)
        print(f"{output}  ({seconds:.1f} s)")
