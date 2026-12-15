"""Two-voice music-theory reward from polyphonic_reward_table.pdf, on the Bach token grid.

Per-step reward:  r_t = r_t^(soprano) + r_t^(bass) + r_t^harm
    r_t^(v)  = r^MT(voice v) + r_t^flat + r_t^fluct
    r_t^harm = consonance + parallel perfect intervals + crossing + spacing

r^MT is the Sequence Tutor rule set of ../monophonic/music_rewards.py (key, tonic,
repetition, autocorrelation, motif, repeated motif, interval, leap, extrema), ported
here to arbitrary MIDI pitches and an arbitrary key. With key C major and the new
per-voice terms disabled it reproduces MusicReward exactly (see the tests).

Deliberate choices beyond the PDF (documented in README.md):
- key and motif rules are kept, although the PDF's r^MT list omits them;
- tonic/key rules use the piece's key; minor keys accept natural, harmonic and
  melodic minor pitch classes;
- note-count-neutral scoring (config flags, on by default): autocorrelation once at
  the end on onset pitches; motif, flat and fluct once per bar; consonance has the
  same per-frame weight struck or held (dissonant attacks keep weight 1);
- REST after REST continues silence, it is not a repeated note-off;
- crossing/spacing/parallels need both voices sounding;
- prompt frames are context only and never rewarded.
"""

from collections import Counter
from dataclasses import asdict, dataclass
import math

import numpy as np


REST, HOLD = 128, 129
CONTINUE, NOTE_OFF = 0, 1  # internal per-voice events; an onset of MIDI p is p + 2
VOICES = ("soprano", "bass")
VOICE_COMPONENTS = ("key", "tonic", "repetition", "autocorrelation", "motif",
                    "repeated_motif", "interval", "leap", "extrema", "flat", "fluctuation",
                    "bar_repetition", "rhythm", "ngram")
HARMONY_COMPONENTS = ("consonance", "parallel", "crossing", "spacing", "lockstep", "lead")
COMPONENTS = tuple(f"{v}_{c}" for v in VOICES for c in VOICE_COMPONENTS) + HARMONY_COMPONENTS
# Consonance table kappa(c), c = |p1 - p2| mod 12.
KAPPA = {0: 0.5, 1: -1.5, 2: -1.0, 3: 1.0, 4: 1.0, 5: 0.0,
         6: -1.5, 7: 1.0, 8: 0.8, 9: 0.8, 10: -1.0, 11: -1.5}
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 9, 10, 11)  # natural + harmonic + melodic minor


@dataclass(frozen=True)
class Key:
    tonic: int = 0      # pitch class of the tonic
    mode: str = "major"  # "major" or "minor"

    def __post_init__(self):
        if not 0 <= self.tonic < 12 or self.mode not in ("major", "minor"):
            raise ValueError("Key needs tonic pitch class 0..11 and mode major/minor")

    def degree(self, pitch):
        return (int(pitch) - self.tonic) % 12

    def in_scale(self, pitch):
        return self.degree(pitch) in (MAJOR_SCALE if self.mode == "major" else MINOR_SCALE)


@dataclass(frozen=True)
class RewardConfig:
    steps_per_bar: int = 16
    steps_per_quarter: int = 4
    # r^MT, upstream coefficients (identical to the monophonic RewardConfig).
    key_penalty: float = -1.0
    tonic_bonus: float = 3.0
    repetition_penalty: float = -100.0
    autocorrelation_weight: float = 3.0
    autocorrelation_threshold: float = 0.15
    motif_bonus: float = 3.0
    motif_complexity: float = 0.3
    repeated_motif_bonus: float = 0.0  # upstream 4.0; off: repeating a bar is not rewarded
    interval_scale: float = 5.0
    semitone_bonus: float = 0.08     # upstream 0.0; now equal to a whole step (0.08)
    minor_third_bonus: float = 0.09  # upstream 0.0; now equal to a major third (0.09)
    leap_bonus: float = 5.0
    double_leap_penalty: float = -5.0
    leap_return_wait_beats: int = 6
    extrema_bonus: float = 3.0
    # New per-voice terms.
    contour_window: int = 8          # K onsets
    flat_range: float = 4.0          # R0 semitones
    flat_weight: float = 3.0         # lambda_f
    fluctuation_max: float = 3.0     # sigma_max
    fluctuation_weight: float = 2.0  # lambda_u
    # Between voices.
    consonance_weight: float = 2.0   # lambda_c
    held_weight: float = 0.25        # w_t when both notes are merely held
    parallel_penalty: float = -5.0
    crossing_penalty: float = -3.0
    spacing_penalty: float = -1.0
    max_spacing: int = 24
    # Note-count-neutral scoring (1 = on, the default; 0 = original dense behaviour).
    # Each dense term paid more for more onsets, which PPO exploited with runs of
    # sixteenth notes (runs/ppo_seed42).
    autocorrelation_at_end: int = 1  # once at episode end, on the onset-pitch sequence
    motif_per_bar: int = 1           # once per bar at the bar line, on that bar
    motif_distinct_cap: int = 4      # per-bar mode: complexity bonus counts <= 4 pitches
    contour_per_bar: int = 1         # flat/fluct once per bar, if the voice had an onset
    consonance_per_frame: int = 1    # consonance same weight attacked or held; only
                                     # dissonant attacks keep weight 1
    hold_bonus_frames: int = 4       # interval hold bonus only while a note is at most
                                     # this many frames long (4 = quarter note); 0 = unlimited
    # Texture rules added after the v2 run (one-bar loops in lockstep quarter notes).
    bar_repeat_penalty: float = -100.0  # per voice: a bar equal to the previous bar, or
    max_bar_uses: int = 2               # used more than max_bar_uses times in total
    rhythm_window: int = 8              # per voice, at bar lines: last 8 inter-onset gaps
    rhythm_penalty: float = -3.0        # all equal (one note length only)
    lockstep_weight: float = 40.0       # whole-episode penalty at 100% lockstep beats,
    lockstep_cap: float = 0.65          # linear above this rate (Bach averages ~0.63)
    lead_weight: float = 0.0            # per bar where the bass has more onsets than the
                                        # soprano (off: Bach's bass is the busier voice)
    # Rules added after the v3 run (3-4-note ostinatos with rhythm jitter, e.g. a bass
    # D-E-A loop that collected the leap-resolution bonus every cycle).
    ngram_length: int = 4               # per voice: pitch pattern of the last 4 onsets,
    ngram_free_uses: int = 2            # used this many times already in the episode
    ngram_penalty: float = -10.0        # -> penalty at each further use (0 = off)
    max_leap_bonuses: int = 2           # per voice per episode (0 = unlimited)

    def __post_init__(self):
        if self.steps_per_bar != 16 or self.steps_per_quarter != 4:
            raise ValueError("Reward timing assumes 4/4 on a sixteenth-note grid")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Reward coefficients must be finite numbers")
        if self.hold_bonus_frames < 0:
            raise ValueError("hold_bonus_frames cannot be negative")
        if self.ngram_length < 2 or self.ngram_free_uses < 1 or self.max_leap_bonuses < 0:
            raise ValueError("Invalid ngram_length, ngram_free_uses or max_leap_bonuses")
        if self.max_bar_uses < 1 or self.rhythm_window < 2 or not 0 <= self.lockstep_cap < 1:
            raise ValueError("Invalid max_bar_uses, rhythm_window or lockstep_cap")
        if self.leap_return_wait_beats < 0 or self.contour_window < 2:
            raise ValueError("Invalid leap wait or contour window")
        if self.flat_range <= 0 or self.fluctuation_max <= 0:
            raise ValueError("flat_range and fluctuation_max must be positive")
        for flag in ("autocorrelation_at_end", "motif_per_bar", "contour_per_bar",
                     "consonance_per_frame"):
            if getattr(self, flag) not in (0, 1):
                raise ValueError(f"{flag} must be 0 or 1")


def autocorrelations(sounding, steps_per_quarter=4):
    """Upstream covariance/variance estimate, masking pairs involving silence."""
    result = []
    x = np.asarray(sounding, dtype=np.float64)
    voiced = x[x >= 0]
    mean = voiced.mean() if len(voiced) else 0.0
    variance = voiced.var() if len(voiced) else 0.0
    for lag in (steps_per_quarter, 2 * steps_per_quarter, 3 * steps_per_quarter):
        if len(x) <= lag:
            result.append(0.0)
            continue
        valid = (x[lag:] >= 0) & (x[:-lag] >= 0)
        if not valid.any():
            result.append(0.0)
        elif variance < 1e-12:
            result.append(float(valid.sum()) / len(x))
        else:
            cov = ((x[lag:][valid] - mean) * (x[:-lag][valid] - mean)).sum()
            result.append(float(np.clip(cov / len(x) / variance, -1, 1)))
    return result


def onset_pitch(event):
    return int(event) - 2 if event >= 2 else None


def voice_event(token, active):
    """Bach token (pitch / REST / HOLD) -> internal event, given the sounding pitch."""
    token = int(token)
    if token == HOLD:
        if active is None:
            raise ValueError("HOLD without a sounding note")
        return CONTINUE
    if token == REST:
        return NOTE_OFF if active is not None else CONTINUE
    if 0 <= token < 128:
        return token + 2
    raise ValueError(f"Invalid token {token}")


class VoiceRules:
    """r^MT + flat + fluct for one voice. State belongs to one episode."""

    def __init__(self, horizon, primer, config=None, key=Key()):
        self.config = config or RewardConfig()
        self.key = key
        if horizon < self.config.steps_per_bar or horizon % self.config.steps_per_bar:
            raise ValueError("Horizon must be a positive whole number of bars")
        if not primer or len(primer) >= horizon:
            raise ValueError("Primer must leave at least one generated event")
        self.horizon = horizon
        self.tokens, self.notes, self.sounding = [], [], []
        self.active = None
        self.note_frames = 0  # length so far of the sounding note, in frames
        self.onset_frames = []  # frame index of every onset
        self.bar_repeats = self.flat_rhythm_bars = 0
        self.direction, self.leapt_from = 0, None
        self.since_leap = self.leaps = self.resolved = 0
        self.repeated_count = self.motif_count = self.repeated_motif_count = 0
        self.primer_length = len(primer)
        self.ngrams = Counter()  # pitch n-gram -> uses in this episode (prompt included)
        self.ngram_checks = self.ngram_repeats = 0
        self.totals = dict.fromkeys(VOICE_COMPONENTS, 0.0)
        for event in primer:
            self._append(int(event))
            self._count_ngram()
        self.notes_at_bar = len(self.notes)  # onsets before the current bar started

    def _append(self, event):
        if not 0 <= event < 130:
            raise ValueError("Internal event must be 0..129")
        self.tokens.append(event)
        if event >= 2:
            self.active = onset_pitch(event)
            self.notes.append(self.active)
            self.onset_frames.append(len(self.tokens) - 1)
            self.note_frames = 1
        elif event == NOTE_OFF:
            self.active = None
            self.note_frames = 0
        elif self.active is not None:
            self.note_frames += 1
        self.sounding.append(-1 if self.active is None else self.active)

    def _count_ngram(self):
        """Count the pitch n-gram ending at the newest onset; return its earlier uses."""
        n = self.config.ngram_length
        if not self.tokens or self.tokens[-1] < 2 or len(self.notes) < n:
            return None
        gram = tuple(self.notes[-n:])
        uses = self.ngrams[gram]
        self.ngrams[gram] += 1
        return uses

    def _repeating(self, action):
        if action == CONTINUE:
            return False
        count, separated = 0, False
        for event in reversed(self.tokens):
            if event == action:
                count += 1
            elif event in (CONTINUE, NOTE_OFF):
                separated = True
            else:
                break
        return count > (1 if action == NOTE_OFF else 6 if separated else 4)

    def _interval(self, event, previous, active_before):
        degree = self.key.degree
        if event == CONTINUE:
            if active_before is None:
                return 0.0
            cap = self.config.hold_bonus_frames
            if cap and self.note_frames + 1 > cap:  # this frame would exceed the cap
                return 0.0
            return 0.3 if degree(active_before) in (0, 7) else 0.075
        if event == NOTE_OFF:
            if active_before is None:
                return 0.0
            return 0.15 if degree(active_before) in (0, 7) else 0.05
        if previous is None:
            return 0.0
        interval = abs(onset_pitch(event) - previous)
        if interval > 12:
            return -1.0
        if interval == 11:
            return -0.3
        if interval == 7 and degree(previous) in (0, 7):
            return 0.1
        if interval == 4 and degree(previous) in (0, 4):
            return 0.15
        c = self.config
        return {1: c.semitone_bonus, 2: 0.08, 3: c.minor_third_bonus, 4: 0.09, 5: 0.07,
                7: 0.02, 9: 0.05}.get(interval, 0.0)

    def _leap(self, event, previous):
        c = self.config
        if event < 2 or previous is None:
            self.since_leap += 1
            return 0.0
        current = onset_pitch(event)
        delta = current - previous
        reward = 0.0
        if abs(delta) >= 7:
            self.leaps += 1
            direction = 1 if delta > 0 else -1
            if self.direction:
                if direction != self.direction:
                    if self.since_leap > c.leap_return_wait_beats * c.steps_per_quarter:
                        reward = self._resolution_bonus()
                    self.direction, self.leapt_from = 0, None
                else:
                    reward = c.double_leap_penalty
            else:
                self.direction, self.leapt_from = direction, previous
            self.since_leap = 0
        else:
            self.since_leap += 1
            if self.direction and self.direction * (current - self.leapt_from) <= 0:
                reward = self._resolution_bonus()
                self.direction, self.leapt_from = 0, None
        return reward

    def _resolution_bonus(self):
        cap = self.config.max_leap_bonuses
        paid = not cap or self.resolved < cap
        self.resolved += 1
        return self.config.leap_bonus if paid else 0.0

    def step(self, event):
        if len(self.tokens) >= self.horizon:
            raise ValueError("Episode already terminated")
        event = int(event)
        if not 0 <= event < 130:
            raise ValueError("Internal event must be 0..129")
        c, t = self.config, len(self.tokens)
        r = dict.fromkeys(VOICE_COMPONENTS, 0.0)
        previous = self.notes[-1] if self.notes else None
        active_before = self.active
        onset = onset_pitch(event)
        if onset is not None and not self.key.in_scale(onset):
            r["key"] = c.key_penalty
        final_bar = self.horizon - c.steps_per_bar
        if t in (0, final_bar):
            if onset is not None and self.key.degree(onset) == 0:
                r["tonic"] = c.tonic_bonus
        elif t > final_bar and active_before is not None and self.key.degree(active_before) == 0:
            if event == CONTINUE or (event == NOTE_OFF and t > final_bar + 1):
                r["tonic"] = c.tonic_bonus
        if self._repeating(event):
            r["repetition"] = c.repetition_penalty
            self.repeated_count += 1
        r["interval"] = c.interval_scale * self._interval(event, previous, active_before)
        r["leap"] = self._leap(event, previous)
        self._append(event)
        uses = self._count_ngram()
        if uses is not None:
            # Pitches only, so rhythm changes do not dodge it; exact pitches, so
            # transposed sequences are not penalized.
            self.ngram_checks += 1
            if uses >= c.ngram_free_uses:
                self.ngram_repeats += 1
                r["ngram"] = c.ngram_penalty
        final = len(self.tokens) == self.horizon
        bar_line = len(self.tokens) % c.steps_per_bar == 0
        if not c.autocorrelation_at_end:
            correlations = autocorrelations(self.sounding, c.steps_per_quarter)
        elif final:
            # Lags of 1, 2, 3 notes on the onset sequence: sustained notes are not
            # "correlated", and the penalty is paid once instead of every frame.
            correlations = autocorrelations(self.notes, 1)
        else:
            correlations = []
        r["autocorrelation"] = -c.autocorrelation_weight * sum(
            abs(x) for x in correlations if abs(x) > c.autocorrelation_threshold)
        if len(self.tokens) >= c.steps_per_bar and (bar_line or not c.motif_per_bar):
            motif = self.tokens[-c.steps_per_bar:]
            distinct = len({x for x in motif if x >= 2})
            if distinct >= 3:
                counted = min(distinct, c.motif_distinct_cap) if c.motif_per_bar else distinct
                self.motif_count += 1
                r["motif"] = c.motif_bonus + c.motif_complexity * (counted - 3)
                before = self.tokens[:-c.steps_per_bar]
                if c.repeated_motif_bonus and any(before[i:i + c.steps_per_bar] == motif
                       for i in range(len(before) - c.steps_per_bar + 1)):
                    self.repeated_motif_count += 1
                    r["repeated_motif"] = c.repeated_motif_bonus + counted - 3
        if c.contour_per_bar:
            score_contour = bar_line and len(self.notes) > self.notes_at_bar
        else:
            score_contour = onset is not None
        if score_contour and len(self.notes) >= c.contour_window:
            window = np.asarray(self.notes[-c.contour_window:], dtype=np.float64)
            spread = window.max() - window.min()
            r["flat"] = -c.flat_weight * max(0.0, (c.flat_range - spread) / c.flat_range)
            sigma = float(np.diff(window).std())
            r["fluctuation"] = c.fluctuation_weight * min(sigma, c.fluctuation_max) / c.fluctuation_max
        if bar_line and len(self.tokens) - self.primer_length >= c.steps_per_bar:
            r["bar_repetition"] = self._bar_repetition()
            if (c.rhythm_penalty and len(self.notes) > self.notes_at_bar
                    and len(self.onset_frames) > c.rhythm_window):
                gaps = np.diff(self.onset_frames[-(c.rhythm_window + 1):])
                if len(set(gaps.tolist())) == 1:
                    r["rhythm"] = c.rhythm_penalty
                    self.flat_rhythm_bars += 1
        if bar_line:
            self.notes_at_bar = len(self.notes)
        if final and self.notes:
            r["extrema"] = c.extrema_bonus * (
                int(self.notes.count(max(self.notes)) == 1) +
                int(self.notes.count(min(self.notes)) == 1))
        if not all(math.isfinite(x) for x in r.values()):
            raise FloatingPointError("Nonfinite musical reward")
        for name in VOICE_COMPONENTS:
            self.totals[name] += r[name]
        return float(sum(r.values())), r

    def _bar_repetition(self):
        """Bar just completed vs earlier bar-aligned bars (events and sounding pitch)."""
        c, n = self.config, self.config.steps_per_bar
        if not c.bar_repeat_penalty:
            return 0.0
        end = len(self.tokens)
        bar = (self.tokens[end - n:], self.sounding[end - n:])
        earlier = [(self.tokens[i:i + n], self.sounding[i:i + n]) for i in range(end % n, end - n, n)]
        if (earlier and earlier[-1] == bar) or sum(b == bar for b in earlier) >= c.max_bar_uses:
            self.bar_repeats += 1
            return c.bar_repeat_penalty
        return 0.0

    def metrics(self):
        notes = self.notes
        count = max(len(notes), 1)
        generated = max(len(self.tokens) - self.primer_length, 1)
        result = {
            "note_density": len(notes) / len(self.tokens),
            "silence_fraction": sum(x < 0 for x in self.sounding) / len(self.sounding),
            "repetition_rate": self.repeated_count / generated,
            "out_of_key_fraction": sum(not self.key.in_scale(x) for x in notes) / count,
            "pitch_range": float(max(notes) - min(notes)) if notes else 0.0,
            "unique_pitches": float(len(set(notes))),
            "motif_fraction": self.motif_count / generated,
            "repeated_motif_fraction": self.repeated_motif_count / generated,
            "leaps": float(self.leaps), "resolved_leaps": float(self.resolved),
            "bar_repeats": float(self.bar_repeats),
            "flat_rhythm_bars": float(self.flat_rhythm_bars),
            "ngram_repeat_fraction": self.ngram_repeats / max(self.ngram_checks, 1),
        }
        result.update({f"reward_{k}": v for k, v in self.totals.items()})
        return result


class TwoVoiceReward:
    """Episode state for soprano + bass. step(pair) returns the reward of one new frame."""

    def __init__(self, prompt, key=Key(), horizon=144, config=None):
        self.config = config or RewardConfig()
        prompt = np.asarray(prompt, dtype=np.int64)
        if prompt.ndim != 2 or prompt.shape[1] != 2 or not 1 <= len(prompt) < horizon:
            raise ValueError("Prompt must be [P, 2] with 1 <= P < horizon")
        self.key, self.horizon = key, horizon
        self.tokens = []
        self.harmony_totals = dict.fromkeys(HARMONY_COMPONENTS, 0.0)
        self.counts = dict.fromkeys(("frames", "both_sounding", "attacks_both", "consonant_attacks",
                                     "dissonant_attacks", "parallels", "crossings", "wide",
                                     "beats_both", "lockstep_beats", "bass_busier_bars"), 0)
        self.onsets = []  # generated frames: (soprano onset, bass onset)
        active = [None, None]
        events = [[], []]
        self.previous_attack = None
        for pair in prompt:
            for v in range(2):
                event = voice_event(pair[v], active[v])
                events[v].append(event)
                if event >= 2:
                    active[v] = onset_pitch(event)
                elif event == NOTE_OFF:
                    active[v] = None
            self.tokens.append([int(pair[0]), int(pair[1])])
            if any(0 <= int(x) < 128 for x in pair):
                self.previous_attack = tuple(active) if None not in active else None
        self.prompt_length = len(prompt)
        self.voices = [VoiceRules(horizon, events[v], self.config, key) for v in range(2)]

    @property
    def done(self):
        return len(self.tokens) >= self.horizon

    def legal_hold(self):
        """Whether HOLD is legal in each voice for the next frame."""
        return [v.active is not None for v in self.voices]

    def _harmony(self, pair):
        c, r = self.config, dict.fromkeys(HARMONY_COMPONENTS, 0.0)
        p1, p2 = self.voices[0].active, self.voices[1].active
        attack = any(0 <= x < 128 for x in pair)
        self.counts["frames"] += 1
        if p1 is None or p2 is None:
            if attack:
                self.previous_attack = None
            return r
        self.counts["both_sounding"] += 1
        weight = 1.0 if attack else c.held_weight
        interval = abs(p1 - p2) % 12
        kappa = KAPPA[interval]
        if c.consonance_per_frame and kappa > 0:
            # A consonance is worth the same per frame whether struck or held.
            r["consonance"] = c.consonance_weight * c.held_weight * kappa
        else:
            r["consonance"] = c.consonance_weight * weight * kappa
        if p2 > p1:
            r["crossing"] = c.crossing_penalty * weight
            self.counts["crossings"] += 1
        if abs(p1 - p2) > c.max_spacing:
            r["spacing"] = c.spacing_penalty * weight
            self.counts["wide"] += 1
        if attack:
            self.counts["attacks_both"] += 1
            self.counts["consonant_attacks"] += kappa > 0
            self.counts["dissonant_attacks"] += kappa < 0
            if self.previous_attack is not None:
                q1, q2 = self.previous_attack
                before = abs(q1 - q2) % 12
                if (p1 - q1) * (p2 - q2) > 0 and interval == before and interval in (0, 7):
                    r["parallel"] = c.parallel_penalty
                    self.counts["parallels"] += 1
            self.previous_attack = (p1, p2)
        return r

    def _texture(self, pair):
        """Lockstep rhythm (per beat, scored at bar lines) and the optional lead rule."""
        c = self.config
        r = {"lockstep": 0.0, "lead": 0.0}
        self.onsets.append([0 <= x < 128 for x in pair])
        generated = len(self.onsets)
        beat = c.steps_per_quarter
        if generated % beat == 0:
            soprano, bass = zip(*self.onsets[-beat:])
            if any(soprano) and any(bass):
                self.counts["beats_both"] += 1
                self.counts["lockstep_beats"] += soprano == bass
        if generated % c.steps_per_bar == 0:
            bars = (self.horizon - self.prompt_length) // c.steps_per_bar
            if c.lockstep_weight and self.counts["beats_both"]:
                rate = self.counts["lockstep_beats"] / self.counts["beats_both"]
                excess = max(0.0, rate - c.lockstep_cap) / (1 - c.lockstep_cap)
                r["lockstep"] = -c.lockstep_weight * excess / bars
            soprano, bass = (sum(x) for x in zip(*self.onsets[-c.steps_per_bar:]))
            if bass > soprano:
                self.counts["bass_busier_bars"] += 1
                r["lead"] = -c.lead_weight
        return r

    def step(self, pair):
        if self.done:
            raise ValueError("Episode already terminated")
        pair = [int(pair[0]), int(pair[1])]
        components = {}
        for name, voice, token in zip(VOICES, self.voices, pair):
            _, parts = voice.step(voice_event(token, voice.active))
            components.update({f"{name}_{k}": v for k, v in parts.items()})
        self.tokens.append(pair)
        parts = self._harmony(pair)
        parts.update(self._texture(pair))
        for k, v in parts.items():
            self.harmony_totals[k] += v
        components.update(parts)
        return float(sum(components.values())), components

    def metrics(self):
        result = {}
        for name, voice in zip(VOICES, self.voices):
            for k, v in voice.metrics().items():
                result[f"reward_{name}_{k[7:]}" if k.startswith("reward_") else f"{name}_{k}"] = v
        result.update({f"reward_{k}": v for k, v in self.harmony_totals.items()})
        totals = [v for name, voice in zip(VOICES, self.voices) for v in voice.totals.values()]
        result["music_reward"] = float(sum(totals) + sum(self.harmony_totals.values()))
        frames, attacks = max(self.counts["frames"], 1), max(self.counts["attacks_both"], 1)
        result.update({
            "both_sounding_fraction": self.counts["both_sounding"] / frames,
            "consonant_attack_fraction": self.counts["consonant_attacks"] / attacks,
            "dissonant_attack_fraction": self.counts["dissonant_attacks"] / attacks,
            "parallels": float(self.counts["parallels"]),
            "crossing_fraction": self.counts["crossings"] / frames,
            "wide_spacing_fraction": self.counts["wide"] / frames,
            "lockstep_fraction": self.counts["lockstep_beats"] / max(self.counts["beats_both"], 1),
            "bass_busier_bar_fraction": self.counts["bass_busier_bars"] / max(
                len(self.onsets) // self.config.steps_per_bar, 1),
        })
        return result


def reward_metadata(config):
    return {"version": 1, "config": asdict(config), "kappa": KAPPA,
            "minor_scale": MINOR_SCALE, "source": "polyphonic_reward_table.pdf",
            "upstream_revision": "c15687ebd1c1cc12658cd468c737d3c24c02b918",
            "adaptations": ["key and motif rules kept per voice",
                            "tonic/key rules use the piece's key; minor = natural+harmonic+melodic",
                            "autocorrelation once at episode end on onset pitches",
                            "motif/flat/fluct once per bar; motif complexity capped at 4",
                            "consonance per frame; dissonant attacks weighted 1",
                            "interval hold bonus only for the first 4 frames (a quarter) of a note",
                            "repeated motif bonus removed; per-voice bar repetition -100",
                            "interval: semitone = whole step (0.08), minor 3rd = major 3rd (0.09)",
                            "rhythm: -3 per bar when the last 8 inter-onset gaps are equal",
                            "lockstep beats above 65% penalized (40 at 100%)",
                            "pitch 4-gram used a 3rd+ time: -10 per onset, per voice",
                            "leap-resolution bonus capped at 2 per voice per episode",
                            "REST after REST continues silence",
                            "harmony terms need both voices sounding",
                            "prompt frames are context only"]}
