"""Checks for the two-voice reward: the r^MT port, new per-voice terms, harmony terms."""

from dataclasses import replace
import importlib.util
from pathlib import Path
import random
import unittest

import numpy as np

from harmony_rewards import (HOLD, KAPPA, REST, Key, RewardConfig, TwoVoiceReward, VoiceRules,
                             voice_event)


MONOPHONIC = Path(__file__).resolve().parent.parent / "monophonic" / "music_rewards.py"
DENSE = dict(autocorrelation_at_end=0, motif_per_bar=0, contour_per_bar=0,
             consonance_per_frame=0, hold_bonus_frames=0, repeated_motif_bonus=4.0,
             bar_repeat_penalty=0.0, rhythm_penalty=0.0, lockstep_weight=0.0,
             semitone_bonus=0.0, minor_third_bonus=0.0,
             ngram_penalty=0.0, max_leap_bonuses=0)  # original per-frame/per-onset behaviour
NO_NEW_TERMS = RewardConfig(flat_weight=0.0, fluctuation_weight=0.0, **DENSE)


def load_monophonic():
    spec = importlib.util.spec_from_file_location("mono_music_rewards", MONOPHONIC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def melody_to_internal(token):
    """Monophonic event ID (0 continue, 1 off, 2..37 = MIDI 48..83) -> internal event."""
    return token + 48 if token >= 2 else token


def random_melody(rng, length=127):
    tokens = []
    for _ in range(length):
        roll = rng.random()
        tokens.append(0 if roll < 0.5 else 1 if roll < 0.55 else rng.randrange(2, 38))
    return tokens


def two_voice(prompt, frames, key=Key(), config=None, horizon=32):
    env = TwoVoiceReward(prompt, key, horizon, config)
    return env, [env.step(f) for f in frames]


class VoicePortTests(unittest.TestCase):
    def test_matches_monophonic_music_reward_in_c_major(self):
        mono = load_monophonic()
        rng = random.Random(0)
        for _ in range(40):
            melody = random_melody(rng)
            old = mono.MusicReward(128, mono.RewardConfig(), primer=(14,))
            new = VoiceRules(128, [melody_to_internal(14)], NO_NEW_TERMS, Key(0, "major"))
            for token in melody:
                old_total, old_parts = old.step(token)
                new_total, new_parts = new.step(melody_to_internal(token))
                self.assertAlmostEqual(old_total, new_total, places=9)
                for name, value in old_parts.items():
                    self.assertAlmostEqual(value, new_parts[name], places=9, msg=name)

    def test_transposition_invariance(self):
        rng = random.Random(1)
        for shift, mode in ((7, "major"), (9, "minor"), (2, "minor")):
            melody = random_melody(rng)
            base_key = Key(0, mode)
            shifted_key = Key(shift, mode)
            base = VoiceRules(128, [62], RewardConfig(), base_key)
            moved = VoiceRules(128, [62 + shift], RewardConfig(), shifted_key)
            dense_base = VoiceRules(128, [62], RewardConfig(**DENSE), base_key)
            dense_moved = VoiceRules(128, [62 + shift], RewardConfig(**DENSE), shifted_key)
            for token in melody:
                event = melody_to_internal(token)
                moved_event = event + shift if event >= 2 else event
                self.assertAlmostEqual(base.step(event)[0], moved.step(moved_event)[0], places=9)
                self.assertAlmostEqual(dense_base.step(event)[0],
                                       dense_moved.step(moved_event)[0], places=9)

    def test_semitone_and_minor_third_steps_are_rewarded(self):
        for step, expected in ((1, 0.08), (2, 0.08), (3, 0.09), (4, 0.09)):
            voice = VoiceRules(32, [62 + 2])              # D4: no tonic/dominant/mediant special case
            _, parts = voice.step(62 + step + 2)
            self.assertAlmostEqual(parts["interval"], 5 * expected, msg=step)

    def test_minor_scale_accepts_raised_sixth_and_seventh(self):
        key = Key(9, "minor")  # A minor
        for pitch in (69, 71, 72, 74, 76, 77, 78, 79, 80):
            self.assertTrue(key.in_scale(pitch), pitch)
        for pitch in (70, 73, 75):
            self.assertFalse(key.in_scale(pitch), pitch)

    def test_rest_after_rest_is_silence_not_repeated_note_off(self):
        self.assertEqual(voice_event(REST, None), 0)
        self.assertEqual(voice_event(REST, 60), 1)
        self.assertEqual(voice_event(HOLD, 60), 0)
        with self.assertRaises(ValueError):
            voice_event(HOLD, None)
        env, steps = two_voice([[60, 48]], [[REST, HOLD]] + [[REST, HOLD]] * 10)
        self.assertTrue(all(parts["soprano_repetition"] == 0 for _, parts in steps))


class NewVoiceTermTests(unittest.TestCase):
    """Per-onset (dense) formulas of flat/fluct; per-bar scheduling is tested below."""

    def onsets(self, pitches, config=RewardConfig(**DENSE)):
        voice = VoiceRules(32, [pitches[0] + 2], config)
        return [voice.step(p + 2)[1] for p in pitches[1:]]

    def test_flat_and_fluctuation_need_a_full_window(self):
        parts = self.onsets([60, 62, 64, 65, 67, 69, 71, 72])
        self.assertTrue(all(p["flat"] == 0 and p["fluctuation"] == 0 for p in parts[:-1]))
        last = parts[-1]
        self.assertEqual(last["flat"], 0.0)  # range 12 >= R0
        expected = 2 * min(np.std([2, 2, 1, 2, 2, 2, 1]), 3) / 3
        self.assertAlmostEqual(last["fluctuation"], expected)

    def test_flat_penalty_grows_as_range_shrinks(self):
        narrow = self.onsets([60, 61, 60, 61, 60, 61, 60, 61])[-1]
        self.assertAlmostEqual(narrow["flat"], -3 * (4 - 1) / 4)
        self.assertAlmostEqual(narrow["fluctuation"], 2 * np.std([1, -1, 1, -1, 1, -1, 1]) / 3)

    def test_fluctuation_saturates(self):
        wild = self.onsets([60, 72, 61, 73, 60, 72, 61, 73])[-1]
        self.assertAlmostEqual(wild["fluctuation"], 2.0)

    def test_held_frames_do_not_score_contour(self):
        voice = VoiceRules(32, [62] * 8, RewardConfig(**DENSE))  # eight onsets of MIDI 60
        _, parts = voice.step(0)
        self.assertEqual((parts["flat"], parts["fluctuation"]), (0.0, 0.0))


def bar(pitches, frames_each):
    """One voice's bar of 16 internal events: each pitch attacked, then held."""
    events = []
    for pitch in pitches:
        events += [pitch + 2] + [0] * (frames_each - 1)
    return events


class CountNeutralTests(unittest.TestCase):
    def test_consonance_same_struck_or_held(self):
        held = two_voice([[64, 48]], [[HOLD, HOLD]] * 3)[1]
        struck = two_voice([[64, 48]], [[64, 48], [64, 48], [64, 48]])[1]
        self.assertEqual([p["consonance"] for _, p in held], [p["consonance"] for _, p in struck])
        dissonant = two_voice([[65, 48]], [[66, 48]])[1][0][1]["consonance"]
        self.assertAlmostEqual(dissonant, 2 * KAPPA[6])  # struck dissonance keeps weight 1

    def test_motif_and_contour_score_once_per_bar(self):
        voice = VoiceRules(48, [62] * 16)
        parts = [voice.step(e)[1] for e in bar([60, 64, 67, 72], 4)]
        self.assertTrue(all(p["motif"] == 0 and p["fluctuation"] == 0 for p in parts[:-1]))
        self.assertEqual(parts[-1]["motif"], 3.0 + 0.3)  # 4 distinct pitches
        self.assertGreater(parts[-1]["fluctuation"], 0)

    def test_more_onsets_do_not_raise_motif_or_contour(self):
        def score(pitches, frames_each):
            voice = VoiceRules(48, [62, 0, 0, 0, 64, 0, 0, 0, 66, 0, 0, 0, 67, 0, 0, 0])
            totals = {"motif": 0.0, "fluctuation": 0.0, "flat": 0.0}
            for event in bar(pitches, frames_each):
                parts = voice.step(event)[1]
                for key in totals:
                    totals[key] += parts[key]
            return totals
        quarters = score([60, 65, 62, 67], 4)
        sixteenths = score([60, 65, 62, 67, 71, 64, 69, 62, 72, 60, 66, 63, 70, 61, 68, 59], 1)
        self.assertGreaterEqual(quarters["motif"], sixteenths["motif"])
        self.assertLessEqual(sixteenths["fluctuation"], 2.0)  # one per bar, saturated at 2

    def test_bar_without_onsets_scores_no_contour(self):
        voice = VoiceRules(48, [62, 64, 66, 67, 69, 71, 72, 74] + [0] * 8)
        parts = [voice.step(0)[1] for _ in range(16)]
        self.assertTrue(all(p["fluctuation"] == 0 and p["flat"] == 0 for p in parts))

    def test_hold_bonus_stops_after_a_quarter_note(self):
        voice = VoiceRules(48, [62])          # MIDI 60 (tonic) sounding, 1 frame long
        bonuses = [voice.step(0)[1]["interval"] for _ in range(20)]
        self.assertEqual(bonuses[:3], [5 * 0.3] * 3)   # frames 2..4 of the note
        self.assertEqual(bonuses[3:], [0.0] * 17)
        voice.step(64 + 2)                             # a new note restarts the count
        self.assertEqual(voice.step(0)[1]["interval"], 5 * 0.075)

    def test_autocorrelation_only_at_episode_end(self):
        voice = VoiceRules(32, [62] + [0] * 15)
        parts = [voice.step(e)[1] for e in bar([60, 60, 60, 60], 4)]
        self.assertTrue(all(p["autocorrelation"] == 0 for p in parts[:-1]))
        self.assertLess(parts[-1]["autocorrelation"], 0)  # constant pitch: correlation 1


class TextureTests(unittest.TestCase):
    def bars(self, voice, bars):
        """Feed bars of internal events; return each bar line's components."""
        out = []
        for b in bars:
            parts = [voice.step(e)[1] for e in b]
            out.append(parts[-1])
        return out

    def test_bar_repetition_consecutive_and_third_use(self):
        a, b, d = bar([60, 62, 64, 65], 4), bar([67, 65, 64, 62], 4), bar([60, 64, 67, 72], 4)
        voice = VoiceRules(80, bar([55, 57, 59, 60], 4))
        lines = self.bars(voice, [a, b, a, d])     # A B A D: one non-adjacent repeat is allowed
        self.assertEqual([p["bar_repetition"] for p in lines], [0.0] * 4)
        voice = VoiceRules(80, bar([55, 57, 59, 60], 4))
        lines = self.bars(voice, [a, a])          # A A: consecutive
        self.assertEqual(lines[1]["bar_repetition"], -100.0)
        voice = VoiceRules(96, bar([55, 57, 59, 60], 4))
        lines = self.bars(voice, [a, b, a, d, a])  # third use of A
        self.assertEqual(lines[4]["bar_repetition"], -100.0)

    def test_repeated_motif_is_not_rewarded(self):
        a = bar([60, 62, 64, 65], 4)
        voice = VoiceRules(64, bar([55, 57, 59, 60], 4))
        lines = self.bars(voice, [a, bar([67, 65, 64, 62], 4), a])
        self.assertTrue(all(p["repeated_motif"] == 0 for p in lines))

    def test_single_note_length_is_penalized(self):
        voice = VoiceRules(64, bar([55, 57, 59, 60], 4))
        lines = self.bars(voice, [bar([60, 62, 64, 65], 4), bar([67, 65, 64, 62], 4)])
        self.assertEqual(lines[-1]["rhythm"], -3.0)  # 8 quarter-note gaps in a row
        varied = [62, 0, 0, 0, 0, 0, 0, 0, 66, 0, 0, 0, 67, 0, 69, 0]
        voice = VoiceRules(64, bar([55, 57, 59, 60], 4))
        lines = self.bars(voice, [bar([60, 62, 64, 65], 4), varied])
        self.assertEqual(lines[-1]["rhythm"], 0.0)

    def test_lockstep_penalty_above_cap(self):
        def run(soprano_bar, bass_bar):
            env = TwoVoiceReward([[72, 48]] + [[HOLD, HOLD]] * 15, Key(), 48)
            totals = 0.0
            for _ in range(2):
                for s, b in zip(soprano_bar, bass_bar):
                    totals += env.step([s, b])[1]["lockstep"]
            return totals, env.metrics()["lockstep_fraction"]
        quarters_s = [72, HOLD, HOLD, HOLD, 74, HOLD, HOLD, HOLD] * 2
        quarters_b = [48, HOLD, HOLD, HOLD, 50, HOLD, HOLD, HOLD] * 2
        total, rate = run(quarters_s, quarters_b)
        self.assertEqual(rate, 1.0)
        self.assertAlmostEqual(total, -40.0 * 2 / 2)   # full penalty for both bars
        eighths_s = [72, HOLD, 74, HOLD] * 4           # soprano moves in eighths
        total, rate = run(eighths_s, quarters_b)
        self.assertEqual((total, rate), (0.0, 0.0))

    def test_pitch_ngram_penalized_from_third_use(self):
        loop = [50, 52, 45]                         # the v3 bass ostinato D3 E3 A2
        voice = VoiceRules(144, bar([57, 55, 53, 52], 4))
        penalties = []
        for p in loop * 6:
            penalties.append(voice.step(p + 2)[1]["ngram"])
            for _ in range(3):
                voice.step(0)
        # 4-grams repeat with period 3; (50,52,45,50) first completes at the 4th note,
        # and its third use (two earlier uses) is at the 10th note.
        self.assertEqual(penalties[:9], [0.0] * 9)
        self.assertEqual(penalties[9:], [-10.0] * 9)
        self.assertEqual(voice.metrics()["ngram_repeat_fraction"], 0.5)

    def test_rhythm_change_does_not_dodge_ngram(self):
        voice = VoiceRules(144, bar([57, 55, 53, 52], 4))
        total = 0.0
        for i, p in enumerate([69, 71] * 16):       # A4 B4 neighbour oscillation
            length = 2 if i % 3 else 4              # mix eighths and quarters
            total += voice.step(p + 2)[1]["ngram"]
            for _ in range(length - 1):
                total += voice.step(0)[1]["ngram"]
        self.assertLess(total, -10.0 * 20)

    def test_varied_line_and_prompt_are_not_penalized(self):
        prompt = bar([60, 62, 60, 62], 4) + bar([60, 62, 60, 62], 4)  # repeats, but context
        voice = VoiceRules(64, prompt)
        line = [64, 65, 67, 69, 67, 65, 64, 62]
        parts = [voice.step(e)[1] for e in bar(line[:4], 4) + bar(line[4:], 4)]
        self.assertTrue(all(p["ngram"] == 0 for p in parts))

    def test_leap_resolution_bonus_capped(self):
        voice = VoiceRules(144, bar([57, 55, 53, 52], 4))
        bonuses = 0.0
        for p in [50, 52, 45] * 10:
            bonuses += voice.step(p + 2)[1]["leap"]
            for _ in range(3):
                voice.step(0)
        self.assertEqual(bonuses, 2 * 5.0)
        self.assertGreater(voice.metrics()["resolved_leaps"], 2)


class HarmonyTests(unittest.TestCase):
    def test_kappa_table(self):
        expected = {7: 1, 3: 1, 4: 1, 8: .8, 9: .8, 0: .5, 5: 0, 1: -1.5, 11: -1.5,
                    2: -1, 10: -1, 6: -1.5}
        self.assertEqual(KAPPA, expected)
        for interval, kappa in expected.items():
            _, [(_, parts)] = two_voice([[REST, REST]], [[48 + 12 + interval, 48]],
                                        config=RewardConfig(**DENSE))
            self.assertAlmostEqual(parts["consonance"], 2 * kappa)
            _, [(_, parts)] = two_voice([[REST, REST]], [[48 + 12 + interval, 48]])
            self.assertAlmostEqual(parts["consonance"], 2 * kappa * (0.25 if kappa > 0 else 1))

    def test_held_pairs_are_downweighted(self):
        _, steps = two_voice([[64, 48]], [[HOLD, HOLD]])
        self.assertAlmostEqual(steps[0][1]["consonance"], 2 * 0.25 * KAPPA[4])
        _, steps = two_voice([[65, 48]], [[HOLD, HOLD]])
        self.assertAlmostEqual(steps[0][1]["consonance"], 2 * 0.25 * KAPPA[5 + 0])

    def test_no_consonance_when_one_voice_rests(self):
        _, steps = two_voice([[64, REST]], [[HOLD, REST]])
        self.assertEqual(steps[0][1]["consonance"], 0.0)

    def test_parallel_fifths_and_octaves(self):
        _, steps = two_voice([[67, 60]], [[69, 62]])
        self.assertEqual(steps[0][1]["parallel"], -5.0)
        _, steps = two_voice([[72, 60]], [[74, 62]])
        self.assertEqual(steps[0][1]["parallel"], -5.0)

    def test_contrary_or_oblique_motion_is_not_parallel(self):
        for move in ([[65, 62]], [[67, 62]], [[69, HOLD]]):
            _, steps = two_voice([[67, 60]], move)
            self.assertEqual(steps[0][1]["parallel"], 0.0, move)
        _, steps = two_voice([[64, 60]], [[66, 62]])  # parallel thirds are fine
        self.assertEqual(steps[0][1]["parallel"], 0.0)

    def test_parallel_uses_previous_attack_across_holds(self):
        _, steps = two_voice([[67, 60]], [[HOLD, HOLD], [HOLD, HOLD], [69, 62]])
        self.assertEqual(steps[-1][1]["parallel"], -5.0)

    def test_crossing_and_spacing(self):
        _, steps = two_voice([[REST, REST]], [[60, 64]])
        self.assertEqual(steps[0][1]["crossing"], -3.0)
        _, steps = two_voice([[REST, REST]], [[80, 50]])
        self.assertEqual(steps[0][1]["spacing"], -1.0)
        _, steps = two_voice([[80, 50]], [[HOLD, HOLD]])
        self.assertEqual(steps[0][1]["spacing"], -0.25)

    def test_total_is_sum_of_voices_and_harmony(self):
        env, steps = two_voice([[72, 48]], [[74, 50], [HOLD, HOLD], [76, 47], [REST, HOLD]])
        for total, parts in steps:
            self.assertAlmostEqual(total, sum(parts.values()))
        self.assertAlmostEqual(env.metrics()["music_reward"], sum(t for t, _ in steps))

    def test_prompt_is_never_rewarded_and_horizon_is_enforced(self):
        env = TwoVoiceReward([[60, 48]] * 16, Key(), 32)
        for _ in range(16):
            env.step([HOLD, HOLD])
        self.assertTrue(env.done)
        with self.assertRaises(ValueError):
            env.step([HOLD, HOLD])


if __name__ == "__main__":
    unittest.main()
