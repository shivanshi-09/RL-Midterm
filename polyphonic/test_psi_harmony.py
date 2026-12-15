"""Checks for two-voice Psi learning on small random Bach-prior networks (CPU)."""

import unittest

import numpy as np
import torch

from bach_env import GENERATED_FRAMES, HORIZON
from bach_prior import BachPrior
from ppo_harmony import Critic, frozen_copy, rollout
from psi_harmony import (EpisodeReplay, discounted_returns, disable_dropout, psi_targets,
                         psi_update, psi_values, soft_values, taken_actions)
from test_ppo_harmony import prompts


class PsiTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(4)
        self.prior = frozen_copy(BachPrior(hidden_size=16, embedding_size=4, dropout=0.0))
        self.online = disable_dropout(frozen_copy(self.prior).requires_grad_(True))
        self.target = disable_dropout(frozen_copy(self.prior))
        uniforms = np.random.default_rng(0).random((3, GENERATED_FRAMES))
        self.out, self.envs = rollout(self.online, self.prior, prompts(), uniforms)

    def test_targets_bootstrap_from_next_frame_and_not_after_last(self):
        log_prior = torch.tensor([[-1.0, -2.0, -3.0]])
        music = torch.tensor([[2.0, 4.0, 6.0]])
        state_values = torch.tensor([[7.0, 4.0, 10.0]])   # V(s_0), V(s_1), V(s_2)
        y = psi_targets(log_prior, music, state_values, c=2.0, gamma=0.5)
        expected = [-1 + 1 + 0.5 * 4.0, -2 + 2 + 0.5 * 10.0, -3 + 3 + 0.0]
        torch.testing.assert_close(y, torch.tensor([expected]))

    def test_plain_bootstrap_ignores_illegal_actions(self):
        online = self.online
        values = psi_values(online, self.out["tokens"])
        self.assertTrue(torch.isinf(values).any())          # illegal HOLDs are -inf
        self.assertTrue(torch.isfinite(torch.logsumexp(values, -1)).all())

    def test_discounted_returns(self):
        r = np.array([[1.0, 2.0, 4.0]])
        np.testing.assert_allclose(discounted_returns(r, 0.5), [[1 + 1 + 1, 2 + 2, 4]])

    def test_values_align_with_rollout_frames(self):
        # At initialization softmax(Psi) is the prior, so teacher-forced Psi reproduces
        # the rollout's log probabilities frame by frame.
        values = psi_values(self.online, self.out["tokens"])
        self.assertEqual(values.shape[:2], (3, GENERATED_FRAMES))
        taken = values.log_softmax(-1).gather(-1, taken_actions(self.out["tokens"]).unsqueeze(-1))
        torch.testing.assert_close(taken.squeeze(-1), self.out["log_policy"], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(taken.squeeze(-1), self.out["log_prior"], rtol=1e-4, atol=1e-4)

    def test_replay_ring_buffer_and_state_round_trip(self):
        replay = EpisodeReplay(capacity=4)
        for _ in range(2):
            replay.add(self.out["tokens"], self.out["music"], self.out["log_prior"])
        self.assertEqual((len(replay), replay.position), (4, 2))   # 6 added, 2 overwritten
        np.testing.assert_array_equal(replay.tokens[0], self.out["tokens"][1].numpy())
        tokens, music, log_prior = replay.sample(4, np.random.default_rng(0), torch.device("cpu"))
        self.assertEqual(tokens.shape, (4, HORIZON, 2))
        self.assertEqual(tokens.dtype, torch.int64)
        copy = EpisodeReplay(capacity=4)
        copy.load_state_dict(replay.state_dict())
        np.testing.assert_array_equal(copy.tokens, replay.tokens)
        np.testing.assert_array_equal(copy.music, replay.music)
        self.assertEqual((len(copy), copy.position), (4, 2))

    def test_plain_update_moves_target_and_fits_a_fixed_batch(self):
        batch = (self.out["tokens"], self.out["music"], self.out["log_prior"])
        optimizer = torch.optim.Adam(self.online.parameters(), lr=1e-2)
        prior_before = [p.clone() for p in self.prior.parameters()]
        target_before = [p.clone() for p in self.target.parameters()]
        first = psi_update((self.online, self.target), [optimizer], batch, c=1.0, gamma=0.99,
                           target_rate=0.5, max_grad_norm=10.0, huber_delta=1.0)
        for before, after, online in zip(target_before, self.target.parameters(),
                                         self.online.parameters()):
            torch.testing.assert_close(after, before.lerp(online.detach(), 0.5))
        for _ in range(60):
            last = psi_update((self.online, self.target), [optimizer], batch, c=1.0, gamma=0.0,
                              target_rate=0.0, max_grad_norm=10.0, huber_delta=1.0)
        self.assertLess(last["loss"], first["loss"])
        for before, after in zip(prior_before, self.prior.parameters()):
            torch.testing.assert_close(before, after)                 # prior stays frozen

    def test_dueling_prediction_and_target_tracking(self):
        config = {"hidden_size": 16, "embedding_size": 4, "dropout": 0.0}
        critic = disable_dropout(Critic.from_prior(self.prior, config))
        target = disable_dropout(frozen_copy(critic))
        tokens = self.out["tokens"]
        # Zero-initialized head: V = the scale's mean, so Psi(s, a) = mean + log pi(a | s).
        torch.testing.assert_close(soft_values(critic, tokens, (5.0, 2.0)),
                                   torch.full((3, GENERATED_FRAMES), 5.0))
        batch = (tokens, self.out["music"], self.out["log_prior"])
        optimizers = [torch.optim.Adam(self.online.parameters(), lr=1e-2),
                      torch.optim.Adam(critic.parameters(), lr=1e-2)]
        first = psi_update((self.online, critic, target), optimizers, batch, c=1.0, gamma=0.9,
                           target_rate=0.0, max_grad_norm=10.0, huber_delta=1.0, scale=(5.0, 2.0))
        expected = float((5.0 + self.out["log_policy"]).mean())
        self.assertAlmostEqual(first["psi_taken"], expected, places=4)
        target_before = [p.clone() for p in target.parameters()]
        for _ in range(60):
            last = psi_update((self.online, critic, target), optimizers, batch, c=1.0, gamma=0.0,
                              target_rate=0.1, max_grad_norm=10.0, huber_delta=1.0,
                              scale=(5.0, 2.0))
        self.assertLess(last["loss"], first["loss"])
        moved = sum(float((a - b).abs().sum()) for a, b in zip(target.parameters(), target_before))
        self.assertGreater(moved, 0.0)                               # target follows the critic


if __name__ == "__main__":
    unittest.main()
