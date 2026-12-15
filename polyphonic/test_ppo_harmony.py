"""Checks for the PPO machinery on small random Bach-prior networks (CPU)."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from bach_env import GENERATED_FRAMES, HORIZON, PROMPT_FRAMES, Prompt, meter_array, sounding_after
from bach_prior import HOLD, REST, VOCAB_SIZE, BachPrior, export_midi
from harmony_rewards import Key
from ppo_harmony import (Critic, RunningStats, adapt_kl_coef, evaluate, frozen_copy, gae, ppo_update, rollout,
                         sample, sequence_log_probs, sequence_values)


def prompts(count=3):
    result = []
    for i in range(count):
        tokens = np.full((PROMPT_FRAMES, 2), HOLD)
        tokens[0] = [72 + i, 48]
        tokens[8] = [74 + i, REST]
        tokens[9:, 1] = REST
        result.append(Prompt(f"p{i}", "s", "train", Key(0, "major"), tokens, tokens[:0]))
    return result


class PPOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(4)
        self.policy = BachPrior(hidden_size=16, embedding_size=4, dropout=0.0).eval()
        self.prior = frozen_copy(self.policy)
        self.config = {"hidden_size": 16, "embedding_size": 4, "dropout": 0.0}

    def test_sounding_after_tracks_hold_and_rest(self):
        tokens = torch.tensor([[[60, 48], [HOLD, HOLD], [REST, 50], [62, HOLD]]])
        expected = [[60, 48], [60, 48], [-1, 50], [62, 50]]
        self.assertEqual(sounding_after(tokens)[0].tolist(), expected)

    def test_incremental_rollout_matches_teacher_forced_log_probs(self):
        uniforms = np.random.default_rng(0).random((3, GENERATED_FRAMES))
        critic = Critic.from_prior(self.policy, self.config)
        torch.nn.init.normal_(critic.head.weight)
        out, envs = rollout(self.policy, self.prior, prompts(), uniforms, critic=critic)
        self.assertEqual(out["tokens"].shape, (3, HORIZON, 2))
        log_probs, _ = sequence_log_probs(self.policy, out["tokens"])
        torch.testing.assert_close(log_probs, out["log_policy"], rtol=1e-4, atol=1e-4)
        values = sequence_values(critic, out["tokens"])
        torch.testing.assert_close(values, out["values"], rtol=1e-4, atol=1e-4)
        # Policy == prior at initialization, so the KL is zero.
        self.assertLess(float(out["kl"].abs().max()), 1e-5)
        self.assertTrue(all(env.done for env in envs))

    def test_sampling_never_selects_illegal_hold(self):
        logits = torch.zeros(1, VOCAB_SIZE * VOCAB_SIZE)
        actions = torch.arange(VOCAB_SIZE * VOCAB_SIZE)
        illegal = actions // VOCAB_SIZE == HOLD
        log_probs = logits.masked_fill(illegal, -torch.inf).log_softmax(-1)
        for u in np.linspace(0, 1, 2001, endpoint=False):
            action = int(sample(log_probs, torch.tensor([u]))[0])
            self.assertFalse(bool(illegal[action]))

    def test_gae_matches_hand_computation(self):
        rewards = torch.tensor([[1.0, 2.0, 3.0]])
        values = torch.tensor([[0.5, 1.0, 1.5]])
        gamma, lam = 0.9, 0.8
        d2 = 3 - 1.5
        d1 = 2 + gamma * 1.5 - 1.0
        d0 = 1 + gamma * 1.0 - 0.5
        a2, a1 = d2, d1 + gamma * lam * d2
        a0 = d0 + gamma * lam * a1
        advantages, returns = gae(rewards, values, gamma, lam)
        torch.testing.assert_close(advantages, torch.tensor([[a0, a1, a2]]))
        torch.testing.assert_close(returns, advantages + values)

    def test_update_changes_policy_not_prior_and_first_ratio_is_one(self):
        uniforms = np.random.default_rng(1).random((4, GENERATED_FRAMES))
        critic = Critic.from_prior(self.policy, self.config)
        stats = RunningStats()
        out, _ = rollout(self.policy, self.prior, prompts(4), uniforms, critic=critic, stats=stats)
        rewards = out["music"] + 0.5 * (out["log_prior"] - out["log_policy"])
        advantages, returns = gae(rewards, out["values"], 0.99, 0.95)
        stats.update(returns.numpy())
        prior_before = {k: v.clone() for k, v in self.prior.state_dict().items()}
        policy_before = {k: v.clone() for k, v in self.policy.state_dict().items()}
        config = {"minibatch_episodes": 4, "epochs": 1, "clip": 0.2, "target_kl": 1e9,
                  "max_grad_norm": 1.0, "entropy_coef": 0.0}
        log = ppo_update(self.policy, critic, torch.optim.Adam(self.policy.parameters(), 1e-3),
                         torch.optim.Adam(critic.parameters(), 1e-3),
                         {"tokens": out["tokens"], "log_policy": out["log_policy"],
                          "advantages": advantages, "returns": returns},
                         stats, config, np.random.default_rng(0))
        self.assertLess(abs(log["approx_kl"]), 1e-6)  # single minibatch: ratio == 1
        self.assertEqual(log["clip_fraction"], 0.0)
        for k, v in self.prior.state_dict().items():
            torch.testing.assert_close(v, prior_before[k])
        self.assertTrue(any(not torch.equal(v, policy_before[k])
                            for k, v in self.policy.state_dict().items()))
        # Masked (-inf) actions must not produce NaN gradients through the entropy term.
        config.update({"minibatch_episodes": 2, "epochs": 2, "entropy_coef": 0.01})
        optimizer = torch.optim.Adam(self.policy.parameters(), 1e-3)
        for _ in range(2):
            ppo_update(self.policy, critic, optimizer, torch.optim.Adam(critic.parameters(), 1e-3),
                       {"tokens": out["tokens"], "log_policy": out["log_policy"],
                        "advantages": advantages, "returns": returns},
                       stats, config, np.random.default_rng(0))
        self.assertTrue(all(torch.isfinite(v).all() for v in self.policy.state_dict().values()))

    def test_adaptive_kl_coefficient(self):
        self.assertAlmostEqual(adapt_kl_coef(1.0, 0.8, 0.4), 1.1)   # too far: raise, capped
        self.assertAlmostEqual(adapt_kl_coef(1.0, 0.2, 0.4), 0.95)  # too close: lower
        self.assertEqual(adapt_kl_coef(1.0, 0.4, 0.4), 1.0)
        self.assertEqual(adapt_kl_coef(2.0, 5.0, 0.0), 2.0)        # disabled
        self.assertEqual(adapt_kl_coef(99.0, 5.0, 0.1), 100.0)     # upper bound
        self.assertEqual(adapt_kl_coef(0.1, 0.0, 0.2, low=0.1), 0.1)  # floor

    def test_running_stats(self):
        stats = RunningStats()
        data = np.random.default_rng(0).normal(3, 2, 1000)
        stats.update(data[:300])
        stats.update(data[300:])
        self.assertAlmostEqual(stats.mean, data.mean())
        self.assertAlmostEqual(stats.std, data.std())

    def test_paired_evaluation_is_reproducible_and_exports_midi(self):
        a = evaluate(self.policy, self.prior, prompts(), 4, 100, batch_size=3)
        b = evaluate(self.policy, self.prior, prompts(), 4, 100, batch_size=2)
        self.assertEqual([r["tokens"] for r in a["records"]], [r["tokens"] for r in b["records"]])
        self.assertAlmostEqual(a["summary"]["kl"], 0.0, places=5)
        with tempfile.TemporaryDirectory() as folder:
            tokens = np.asarray(a["records"][0]["tokens"])
            export_midi(Path(folder) / "x.mid", tokens, meter_array(len(tokens)))


if __name__ == "__main__":
    unittest.main()
