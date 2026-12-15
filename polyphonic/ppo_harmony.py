"""PPO fine-tuning of the two-voice Bach prior with a KL penalty to the frozen prior.

Per generated frame the agent receives
    r_t = r_music_t + c * (log p_prior(a_t | s_t) - log pi_old(a_t | s_t)),
whose expectation is r_music - c * KL(pi || prior): the Sequence Tutor objective
scaled by c. The policy starts as an exact copy of the prior; a second, frozen copy
supplies log p_prior. A separate critic (prior encoder + linear head) predicts
normalized returns.
"""

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bach_env import GENERATED_FRAMES, HORIZON, PROMPT_FRAMES, meter_frames, model_inputs
from bach_prior import BOS, VOCAB_SIZE, BachPrior
from harmony_rewards import TwoVoiceReward


def load_bach_prior(path, device):
    from bach_prior import load_prior
    model = load_prior(path, device)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return model, payload


def frozen_copy(model):
    result = deepcopy(model).eval()
    result.requires_grad_(False)
    return result


class Critic(nn.Module):
    """BachPrior encoder (initialized from the prior) with a scalar value head."""

    def __init__(self, hidden_size=128, embedding_size=24, dropout=0.15):
        super().__init__()
        self.body = BachPrior(hidden_size, embedding_size, dropout)
        del self.body.projection
        self.head = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @classmethod
    def from_prior(cls, prior, model_config):
        critic = cls(**model_config)
        state = {k: v for k, v in prior.state_dict().items() if not k.startswith("projection.")}
        critic.body.load_state_dict(state)
        return critic.to(next(prior.parameters()).device)

    def forward(self, previous, sounding, meter, state=None):
        hidden, state = self.body.encode(previous, sounding, meter, state)
        return self.head(hidden).squeeze(-1), state


class RunningStats:
    """Running mean/std of returns, used to normalize critic targets."""

    def __init__(self):
        self.count, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, values):
        values = np.asarray(values, dtype=np.float64).ravel()
        n = len(values)
        if n == 0:
            return
        mean, m2 = values.mean(), ((values - values.mean()) ** 2).sum()
        delta, total = mean - self.mean, self.count + n
        self.mean = float(self.mean + delta * n / total)
        self.m2 = float(self.m2 + m2 + delta ** 2 * self.count * n / total)
        self.count = total

    @property
    def std(self):
        return math.sqrt(self.m2 / self.count) if self.count > 1 else 1.0

    def state_dict(self):
        return {"count": self.count, "mean": self.mean, "m2": self.m2}

    def load_state_dict(self, state):
        self.count, self.mean, self.m2 = state["count"], state["mean"], state["m2"]


def _finite(log_probs):
    # Replace -inf (illegal actions) by 0 before multiplying, so neither the value
    # nor the gradient contains 0 * inf = NaN.
    return log_probs.masked_fill(~torch.isfinite(log_probs), 0.0)


def adapt_kl_coef(coef, kl, target, rate=0.1, low=0.01, high=100.0):
    """Proportional controller (Ziegler et al., 2019) holding per-frame KL near target.

    Multiplies the coefficient by 1 + rate * clip(kl / target - 1, -1, 1) each iteration.
    target <= 0 disables adaptation.
    """
    if target <= 0:
        return coef
    error = min(max(kl / target - 1.0, -1.0), 1.0)
    return float(min(max(coef * (1.0 + rate * error), low), high))


def masked_entropy(log_probs):
    return -(log_probs.exp() * _finite(log_probs)).sum(-1)


def masked_kl(log_p, log_q):
    """KL(p || q) where both share the same illegal (-inf) actions."""
    return (log_p.exp() * (_finite(log_p) - _finite(log_q))).sum(-1)


def sample(log_probs, uniforms):
    """Inverse-CDF sampling; zero-probability (illegal) actions can never be chosen."""
    cdf = log_probs.double().exp().cumsum(-1)
    target = (uniforms.double() * cdf[:, -1]).unsqueeze(-1)
    return torch.searchsorted(cdf, target, right=True).squeeze(-1).clamp_max(cdf.shape[-1] - 1)


def joint_to_pair(actions):
    return torch.stack((actions // VOCAB_SIZE, actions % VOCAB_SIZE), -1)


@torch.no_grad()
def rollout(policy, prior, prompts, uniforms, config=None, critic=None, temperature=1.0,
            stats=None):
    """Generate one batch of episodes, stepping the policy, prior and critic together.

    prompts: list of Prompt; uniforms: [B, GENERATED_FRAMES] numpy in [0, 1).
    Returns tensors over generated frames and the per-episode reward environments.
    """
    device = next(policy.parameters()).device
    batch = len(prompts)
    prompt_tokens = torch.tensor(np.stack([p.tokens for p in prompts]), device=device)
    envs = [TwoVoiceReward(p.tokens, p.key, HORIZON, config) for p in prompts]
    previous, sounding, meter = model_inputs(prompt_tokens)
    models = {"policy": policy, "prior": prior}
    states = {}
    # Encode the prompt; position P-1's state is then fed the last prompt action.
    for name, model in models.items():
        _, states[name] = model.encode(previous, sounding, meter)
    value_state = None
    if critic is not None:
        _, value_state = critic(previous, sounding, meter)
    last = prompt_tokens[:, -1:]
    current = torch.tensor([[[-1 if v.active is None else v.active for v in env.voices]]
                            for env in envs], device=device).view(batch, 1, 2)
    tokens = [prompt_tokens]
    out = {k: torch.zeros(batch, GENERATED_FRAMES, device=device) for k in (
        "log_policy", "log_prior", "values", "kl", "entropy", "music")}
    uniforms = torch.as_tensor(uniforms, device=device)
    components = []
    for step in range(GENERATED_FRAMES):
        frame = PROMPT_FRAMES + step
        step_meter = meter_frames(batch, frame, frame + 1, device)
        hidden, states["policy"] = policy.encode(last, current, step_meter, states["policy"])
        logits = policy.joint_logits(hidden, current)[:, 0].float()
        log_policy = (logits / temperature).log_softmax(-1)
        hidden, states["prior"] = prior.encode(last, current, step_meter, states["prior"])
        log_prior = prior.joint_logits(hidden, current)[:, 0].float().log_softmax(-1)
        if critic is not None:
            value, value_state = critic(last, current, step_meter, value_state)
            out["values"][:, step] = value[:, 0] * (stats.std if stats else 1.0) + (stats.mean if stats else 0.0)
        actions = sample(log_policy, uniforms[:, step])
        out["log_policy"][:, step] = log_policy.gather(1, actions[:, None])[:, 0]
        out["log_prior"][:, step] = log_prior.gather(1, actions[:, None])[:, 0]
        out["kl"][:, step] = masked_kl(log_policy, log_prior)
        out["entropy"][:, step] = masked_entropy(log_policy)
        pairs = joint_to_pair(actions)
        step_components = []
        step_music = np.empty(batch, dtype=np.float32)  # one host->device copy per frame,
        for i, pair in enumerate(pairs.tolist()):        # not one tiny GPU write per episode
            step_music[i], parts = envs[i].step(pair)
            step_components.append(parts)
        out["music"][:, step] = torch.from_numpy(step_music).to(device)
        components.append(step_components)
        last = pairs[:, None]
        tokens.append(last)
        current = torch.tensor([[[-1 if v.active is None else v.active for v in env.voices]]
                                for env in envs], device=device).view(batch, 1, 2)
    out["tokens"] = torch.cat(tokens, 1)
    return out, envs


def gae(rewards, values, gamma, lam):
    """Generalized advantage estimation over fixed-length episodes [B, T]; terminal at T."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(rewards.shape[1])):
        next_value = values[:, t + 1] if t + 1 < rewards.shape[1] else torch.zeros_like(running)
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        running = delta + gamma * lam * running
        advantages[:, t] = running
    return advantages, advantages + values


def sequence_log_probs(policy, tokens):
    """Teacher-forced log pi(a_t) and entropy for generated frames of tokens [B, HORIZON, 2]."""
    previous, sounding, meter = model_inputs(tokens)
    hidden, _ = policy.encode(previous, sounding, meter)
    logits = policy.joint_logits(hidden[:, PROMPT_FRAMES:], sounding[:, PROMPT_FRAMES:]).float()
    log_probs = logits.log_softmax(-1)
    generated = tokens[:, PROMPT_FRAMES:]
    joint = generated[..., 0] * VOCAB_SIZE + generated[..., 1]
    return log_probs.gather(-1, joint.unsqueeze(-1)).squeeze(-1), masked_entropy(log_probs)


def sequence_values(critic, tokens):
    previous, sounding, meter = model_inputs(tokens)
    values, _ = critic(previous, sounding, meter)
    return values[:, PROMPT_FRAMES:]


def ppo_update(policy, critic, policy_optimizer, critic_optimizer, batch, stats, config,
               rng, train_policy=True):
    """Clipped PPO epochs over episode minibatches; returns diagnostics."""
    # cuDNN LSTM backward needs train mode; dropout is zeroed so rollout and update
    # probabilities are computed by the same deterministic network.
    for module in policy.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    policy.train()
    critic.train()
    tokens, log_old, advantages, returns = (batch[k] for k in ("tokens", "log_policy",
                                                                "advantages", "returns"))
    normalized_returns = (returns - stats.mean) / stats.std
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    episodes = len(tokens)
    size = config["minibatch_episodes"]
    log = {"policy_loss": [], "value_loss": [], "approx_kl": [], "clip_fraction": [],
           "update_entropy": [], "epochs": 0}
    stop = False
    for _ in range(config["epochs"]):
        order = rng.permutation(episodes)
        for start in range(0, episodes, size):
            index = torch.as_tensor(order[start:start + size], device=tokens.device)
            values = sequence_values(critic, tokens[index])
            value_loss = 0.5 * F.mse_loss(values, normalized_returns[index])
            critic_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), config["max_grad_norm"],
                                     error_if_nonfinite=True)
            critic_optimizer.step()
            log["value_loss"].append(float(value_loss))
            if not train_policy:
                continue
            log_new, entropy = sequence_log_probs(policy, tokens[index])
            log_ratio = log_new - log_old[index]
            ratio = log_ratio.exp()
            adv = advantages[index]
            loss = -torch.min(ratio * adv, ratio.clamp(1 - config["clip"], 1 + config["clip"]) * adv).mean()
            loss = loss - config["entropy_coef"] * entropy.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO loss")
            policy_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), config["max_grad_norm"],
                                     error_if_nonfinite=True)
            policy_optimizer.step()
            with torch.no_grad():
                approx_kl = float(((ratio - 1) - log_ratio).mean())
                log["policy_loss"].append(float(loss))
                log["approx_kl"].append(approx_kl)
                log["clip_fraction"].append(float(((ratio - 1).abs() > config["clip"]).float().mean()))
                log["update_entropy"].append(float(entropy.mean()))
            if approx_kl > config["target_kl"]:
                stop = True
                break
        log["epochs"] += 1
        if stop:
            break
    return {k: (float(np.mean(v)) if v else None) if isinstance(v, list) else v for k, v in log.items()}


@torch.no_grad()
def evaluate(policy, prior, prompts, count, seed_start, config=None, c=0.5, temperature=1.0,
             batch_size=64):
    """Paired evaluation: episode i uses prompt i % len(prompts) and seed seed_start + i."""
    policy.eval()
    prior.eval()
    records = []
    for offset in range(0, count, batch_size):
        n = min(batch_size, count - offset)
        seeds = list(range(seed_start + offset, seed_start + offset + n))
        chosen = [prompts[(offset + i) % len(prompts)] for i in range(n)]
        uniforms = np.stack([np.random.default_rng(s).random(GENERATED_FRAMES) for s in seeds])
        out, envs = rollout(policy, prior, chosen, uniforms, config, temperature=temperature)
        for i, env in enumerate(envs):
            record = env.metrics()
            kl_sum = float(out["kl"][i].sum())
            record.update({
                "seed": seeds[i], "prompt": chosen[i].id,
                "key": [chosen[i].key.tonic, chosen[i].key.mode],
                "tokens": out["tokens"][i].tolist(),
                "kl": kl_sum / GENERATED_FRAMES,
                "entropy": float(out["entropy"][i].mean()),
                "prior_log_probability": float(out["log_prior"][i].mean()),
                "objective": record["music_reward"] - c * kl_sum,
            })
            records.append(record)
    keys = [k for k, v in records[0].items() if isinstance(v, float)]
    summary = {k: float(np.mean([r[k] for r in records])) for k in keys}
    summary["duplicate_episode_rate"] = 1 - len({
        bytes(np.asarray(r["tokens"], dtype=np.uint8)) for r in records}) / count
    for key in ("music_reward", "objective", "kl", "entropy"):
        summary[f"{key}_std"] = float(np.std([r[key] for r in records]))
    if not all(np.isfinite(v) for v in summary.values()):
        raise FloatingPointError("Nonfinite evaluation statistic")
    return {"count": count, "seed_start": seed_start, "summary": summary, "records": records}


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
