"""Recurrent Psi learning (Sequence Tutor) on the two-voice Bach prior, same reward as PPO.

The online Psi network is a copy of the prior whose joint logits are read as
Psi(s, a) over all soprano/bass action pairs; the generation policy is softmax(Psi).
Per generated frame t the target is

    y_t = log p_prior(a_t | s_t) + r_t / c + gamma * logsumexp_a' Psi_target(s_{t+1}, a')

with no bootstrap on the last frame. Its fixed point is the policy maximizing
E[sum gamma^t (r_t / c)] - KL(pi || prior), i.e. r - c * KL as in PPO but with c fixed.

Two parameterizations of Psi (`--parameterization`):

- plain: Psi = the copied prior's joint logits (Sequence Tutor). With gamma = 0.99 the
  soft state values are ~100 while the logits start at prior scale; while every logit
  is pulled toward the state value, errors in their differences corrupt the policy
  (runs: music reward 184 -> 91 in 150 iterations, objective 184 -> 32).
- dueling (default): Psi(s, a) = V(s) + log softmax(logits)(s, a). This is exact at the
  soft optimum (logsumexp_a Psi = V), so the Bellman equation and fixed point are
  unchanged; the state value lives in a separate value network (PPO's Critic), and
  the policy network keeps prior-scale log probabilities. The bootstrap is
  V_target(s_{t+1}). V = mean + std * critic output, with mean/std fixed from the
  warmup episodes' discounted returns (exact soft values while the policy = the prior).

Replay stores whole episodes (prompt + generated frames, rewards, frozen prior log
probabilities of the taken actions). An update samples episodes and recomputes the
online and target recurrent states from the start, so no stale LSTM state is used,
and every generated frame of a sampled episode is one TD sample.

    python psi_harmony.py train                       # runs/psi_seed42
    python rl_harmony.py compare --checkpoint runs/psi_seed42/best.pt \\
        --output-dir runs/psi_seed42/comparison
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bach_env import GENERATED_FRAMES, HORIZON, PROMPT_FRAMES, load_prompts, model_inputs
from bach_prior import ENCODING, VOCAB_SIZE, BachPrior
from harmony_rewards import RewardConfig, reward_metadata
from ppo_harmony import (Critic, evaluate, frozen_copy, load_bach_prior, rollout, save_json,
                         sequence_values)


ROOT = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = ROOT / "bach_openscore_two_voice.zip"
DEFAULT_PRIOR = ROOT / "checkpoints/bach_prior_seed42.pt"


class EpisodeReplay:
    """Ring buffer of whole episodes: tokens [N, HORIZON, 2], rewards and log prior [N, T]."""

    def __init__(self, capacity):
        self.capacity, self.size, self.position = capacity, 0, 0
        self.tokens = np.zeros((capacity, HORIZON, 2), dtype=np.int16)
        self.music = np.zeros((capacity, GENERATED_FRAMES), dtype=np.float32)
        self.log_prior = np.zeros((capacity, GENERATED_FRAMES), dtype=np.float32)

    def __len__(self):
        return self.size

    def add(self, tokens, music, log_prior):
        tokens, music, log_prior = (x.detach().cpu().numpy() for x in (tokens, music, log_prior))
        if tokens.shape[1:] != (HORIZON, 2) or not np.isfinite(log_prior).all():
            raise ValueError("Replay needs full episodes with finite prior log probabilities")
        for i in range(len(tokens)):
            self.tokens[self.position] = tokens[i]
            self.music[self.position] = music[i]
            self.log_prior[self.position] = log_prior[i]
            self.position = (self.position + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, count, rng, device):
        index = rng.choice(self.size, size=count, replace=False)
        return (torch.from_numpy(self.tokens[index].astype(np.int64)).to(device),
                torch.from_numpy(self.music[index]).to(device),
                torch.from_numpy(self.log_prior[index]).to(device))

    def state_dict(self):
        n = self.size
        return {"capacity": self.capacity, "size": n, "position": self.position,
                "tokens": torch.from_numpy(self.tokens[:n].copy()),
                "music": torch.from_numpy(self.music[:n].copy()),
                "log_prior": torch.from_numpy(self.log_prior[:n].copy())}

    def load_state_dict(self, state):
        n = state["size"]
        self.size, self.position = n, state["position"]
        self.tokens[:n] = state["tokens"].numpy()
        self.music[:n] = state["music"].numpy()
        self.log_prior[:n] = state["log_prior"].numpy()


def psi_values(net, tokens):
    """Psi(s_t, .) for every generated frame of tokens [B, HORIZON, 2] -> [B, T, A]."""
    previous, sounding, meter = model_inputs(tokens)
    hidden, _ = net.encode(previous, sounding, meter)
    return net.joint_logits(hidden[:, PROMPT_FRAMES:], sounding[:, PROMPT_FRAMES:]).float()


def taken_actions(tokens):
    generated = tokens[:, PROMPT_FRAMES:]
    return generated[..., 0] * VOCAB_SIZE + generated[..., 1]


def psi_targets(log_prior, music, state_values, c, gamma):
    """y_t = log p_prior + r_t / c + gamma * V_target(s_{t+1}); last frame terminal.

    state_values [B, T]: target soft value of the state at every generated frame
    (logsumexp_a Psi_target(s_t, a)); frame t bootstraps from frame t + 1, and the final
    frame has no successor.
    """
    bootstrap = torch.zeros_like(music)
    bootstrap[:, :-1] = state_values[:, 1:]
    return log_prior + music / c + gamma * bootstrap


def discounted_returns(rewards, gamma):
    """sum_k gamma^k r_{t+k} per frame, for fixed-length episodes [B, T]."""
    result = np.zeros_like(rewards, dtype=np.float64)
    running = np.zeros(len(rewards))
    for t in reversed(range(rewards.shape[1])):
        running = rewards[:, t] + gamma * running
        result[:, t] = running
    return result


def soft_values(critic, tokens, scale):
    mean, std = scale
    return mean + std * sequence_values(critic, tokens)


def disable_dropout(net):
    # cuDNN LSTM backward needs train mode; with dropout zeroed, train and eval agree.
    for module in net.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    return net


@torch.no_grad()
def interpolate_target(target, online, rate):
    for dest, source in zip(target.parameters(), online.parameters(), strict=True):
        dest.lerp_(source, rate)


def psi_update(nets, optimizers, batch, c, gamma, target_rate, max_grad_norm, huber_delta,
               scale=None):
    """One TD step on Psi(s_t, a_t) for every generated frame of the sampled episodes.

    plain:   nets = (online, target),                      optimizers = (online,)
    dueling: nets = (online, critic, target_critic),       optimizers = (online, critic),
             scale = (mean, std) of the soft state values.
    """
    tokens, music, log_prior = batch
    dueling = len(nets) == 3
    trained = [nets[0], nets[1]] if dueling else [nets[0]]
    for net in nets:
        net.train()
    values = psi_values(nets[0], tokens)
    if dueling:
        values = values.log_softmax(-1)
    taken = values.gather(-1, taken_actions(tokens).unsqueeze(-1)).squeeze(-1)
    prediction = taken + soft_values(nets[1], tokens, scale) if dueling else taken
    with torch.no_grad():
        if dueling:
            next_values = soft_values(nets[2], tokens, scale)
        else:
            next_values = torch.logsumexp(psi_values(nets[1], tokens), dim=-1)
        expected = psi_targets(log_prior, music, next_values, c, gamma)
    loss = F.huber_loss(prediction, expected, delta=huber_delta)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Psi loss")
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grads = [nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm, error_if_nonfinite=True)
             for net in trained]
    for optimizer in optimizers:
        optimizer.step()
    interpolate_target(nets[-1], trained[-1], target_rate)  # target tracks critic or online
    for net in nets:
        net.eval()
    error = (prediction.detach() - expected).abs()
    return {"loss": float(loss.detach()), "grad_norm": float(grads[0]),
            "td_abs": float(error.mean()), "psi_taken": float(prediction.detach().mean()),
            "psi_target": float(expected.mean())}


# --------------------------------------------------------------------------- training

def setup(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", 0)
    if device.type == "cuda" and args.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    return device


def save_checkpoint(path, payload):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def build_nets(prior, config, device, saved=None):
    """(online, *value/target nets) as psi_update expects them, fresh or from a checkpoint."""
    def policy_net(state):
        net = BachPrior(**config["model_config"]).to(device)
        net.load_state_dict(state)
        return net
    online = policy_net(saved["model_state"] if saved else prior.state_dict())
    online = disable_dropout(frozen_copy(online).requires_grad_(True))
    if config["parameterization"] == "plain":
        target = policy_net(saved["target_state"] if saved else prior.state_dict())
        return online, disable_dropout(frozen_copy(target))
    critic = Critic.from_prior(prior, config["model_config"])
    if saved:
        critic.load_state_dict(saved["critic_state"])
    critic = disable_dropout(critic)
    target = Critic(**config["model_config"]).to(device)
    target.load_state_dict(saved["target_state"] if saved else critic.state_dict())
    return online, critic, disable_dropout(frozen_copy(target))


def train(args):
    from rl_harmony import load_data
    device = setup(args)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    resume = args.resume or (output / "last.pt" if (output / "last.pt").exists() else None)
    if resume is None:
        prior, source = load_bach_prior(args.prior, device)
        config = {"algorithm": "psi", "parameterization": args.parameterization,
                  "critic_learning_rate": args.critic_learning_rate, "value_scale": None,
                  "iterations": args.iterations, "episodes": args.episodes,
                  "updates_per_iteration": args.updates, "batch_episodes": args.batch_episodes,
                  "c": args.c, "gamma": args.gamma, "learning_rate": args.learning_rate,
                  "target_rate": args.target_rate, "max_grad_norm": args.max_grad_norm,
                  "huber_delta": args.huber_delta, "replay_capacity": args.replay_capacity,
                  "warmup_episodes": args.warmup_episodes, "eval_every": args.eval_every,
                  "eval_count": args.eval_count, "eval_seed": 100_000, "seed": args.seed,
                  "model_config": source["model_config"], "prompt_frames": PROMPT_FRAMES,
                  "generated_frames": GENERATED_FRAMES,
                  "reward": asdict(RewardConfig(**json.loads(args.reward_config.read_text()))
                                   if args.reward_config else RewardConfig())}
        metadata = {"prior_path": str(args.prior.resolve()), "prior_epoch": int(source.get("epoch", -1)),
                    "archive": str(args.archive.resolve()), "device": str(device),
                    "torch_version": str(torch.__version__),
                    "reward": reward_metadata(RewardConfig(**config["reward"]))}
        prior = frozen_copy(prior)
        nets = build_nets(prior, config, device)
        replay = EpisodeReplay(config["replay_capacity"])
        iteration, frames, updates, history, best = 0, 0, 0, [], -math.inf
        rng = np.random.default_rng(args.seed)
        saved = None
    else:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved.get("algorithm") != "psi" or saved["encoding"] != ENCODING:
            raise ValueError("Resume requires a Psi checkpoint for the Bach encoding")
        config, metadata = saved["config"], saved["metadata"]
        config["iterations"] = args.iterations  # only the budget may change on resume
        prior = BachPrior(**config["model_config"]).to(device)
        prior.load_state_dict(saved["prior_state"])
        prior = frozen_copy(prior)
        nets = build_nets(prior, config, device, saved)
        replay = EpisodeReplay(config["replay_capacity"])
        replay.load_state_dict(saved["replay"])
        iteration, frames, updates = saved["iteration"], saved["frames"], saved["updates"]
        history, best = saved["history"], saved["best_objective"]
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
    rewards = RewardConfig(**config["reward"])
    online = nets[0]
    optimizers = [torch.optim.Adam(online.parameters(), lr=config["learning_rate"])]
    if len(nets) == 3:
        optimizers.append(torch.optim.Adam(nets[1].parameters(), lr=config["critic_learning_rate"]))
    if saved is not None:
        for optimizer, state in zip(optimizers, saved["optimizers"], strict=True):
            optimizer.load_state_dict(state)
    segments, keys, _ = load_data(args.archive)
    train_prompts = load_prompts(None, "train", segments, keys)
    valid_prompts = load_prompts(None, "valid", segments, keys)
    save_json(output / "config.json", {"config": config, "metadata": metadata,
                                       "train_prompts": len(train_prompts),
                                       "valid_prompts": len(valid_prompts)})
    start = time.monotonic()

    def payload(full):
        result = {"format_version": 1, "algorithm": "psi", "encoding": ENCODING,
                  "model_config": config["model_config"], "model_state": online.state_dict(),
                  "prior_state": prior.state_dict(), "config": config, "metadata": metadata,
                  "iteration": iteration, "frames": frames, "updates": updates}
        if full:
            result.update({"target_state": nets[-1].state_dict(),
                           "optimizers": [o.state_dict() for o in optimizers],
                           **({"critic_state": nets[1].state_dict()} if len(nets) == 3 else {}),
                           "replay": replay.state_dict(), "history": history,
                           "best_objective": best,
                           "numpy_rng": json.dumps(rng.bit_generator.state),
                           "torch_rng": torch.get_rng_state()})
        return result

    def assess(diagnostic):
        nonlocal best
        result = evaluate(online, prior, valid_prompts, config["eval_count"], config["eval_seed"],
                          rewards, config["c"])
        summary = result["summary"]
        history.append({"iteration": iteration, "frames": frames, "updates": updates,
                        "kl_coef": config["c"], "elapsed_seconds": time.monotonic() - start,
                        **summary, "training": diagnostic})
        improved = summary["objective"] > best
        if improved:
            best = summary["objective"]
            save_checkpoint(output / "best.pt", payload(True))
        save_checkpoint(output / "last.pt", payload(True))
        (output / "snapshots").mkdir(exist_ok=True)
        torch.save(payload(False), output / "snapshots" / f"iter_{iteration:04d}.pt")
        save_json(output / "history.json", history)
        print(json.dumps({"eval": True, "iteration": iteration, "frames": frames,
                          "music_reward": round(summary["music_reward"], 3),
                          "objective": round(summary["objective"], 3),
                          "kl": round(summary["kl"], 4), "entropy": round(summary["entropy"], 4),
                          "best": improved}), flush=True)

    print(f"Psi learning ({config['parameterization']}) on {device}; "
          f"prior={metadata['prior_path']}; c={config['c']}, "
          f"gamma={config['gamma']}; {len(train_prompts)} train / {len(valid_prompts)} valid "
          "prompts", flush=True)
    diagnostic = {}
    try:
        if not history:
            assess({})
        while iteration < config["iterations"]:
            chosen = [train_prompts[i] for i in rng.integers(len(train_prompts), size=config["episodes"])]
            uniforms = rng.random((config["episodes"], GENERATED_FRAMES))
            out, envs = rollout(online, prior, chosen, uniforms, rewards)
            replay.add(out["tokens"], out["music"], out["log_prior"])
            iteration += 1
            frames += config["episodes"] * GENERATED_FRAMES
            logs = []
            if len(replay) >= config["warmup_episodes"]:
                if len(nets) == 3 and config["value_scale"] is None:
                    # Soft values while the policy is still the prior: E[log p_prior - log pi]
                    # is 0, so they are the discounted music returns / c. Fixed from here on.
                    returns = discounted_returns(replay.music[:len(replay)] / config["c"],
                                                 config["gamma"])
                    config["value_scale"] = [float(returns.mean()), float(returns.std())]
                    save_json(output / "config.json", {"config": config, "metadata": metadata,
                                                       "train_prompts": len(train_prompts),
                                                       "valid_prompts": len(valid_prompts)})
                    print(json.dumps({"value_scale": config["value_scale"]}), flush=True)
                for _ in range(config["updates_per_iteration"]):
                    batch = replay.sample(config["batch_episodes"], rng, out["tokens"].device)
                    logs.append(psi_update(nets, optimizers, batch, config["c"], config["gamma"],
                                           config["target_rate"], config["max_grad_norm"],
                                           config["huber_delta"], config["value_scale"]))
                    updates += 1
            diagnostic = {"music_reward": float(np.mean([e.metrics()["music_reward"] for e in envs])),
                          "kl": float(out["kl"].mean()), "kl_coef": config["c"],
                          "entropy": float(out["entropy"].mean()), "replay": len(replay),
                          "updates": updates,
                          **{k: float(np.mean([x[k] for x in logs])) if logs else None
                             for k in ("loss", "grad_norm", "td_abs", "psi_taken", "psi_target")}}
            line = {"iteration": iteration, "frames": frames, **diagnostic,
                    "elapsed_s": round(time.monotonic() - start, 1)}
            with open(output / "train_log.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                              for k, v in line.items()}), flush=True)
            if iteration % config["eval_every"] == 0 or iteration == config["iterations"]:
                assess(diagnostic)
        save_json(output / "status.json", {"status": "complete", "iteration": iteration,
                                          "frames": frames, "updates": updates,
                                          "best_objective": best})
    except (Exception, KeyboardInterrupt) as error:
        save_checkpoint(output / "interrupted.pt", payload(True))
        save_json(output / "failure.json", {"iteration": iteration, "frames": frames,
                                           "error": repr(error), "last_training": diagnostic})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train")
    p.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    p.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-memory-fraction", type=float)
    p.add_argument("--output-dir", type=Path, default=ROOT / "runs/psi_seed42")
    p.add_argument("--resume", type=Path, help="Defaults to OUTPUT_DIR/last.pt if present")
    p.add_argument("--iterations", type=int, default=600,
                   help="600 x 128 episodes = 76,800, the same budget as PPO v4")
    p.add_argument("--episodes", type=int, default=128, help="New episodes per iteration")
    p.add_argument("--updates", type=int, default=32, help="Psi updates per iteration")
    p.add_argument("--batch-episodes", type=int, default=32,
                   help="Episodes per update; each contributes all 128 generated frames")
    p.add_argument("--parameterization", choices=("dueling", "plain"), default="dueling",
                   help="dueling: Psi = V(s) + log pi(a|s); plain: Psi = logits (see module doc)")
    p.add_argument("--critic-learning-rate", type=float, default=3e-4)
    p.add_argument("--c", type=float, default=1.0, help="Fixed KL weight: reward / c - KL")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--target-rate", type=float, default=0.01,
                   help="Target network interpolation toward online, per update")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--huber-delta", type=float, default=1.0)
    p.add_argument("--replay-capacity", type=int, default=2048, help="Episodes")
    p.add_argument("--warmup-episodes", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=50, help="Iterations")
    p.add_argument("--eval-count", type=int, default=256)
    p.add_argument("--reward-config", type=Path, help="JSON overriding RewardConfig fields")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
