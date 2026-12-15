# RL-Midterm: Sequence Tutor for melody and two-voice harmony

A supervised LSTM prior is fine-tuned with RL under music-theory rewards, with a KL
penalty that keeps it close to the prior.

| Directory | Data | Prior | RL |
|---|---|---|---|
| [`monophonic/`](monophonic/README.md) | Hooktheory melodies (MIDI) | NoteRNN LSTM (`checkpoints/mle_256.pt`) | Psi learning |
| [`polyphonic/`](polyphonic/README.md) | Bach chorales, soprano + bass | Two-voice LSTM (`checkpoints/bach_prior_seed42.pt`) | PPO and Psi learning |

Each directory is self-contained: run its scripts from inside it.

## Polyphonic results (1,000 test prompts)

| | Prior | PPO | Psi |
|---|---|---|---|
| Music reward | 187.6 | **271.1** | 246.9 |
| KL to prior per frame | 0 | 0.20 | 0.23 |

- Listen: `polyphonic/samples/`
- Plots: `polyphonic/plots/`
- Reward list: `polyphonic/slides/reward_rules.pdf`
