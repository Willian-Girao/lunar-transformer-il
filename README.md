# Learning to Land: Imitation Learning with a Decoder-Only Transformer

This project explores how a **decoder-only Transformer** can learn to control the [Gymnasium Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/) environment purely through **imitation learning** (IL) from an expert trained with Actor–Critic reinforcement learning (RL).

The trained Transformer is able to **land the spacecraft successfully**, and even **generalizes** when the environment physics (e.g., gravity) are modified!

<figure style="display: inline-block; text-align: center;">
  <p align="center"><img src="data/media/expert_pilot.gif" alt="Expert Pilot" width="75%"></p>
  <p align="center"><i>Figure 1: Expert piloting the lander (R = 276).</i></p>
</figure>

<figure style="display: inline-block; text-align: center;">
  <p align="center"><img src="data/media/transformer_pilot.gif" alt="Transformer Pilot" width="75%"></p>
  <p align="center"><i>Figure 2: Transformer piloting the lander (R = 285).</i></p>
</figure>


## Motivation

Reinforcement learning agents are often **sample-inefficient** and **sensitive to environment changes**. Here, I investigate whether a Transformer trained purely from **expert demonstrations** can:
- Achieve competent control performance; and  
- **Generalize** better than the expert when faced with altered physics.

## Approach Overview

The project pipeline consists of four main stages:

### <span style="color: hotpink;">1. Expert Acquisition</span> :brain:
- A pretrained (on the standard Lunar Lander environment) [actor–critic agent](https://github.com/nikhilbarhate99/Actor-Critic-PyTorch) is used.
- This agent achieves stable landings and serves as the **expert**.

### <span style="color: gray;">2. Data Generation</span> :rocket:
- The expert policy produces 1000 trajectories of `(state, action)` tuples plus the accumulated reward per episode.
- These episodes are padded to get fixed-length episodes, stored and later tokenized into sequences for the Transformer.
- The normalized accumulated rewards are used to weight the losses during training.

### <span style="color: orangered;">3. Transformer Training</span> :robot:
- A **decoder-only Transformer** learns to predict the next action given the previous states and actions.
- Coarse search determines reasonable architectural bounds (e.g., depth, heads, embedding dimension).
- **Hyperparameter optimization (HPO)**:
  - A [coarse grained HPO](./docs/architecture_search.md) is done to select the baseline network architecture.
  - A [finer grained HPO](./docs/nni_hpo.md) is then performed using [NNI](https://nni.readthedocs.io/).

### <span style="color: darkviolet;">4. Evaluation & Generalization</span> :video_game:
- The trained model is compared with the expert in the original environment, where the seeds for environment initialization fall outside the ones used for training data generation.

<p align="center">
  <img src="data/media/pipeline_expanded.svg" alt="Pipeline Diagram" width="750">
  <p align="center"><i>Figure 3: Schematic representation of the imitation learning pipeline.</i></p>
</p>

## Results

Check [here](./docs/baseline_vs_expert.md) for the full comparison between the baseline transformer model vs the expert.

Figure 4 shows the mean rewards (for 10 different environment seeds) and their standard deviations (for the two best transformer models) as the context window (sequence length) during deployment is varied. The best model (ny546) performs on par with the expert.

<figure style="display: inline-block; text-align: center;">
  <p align="center"><img src="results/plots/baseline_vs_expert/baseline-v1_infer_seq_len.svg" alt="Transformer Pilot" width="100%"></p>
  <p align="center"><i>Figure 4: Baseline transformers perform better with smaller context window (relative to the training length, shown in red).</i></p>
</figure>

### Key Insight: Train-Long, Test-Short Improves Robustness

Although the best model was **trained with sequence length = 14**, it achieved **higher returns during deployment** when the inference context was **shortened to 6**.

> **Hypothesis:**  
> Shorter inference contexts act as a *regularizer*, limiting the propagation of compounding errors and reducing the influence of outdated states, possibly mitigating distribution-shift noise common in imitation learning.

This effect parallels known findings in sequence modeling (e.g., *Press et al., 2022; Chen et al., 2021*) but has rarely been examined in control tasks.

## Reproducing the Experiments

```bash
# 0. Generate expert trajectories samples
python scripts/run_expert_data_gen.py --env lunar

# 1. Generate training dataset from expert trajectories
python scripts/run_dataset_gen.py --env lunar

# 2. Train the Transformer
python scripts/run_train_transformer.py

# 3. Evaluate generalization
python scripts/run_test_transformer.py
```

## Repository Structure

The repository is organized as follows:

```
lunar-transformer-il/
├── configs/               # JSON experiment configs
├── docs/                  # Detailed project documentation
├── data/
│   ├── raw/               # Expert episodes
│   └── processed/         # Tokenized sequences
│   └── media/             # Images/GIFs and other used for documentation
├── notebooks/             # Analysis & visualization
├── results/
│   ├── models/            # Saved checkpoints (.pth) and evaluation data (.pkl)
│   └── plots/             # Generated figures
├── scripts/               # Bash / CLI entrypoints
└── src/
    ├── data/              # Handles expert data and transformer dataset generation
    ├── evaluation/        # Evaluation & generalization tests
    ├── hpo/               # Coarse architecture search and NNI HPO
    ├── models/            # Transformer & Actor-Critic architectures
    ├── training/          # Training loops & trainer utilities
    └── utils/             # Logging, plotting, config parsers

```

## Contact

I’m always open to discuss deep-learning research or ML engineering opportunities!

:email: [wsoaresgirao@gmail.com](mailto:wsoaresgirao@gmail.com)

:link: [LinkedIn](https://www.linkedin.com/in/williansg/?originalSubdomain=nl)

:computer: [GitHub](https://github.com/Willian-Girao)