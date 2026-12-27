# Hidden Markov Sequence Model

A dependency-free Python discrete hidden Markov model implemented from scratch. It estimates start, transition, and emission probabilities from labeled sequences, computes sequence likelihood with the forward algorithm, and infers the most likely hidden-state path with Viterbi decoding.

## Why this project

The existing portfolio includes text generation with a Markov model, forecasting, Gaussian processes, Kalman filtering, classification, ensembles, clustering, reinforcement learning, and monitoring. This project adds probabilistic sequence modeling: hidden states explain visible observations over time.

## Quick start

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python -m hmm.cli --observations walk shop clean
```

The demo learns a tiny weather/activity model and prints the decoded hidden states and log probabilities.

## Methodology

Supervised fitting counts initial states, state transitions, and state-to-observation emissions with additive smoothing. The forward algorithm sums the probability of all possible hidden paths in log space for numerical stability. Viterbi instead keeps only the highest-scoring predecessor at every step and backtracks the best complete path.

## Limitations

This educational model assumes discrete observations and states, first-order transitions, and labeled training paths. It does not implement Baum-Welch unsupervised learning, continuous emissions, or higher-order dependencies. Those are natural extensions for speech, activity, and biological-sequence modeling.

## Project structure

```text
hmm/model.py       supervised HMM fitting, forward likelihood, Viterbi decoding
hmm/cli.py         command-line decoding demo
examples/weather.txt       tiny sequence example
tests/test_model.py        five unit tests
```

MIT licensed. No third-party runtime dependencies.
