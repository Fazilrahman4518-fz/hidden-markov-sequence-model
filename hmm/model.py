"""Discrete hidden Markov model with supervised fitting and Viterbi decoding."""
from __future__ import annotations
from dataclasses import dataclass
import math
from collections import Counter
from typing import Sequence


@dataclass(frozen=True)
class Decoding:
    states: tuple[str, ...]
    log_probability: float


class HiddenMarkovModel:
    """A first-order discrete HMM with add-alpha smoothing."""

    def __init__(self, smoothing: float = 0.1) -> None:
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.smoothing = smoothing
        self.states_: tuple[str, ...] = ()
        self.observations_: tuple[str, ...] = ()
        self.start_: dict[str, float] = {}
        self.transition_: dict[str, dict[str, float]] = {}
        self.emission_: dict[str, dict[str, float]] = {}

    @staticmethod
    def _normalize(counts: dict[str, float]) -> dict[str, float]:
        total = sum(counts.values())
        return {key: value / total for key, value in counts.items()}

    def fit(self, sequences: Sequence[Sequence[str]], state_sequences: Sequence[Sequence[str]]) -> "HiddenMarkovModel":
        if not sequences or len(sequences) != len(state_sequences) or any(not obs or len(obs) != len(states) for obs, states in zip(sequences, state_sequences)):
            raise ValueError("observation and state sequences must be non-empty and have matching lengths")
        self.states_ = tuple(sorted({state for states in state_sequences for state in states}))
        self.observations_ = tuple(sorted({observation for sequence in sequences for observation in sequence}))
        if not self.states_ or not self.observations_:
            raise ValueError("sequences must contain states and observations")
        alpha = self.smoothing
        start_counts = {state: alpha for state in self.states_}
        transition_counts = {state: {next_state: alpha for next_state in self.states_} for state in self.states_}
        emission_counts = {state: {observation: alpha for observation in self.observations_} for state in self.states_}
        for observations, states in zip(sequences, state_sequences):
            start_counts[states[0]] += 1
            for observation, state in zip(observations, states):
                emission_counts[state][observation] += 1
            for state, next_state in zip(states, states[1:]):
                transition_counts[state][next_state] += 1
        self.start_ = self._normalize(start_counts)
        self.transition_ = {state: self._normalize(counts) for state, counts in transition_counts.items()}
        self.emission_ = {state: self._normalize(counts) for state, counts in emission_counts.items()}
        return self

    def _check_observations(self, observations: Sequence[str]) -> None:
        if not self.states_:
            raise ValueError("fit must be called before inference")
        if not observations:
            raise ValueError("observations must be non-empty")
        unknown = set(observations) - set(self.observations_)
        if unknown:
            raise ValueError(f"unknown observations: {sorted(unknown)}")

    def forward_log_probability(self, observations: Sequence[str]) -> float:
        self._check_observations(observations)
        scores = {state: math.log(self.start_[state]) + math.log(self.emission_[state][observations[0]]) for state in self.states_}
        for observation in observations[1:]:
            next_scores = {}
            for state in self.states_:
                candidates = [scores[previous] + math.log(self.transition_[previous][state]) for previous in self.states_]
                maximum = max(candidates)
                log_sum = maximum + math.log(sum(math.exp(value - maximum) for value in candidates))
                next_scores[state] = log_sum + math.log(self.emission_[state][observation])
            scores = next_scores
        maximum = max(scores.values())
        return maximum + math.log(sum(math.exp(value - maximum) for value in scores.values()))

    def viterbi(self, observations: Sequence[str]) -> Decoding:
        self._check_observations(observations)
        scores = {state: math.log(self.start_[state]) + math.log(self.emission_[state][observations[0]]) for state in self.states_}
        backpointers: list[dict[str, str]] = []
        for observation in observations[1:]:
            next_scores, pointers = {}, {}
            for state in self.states_:
                previous = max(self.states_, key=lambda candidate: scores[candidate] + math.log(self.transition_[candidate][state]))
                next_scores[state] = scores[previous] + math.log(self.transition_[previous][state]) + math.log(self.emission_[state][observation])
                pointers[state] = previous
            scores, backpointers = next_scores, backpointers + [pointers]
        final_state = max(self.states_, key=scores.get)
        path = [final_state]
        for pointers in reversed(backpointers):
            path.append(pointers[path[-1]])
        path.reverse()
        return Decoding(tuple(path), scores[final_state])
