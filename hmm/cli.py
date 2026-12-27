from __future__ import annotations
import argparse
import json
from .model import HiddenMarkovModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode a sequence with a supervised hidden Markov model")
    parser.add_argument("--observations", nargs="+", default=["walk", "shop", "clean"])
    args = parser.parse_args()
    observations = [["walk", "shop", "clean"], ["walk", "walk", "clean"], ["shop", "clean", "walk"]]
    states = [["sunny", "rainy", "rainy"], ["sunny", "sunny", "rainy"], ["rainy", "rainy", "sunny"]]
    model = HiddenMarkovModel().fit(observations, states)
    decoding = model.viterbi(args.observations)
    print(json.dumps({"observations": args.observations, "decoded_states": decoding.states, "viterbi_log_probability": decoding.log_probability, "sequence_log_probability": model.forward_log_probability(args.observations)}, indent=2))


if __name__ == "__main__":
    main()
