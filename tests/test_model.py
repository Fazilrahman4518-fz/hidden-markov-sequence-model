import unittest
from hmm import HiddenMarkovModel


class HMMTests(unittest.TestCase):
    def setUp(self):
        self.observations = [["walk", "shop", "clean"], ["walk", "walk", "clean"], ["shop", "clean", "walk"]]
        self.states = [["sunny", "rainy", "rainy"], ["sunny", "sunny", "rainy"], ["rainy", "rainy", "sunny"]]
        self.model = HiddenMarkovModel().fit(self.observations, self.states)

    def test_probabilities_are_normalized(self):
        self.assertAlmostEqual(sum(self.model.start_.values()), 1.0)
        for row in self.model.transition_.values():
            self.assertAlmostEqual(sum(row.values()), 1.0)
        for row in self.model.emission_.values():
            self.assertAlmostEqual(sum(row.values()), 1.0)

    def test_viterbi_returns_one_state_per_observation(self):
        decoding = self.model.viterbi(["walk", "shop", "clean"])
        self.assertEqual(len(decoding.states), 3)
        self.assertTrue(all(state in self.model.states_ for state in decoding.states))
        self.assertLess(decoding.log_probability, 0)

    def test_forward_probability_is_finite(self):
        value = self.model.forward_log_probability(["walk", "clean"])
        self.assertLess(value, 0)

    def test_smoothing_handles_unseen_training_transition(self):
        model = HiddenMarkovModel(smoothing=0.5).fit([["a", "b"]], [["one", "two"]])
        self.assertGreater(model.transition_["two"]["one"], 0)

    def test_rejects_invalid_inference(self):
        with self.assertRaises(ValueError):
            HiddenMarkovModel().viterbi(["walk"])
        with self.assertRaises(ValueError):
            self.model.viterbi(["unknown"])
        with self.assertRaises(ValueError):
            self.model.fit([["a"]], [["one", "two"]])


if __name__ == "__main__":
    unittest.main()
