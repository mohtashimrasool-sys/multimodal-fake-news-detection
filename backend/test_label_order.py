"""Regression tests for the dataset-to-API boundary."""
import unittest

import torch

import config


class LabelOrderTest(unittest.TestCase):
    def test_all_dataset_ids(self):
        raw = torch.eye(6)
        scores = config.fakeddit_logits_to_app(raw)
        self.assertEqual([config.CLASS_NAMES[i] for i in scores.argmax(1).tolist()],
                         ["True", "Satire/Parody", "False Connection", "Imposter Content",
                          "Manipulated Content", "Misleading Content"])
        self.assertTrue(torch.equal(raw, scores[:, config.FAKEDDIT_TO_APP]))

    def test_preserve_confidence(self):
        logits = torch.tensor([[0., 1., 6., 3., 2., 4.]])
        scores = config.fakeddit_logits_to_app(logits)
        self.assertEqual(scores.argmax(1).item(), 4)
        torch.testing.assert_close(logits.softmax(1).amax(1), scores.softmax(1).amax(1))


if __name__ == "__main__":
    unittest.main()
