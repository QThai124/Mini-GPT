"""Learning-rate selection for the W2 GPT runs."""

import unittest

from scripts.training.run_w2_gpt import run_name, select_rate


class RunW2GptTests(unittest.TestCase):
    def test_lowest_validation_loss_wins(self):
        self.assertEqual(select_rate({3e-5: 2.0, 1e-4: 1.9995, 3e-4: 1.5}), 3e-4)

    def test_near_tie_goes_to_smaller_rate(self):
        self.assertEqual(select_rate({3e-5: 1.5005, 1e-4: 1.5, 3e-4: 1.7}), 3e-5)
        self.assertEqual(select_rate({3e-5: 1.6, 1e-4: 1.5, 3e-4: 1.4995}), 1e-4)

    def test_run_names(self):
        self.assertEqual([run_name(r, 1201) for r in (3e-5, 1e-4, 3e-4)],
                         ['lr3e-05-s1201', 'lr0.0001-s1201', 'lr0.0003-s1201'])


if __name__ == '__main__':
    unittest.main()
