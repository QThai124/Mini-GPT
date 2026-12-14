import unittest

from data.wiki_mt_check import (
    auc,
    cell_of,
    excerpt,
    features,
    fit_logistic,
    predict,
    rate,
    recall_threshold,
    stratified,
    tier_of,
    weighted_rates,
    wilson,
)


class TextTests(unittest.TestCase):
    def test_excerpt(self):
        self.assertEqual(excerpt("ngắn gọn", limit=20), "ngắn gọn")
        self.assertEqual(excerpt("một hai ba bốn năm", limit=12), "một hai ba")
        self.assertEqual(excerpt("abcdefghij", limit=4), "abcd")

    def test_tiers(self):
        self.assertEqual([tier_of(p) for p in (0, 1, 4, 5, 19, 20, 900)], [0, 1, 1, 2, 2, 3, 3])

    def test_features(self):
        native = features("Hà Nội là thủ đô của Việt Nam. Thành phố có nhiều hồ đẹp.")
        calque = features("Nó được xây dựng bởi the city of Hanoi. Nó là một in the world.")
        self.assertEqual(native["english"], 0)
        self.assertGreater(calque["english"], 0.2)
        self.assertGreater(calque["no_pronoun"], 0)
        self.assertEqual(calque["passive_by"], 0.5)
        self.assertGreater(calque["ascii_long"], native["ascii_long"])


class SampleTests(unittest.TestCase):
    def test_stratified_round_robin(self):
        index = {f"a{i}": {"popularity": 0, "vietnam": False, "stub": None} for i in range(5)}
        index["b0"] = {"popularity": 30, "vietnam": True, "stub": "species"}
        chosen = stratified(index, 4, "seed")
        self.assertEqual(len(chosen), 4)
        self.assertIn("b0", chosen)
        self.assertEqual(chosen, stratified(index, 4, "seed"))
        self.assertEqual(sorted(stratified(index, 10, "seed")), sorted(index))

    def test_cell_of(self):
        self.assertEqual(cell_of({"popularity": 7, "vietnam": True, "stub": "commune"}), "tier2/vn1/stub1")
        self.assertEqual(cell_of({"popularity": 0, "vietnam": False, "stub": None}), "tier0/vn0/stub0")


class MeasureTests(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(auc([3, 4], [1, 2]), 1.0)
        self.assertEqual(auc([1], [1]), 0.5)
        self.assertIsNone(auc([], [1]))

    def test_wilson_and_rate(self):
        self.assertEqual(wilson(0, 10), [0.0, 0.2775])
        self.assertIsNone(wilson(0, 0))
        self.assertEqual(rate(3, 4)["rate"], 0.75)

    def test_recall_threshold(self):
        scores, targets = [0.9, 0.8, 0.7, 0.1], [True, True, False, True]
        self.assertEqual(recall_threshold(scores, targets, 0.5), 0.8)
        self.assertEqual(recall_threshold(scores, targets, 1.0), 0.1)

    def test_logistic_orders_scores(self):
        rows = [[x, 1.0] for x in (0, 1, 2, 3, 4, 5, 6, 7)]
        targets = [0, 0, 0, 1, 0, 1, 1, 1]
        model = fit_logistic(rows, targets)
        scores = predict(model, rows)
        self.assertEqual(scores, sorted(scores))
        self.assertLess(scores[0], 0.5)
        self.assertGreater(scores[-1], 0.5)

    def test_weighted_rates(self):
        cells = {"tier0/vn0/stub0": {"articles": 100, "chars": 0}, "tier0/vn1/stub0": {"articles": 10, "chars": 0}}
        rows = [
            {"popularity": 0, "vietnam": False, "stub": None, "label": "mt", "chars": 100},
            {"popularity": 0, "vietnam": False, "stub": None, "label": "clean", "chars": 300},
            {"popularity": 0, "vietnam": True, "stub": None, "label": "clean", "chars": 200},
        ]
        result = weighted_rates(rows, [True, False, False], cells)
        self.assertEqual(
            result["articles"],
            {"mt_share_before": 0.4545, "dropped_share": 0.4545, "mt_share_after": 0.0, "mt_removed_share": 1.0},
        )
        self.assertEqual(result["chars"]["mt_share_before"], 0.2273)
        self.assertEqual(weighted_rates(rows, [False] * 3, cells)["chars"]["mt_removed_share"], 0.0)


if __name__ == "__main__":
    unittest.main()
