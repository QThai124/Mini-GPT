import unittest
from evaluate.name_induction import paired_name_contexts


class NameInductionTests(unittest.TestCase):
    def test_only_the_earlier_continuation_changes(self):
        prefix=[0,9,4,5,8,8,8,8,8,8,8,8,4]
        a,b=paired_name_contexts(prefix,2,[4,5],20,21,22)
        self.assertEqual(a,[0,9,20,21,8,8,8,8,8,8,8,8,20])
        self.assertEqual(b,[0,9,20,22,8,8,8,8,8,8,8,8,20])
        self.assertEqual(prefix,[0,9,4,5,8,8,8,8,8,8,8,8,4])

    def test_bad_positions_specials_and_confounded_labels_fail(self):
        prefix=[0,9,4,5,8,8,8,8,8,8,8,8,4]
        for args in [(2,[4,5],20,0,22),(2,[4,5],20,8,22),(2,[4,5],20,21,21),
                     (3,[4,5],20,21,22),(2,[4,6],20,21,22),(2,[4,5],4,21,22)]:
            with self.assertRaises(ValueError):paired_name_contexts(prefix,*args)


if __name__=='__main__':unittest.main()
