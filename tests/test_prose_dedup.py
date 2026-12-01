import unittest
from data.prose_dedup import admit_groups


class ProseDedupTests(unittest.TestCase):
    def test_paragraph_layout_does_not_hide_duplicate_text(self):
        old=[dict(text='Mẹ về nhà.\nCon đang đọc sách.')]
        kept,rejected=admit_groups(old,[('copy',[dict(text='Mẹ về nhà. Con đang đọc sách.')])])
        self.assertEqual(kept,[]);self.assertEqual(rejected,['copy'])

    def test_rejected_group_does_not_reserve_its_other_content(self):
        old=[dict(text='Mẹ về nhà.')]
        fresh=dict(text='Con đang đọc sách.')
        kept,rejected=admit_groups(old,[('bad',[fresh,dict(text='Mẹ về nhà.')]),('good',[fresh])])
        self.assertEqual(kept,[fresh]);self.assertEqual(rejected,['bad'])

    def test_duplicate_within_new_groups_excludes_whole_later_group(self):
        row=dict(text='Họ cùng nhau đi dạo trong vườn.')
        kept,rejected=admit_groups([], [('one',[row]),('two',[row,dict(text='Trời đang nắng.')])])
        self.assertEqual(kept,[row]);self.assertEqual(rejected,['two'])

    def test_existing_duplicates_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'Existing corpus'):
            admit_groups([dict(text='Một câu.'),dict(text='Một câu.')],[])


if __name__=='__main__':unittest.main()
