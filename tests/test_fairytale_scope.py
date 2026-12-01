import unittest
from data.fairytale_scope import source_eligible, story_groups


def story(title, text, kind='Truyện cổ tích Việt Nam', url=None):
    return dict(title=title, content=text,
                metadata=dict(type=kind, url=url or 'https://truyencotich.top/doc-truyen/'+title))


class FairytaleScopeTests(unittest.TestCase):
    def test_repository_or_title_name_does_not_establish_genre(self):
        self.assertFalse(source_eligible(story('Cổ tích tình yêu', 'Một đoạn văn.', 'Quà tặng cuộc sống')))
        self.assertTrue(source_eligible(story('Cây khế', 'Một đoạn văn.')))
        self.assertFalse(source_eligible(story('Cây khế', 'Một đoạn văn.', url='https://unverified.invalid/doc-truyen/a')))

    def test_duplicate_connections_are_transitive_and_order_independent(self):
        rows = [story('Cây khế', 'a b'), story('Truyện cổ tích Cây Khế', 'c d'),
                story('Một bản khác', 'd e'), story('Chuyện khác', 'z')]
        groups = story_groups(rows, lambda text: text.split())
        self.assertEqual(len(set(groups[:3])), 1)
        self.assertNotEqual(groups[2], groups[3])
        reordered = story_groups(list(reversed(rows)), lambda text: text.split())
        self.assertEqual(groups, list(reversed(reordered)))

    def test_missing_metadata_is_not_accepted(self):
        self.assertFalse(source_eligible(dict(title='Cổ tích', content='x')))


if __name__ == '__main__':
    unittest.main()
