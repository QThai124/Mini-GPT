import unittest
from data.source_groups import SourceGroups


class SourceGroupsTests(unittest.TestCase):
    def test_transitive_versions_propagate_protection(self):
        groups = SourceGroups()
        for keys in [[('url', 'a'), ('title', 'first')],
                     [('url', 'b'), ('title', 'second')],
                     [('url', 'a'), ('title', 'second')],
                     [('body', 'unique')]]:
            groups.add(keys)
        self.assertEqual(groups.groups(), {0: [0, 1, 2], 3: [3]})
        protected = {1}
        excluded = {i for members in groups.groups().values()
                    if protected.intersection(members) for i in members}
        self.assertEqual(excluded, {0, 1, 2})

    def test_missing_keys_do_not_link_unrelated_sources(self):
        groups = SourceGroups()
        groups.add([None, ('title', 'one')])
        groups.add([None, ('title', 'two')])
        groups.add([('body', 'one')])
        self.assertEqual(len(groups.groups()), 3)


if __name__ == '__main__':
    unittest.main()
