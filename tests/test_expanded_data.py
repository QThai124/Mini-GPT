import unittest

from data.prepare_expanded_dataset import clean_prose, paragraph_hashes, split_connected


class ExpandedDataTests(unittest.TestCase):
    def test_reference_tail_and_duplicate_paragraph_removed(self):
        parts = [
            (f"Đoạn văn {i} giải thích một chủ đề khoa học bằng nhiều câu có nội dung rõ ràng. " * 6) for i in range(4)
        ]
        clean = clean_prose("\n\n".join(parts + [parts[0], "Tham khảo", "Nội dung không được giữ lại."]))
        self.assertIsNotNone(clean)
        self.assertNotIn("không được giữ", clean)
        self.assertEqual(clean.count(parts[0].strip()), 1)
        self.assertIsNone(clean_prose("Một câu ngắn."))

    def test_shared_paragraphs_and_templates_cannot_cross_splits(self):
        rows = []
        for i in range(120):
            tag = chr(65 + i // 26) + chr(65 + i % 26)
            parts = [
                f"Chủ đề mã {tag} mục {j}: " + ("đây là văn bản giải thích có nhiều thông tin và mô tả độc lập. " * 8)
                for j in range(4)
            ]
            rows.append(
                {"id": str(i), "title": f"Chủ đề {i}", "text": "\n\n".join(parts), "url": f"https://example.org/{i}"}
            )
        shared = "Một đoạn thông tin được tái sử dụng giữa hai bài riêng biệt. " * 8
        rows[0]['text'] += '\n\n' + shared
        rows[1]['text'] += '\n\n' + shared
        result, audit = split_connected(rows)
        self.assertTrue(all(result.values()))
        owners = {r['id']: name for name, part in result.items() for r in part}
        self.assertEqual(owners['0'], owners['1'])
        sets = {name: set().union(*(paragraph_hashes(r['text']) for r in part)) for name, part in result.items()}
        self.assertFalse(sets['train'] & sets['val'])
        self.assertFalse(sets['train'] & sets['test'])
        self.assertEqual(audit['shared_normalized_paragraphs_ge160_across_splits'], 0)


if __name__ == '__main__':
    unittest.main()
