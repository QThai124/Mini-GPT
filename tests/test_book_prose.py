import unittest
from data.book_prose import normalize_book, sentence_windows, reject_book_window
from data.natural_prose_quality import editorial_domain


class BookProseTests(unittest.TestCase):
    def test_windows_preserve_all_contiguous_source(self):
        text = normalize_book(' '.join(f'Câu {i} có nội dung để kiểm tra.' for i in range(150)))
        rows = list(sentence_windows(text))
        self.assertGreater(len(rows), 1)
        cursor = 0
        for start, end, value in rows:
            self.assertEqual(start, cursor)
            self.assertEqual(value, text[start:end].strip())
            cursor = end
        self.assertEqual(cursor, len(text))
        self.assertEqual(' '.join(r[2] for r in rows), text)

    def test_long_unpunctuated_span_is_rejected_not_spliced(self):
        text = 'Có một đoạn rất dài ' * 200
        rows = list(sentence_windows(text.strip()))
        self.assertEqual(len(rows), 1)
        self.assertEqual(reject_book_window(rows[0][2]), 'length')

    def test_metadata_and_masked_words_do_not_enter_training(self):
        body = 'Cô bé mở cửa và bước vào nhà. Mẹ đang ngồi chờ em bên cửa sổ. ' * 8
        self.assertIsNone(reject_book_window(body))
        self.assertEqual(reject_book_window('Tạo ebook: sách. ' + body), 'metadata_or_masked_word')
        self.assertEqual(reject_book_window(body + 'Cuộc **ng độ.'), 'metadata_or_masked_word')

    def test_normalization_and_domain_boundary(self):
        self.assertEqual(normalize_book('Ðọc  sách\n nhé !'), 'Đọc sách nhé!')
        self.assertEqual(editorial_domain('ione.vnexpress.net'), 'vnexpress.net')
        self.assertIsNone(editorial_domain('vnexpress.net.evil.example'))


if __name__ == '__main__': unittest.main()
