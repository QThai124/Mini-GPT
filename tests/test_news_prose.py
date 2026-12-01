import unittest
from data.news_prose import news_source_eligible, reject_article, reject_window, contiguous_windows, normalize_article, source_segments, complete_raw_paragraphs, REPOSITORY, REVISION


class NewsProseTests(unittest.TestCase):
    def test_broader_categories_require_explicit_supported_scope(self):
        row=dict(source=REPOSITORY,source_revision=REVISION,metadata=dict(category='Khoa học công nghệ',publisher='Tuổi Trẻ',url='https://tuoitre.vn/article.htm'))
        self.assertFalse(news_source_eligible(row))
        self.assertTrue(news_source_eligible(row,categories=['Khoa học công nghệ']))
        for categories in [[], 'Khoa học công nghệ', ['generic_novels'], ['Khoa học công nghệ','unknown']]:
            self.assertFalse(news_source_eligible(row,categories=categories))
        row['metadata']['url']='https://tuoitre.vn.attacker.invalid/article.htm'
        self.assertFalse(news_source_eligible(row,categories=['Khoa học công nghệ']))

    def test_publisher_url_revision_and_category_must_agree(self):
        row=dict(source=REPOSITORY,source_revision=REVISION,metadata=dict(category='Đời sống',publisher='Thanh Niên',url='https://thanhnien.vn/article.htm'))
        self.assertTrue(news_source_eligible(row))
        row['metadata']['url']='https://thanhnien.vn.attacker.invalid/article.htm'
        self.assertFalse(news_source_eligible(row))
        row['metadata']['url']='https://user@thanhnien.vn/article.htm'
        self.assertFalse(news_source_eligible(row))
        row['metadata']['url']='https://thanhnien.vn/article.htm';row['source_revision']='different'
        self.assertFalse(news_source_eligible(row))

    def test_windows_are_exact_ordered_slices_and_never_join_around_noise(self):
        text=normalize_article(('Một gia đình cùng nhau chăm sóc khu vườn và nghỉ ngơi dưới bóng cây. '*60)+'Z'*1500+'. '+('Đứa trẻ vui vẻ kể lại câu chuyện vừa đọc cho mẹ nghe. '*20))
        windows=list(contiguous_windows(text))
        self.assertGreater(len(windows),2)
        for start,end,chunk in windows:
            self.assertEqual(chunk,text[start:end]);self.assertLessEqual(len(chunk),1300)
        self.assertTrue(all(a[1]<=b[0] for a,b in zip(windows,windows[1:])))
        self.assertTrue(all('Z'*100 not in x[2] for x in windows))

    def test_observed_extraction_noise_is_rejected(self):
        text=('Người mẹ chăm sóc khu vườn nhỏ, sau đó ngồi đọc sách bên cửa sổ. '
              'Đứa trẻ kể lại những điều vừa học và hỏi mẹ về các loài cây trong vườn. '
              'Hai mẹ con cùng tưới nước, nhặt lá khô rồi dọn dẹp những dụng cụ làm vườn. ')
        self.assertIsNone(reject_window(text.strip()))
        for noise in [' NVCC',' trầnmáy',' TheoSohu',' NGUYỄN VĂN',' 0989.592.388',' Chiropracticở',' 5cửa ôgồm',' Ngoài ra,tuần']:
            self.assertIsNotNone(reject_window(text+noise+'.'))
        self.assertEqual(reject_article('Trúng số hôm nay','a'*600),'lottery')
        self.assertEqual(reject_article('Đi chơi','a'*600+' Freepik'),'stock_photo_listicle')

    def test_raw_boundaries_remove_credits_without_joining_across_them(self):
        raw='Người cha đang chăm sóc ba đứa trẻ.\nNgười cha bế con trước cửa nhà\nPhạm Hữu\nMỗi sáng anh đều dành thời gian trò chuyện với con.\nViệc chăm sóc trẻ\nGia đình luôn giữ giờ giấc sinh hoạt ổn định.'
        full=normalize_article(raw);segments=source_segments(raw)
        self.assertEqual([s[2] for s in segments],[
            'Người cha đang chăm sóc ba đứa trẻ.',
            'Mỗi sáng anh đều dành thời gian trò chuyện với con.',
            'Gia đình luôn giữ giờ giấc sinh hoạt ổn định.'])
        for start,end,text in segments:self.assertEqual(text,full[start:end])
        raw='Họ tìm hiểu về\nchăm sóc cây\ntrước khi trồng vườn mới.\nSau đó họ bắt đầu cùng nhau làm việc.'
        self.assertEqual(source_segments(raw)[0][2],normalize_article(raw))
        raw='New Zealand\nlà một đất nước có nhiều trường đại học.\nHọc sinh có thể đăng ký theo hướng dẫn.'
        self.assertEqual(source_segments(raw)[0][2],normalize_article(raw))
        self.assertEqual(source_segments('Không có xuống dòng.'),[])

    def test_orphan_source_separator_is_rejected_without_rewriting(self):
        paragraph=('Cụ thể, người mẹ chăm sóc khu vườn nhỏ, sau đó ngồi đọc sách bên cửa sổ. '
                   'Đứa trẻ kể lại những điều vừa học và hỏi mẹ về các loài cây trong vườn. '
                   'Hai mẹ con cùng tưới nước, nhặt lá khô rồi dọn dẹp những dụng cụ làm vườn.')
        for prefix in ['. ', ', ', '“... ', ': ']:
            text=prefix+paragraph
            self.assertEqual(reject_window(text),'leading_orphan_punctuation')
            self.assertEqual(list(complete_raw_paragraphs(text)),[])
        self.assertIsNone(reject_window('“'+paragraph+'”'))
        self.assertIsNone(reject_window('- '+paragraph))

    def test_complete_paragraphs_do_not_reassemble_inline_fragments(self):
        paragraph=('Người mẹ chăm sóc khu vườn nhỏ, sau đó ngồi đọc sách bên cửa sổ. '
                   'Đứa trẻ kể lại những điều vừa học và hỏi mẹ về các loài cây trong vườn. '
                   'Hai mẹ con cùng tưới nước, nhặt lá khô rồi dọn dẹp những dụng cụ làm vườn.')
        raw='New Zealand\nlà một quốc gia.\n'+paragraph+'\nChú thích một tấm ảnh\nPhạm Hữu\n'+paragraph
        rows=list(complete_raw_paragraphs(raw));self.assertEqual(len(rows),2)
        flat=normalize_article(raw)
        for start,end,text,line in rows:
            self.assertEqual(text,paragraph);self.assertEqual(text,flat[start:end])


if __name__=='__main__':unittest.main()
