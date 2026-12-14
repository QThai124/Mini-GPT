"""Lục bát form checks accept classical couplets and reject ordinary prose."""

import json
import tempfile
import unittest
from pathlib import Path

from evaluate.luc_bat import (
    check_couplet,
    close_rime,
    eight_from_continuation,
    level,
    read_pairs,
    read_records,
    rime,
    split_rime,
    summarise,
    syllables,
    tone,
)

# Opening couplets of Truyện Kiều (Nguyễn Du), public domain.
KIEU = [
    ('Trăm năm trong cõi người ta,', 'Chữ tài chữ mệnh khéo là ghét nhau.'),
    ('Trải qua một cuộc bể dâu,', 'Những điều trông thấy mà đau đớn lòng.'),
    ('Lạ gì bỉ sắc tư phong,', 'Trời xanh quen thói má hồng đánh ghen.'),
]


class LucBatTests(unittest.TestCase):
    def test_syllables_ignore_punctuation_and_case(self):
        self.assertEqual(syllables('Chữ tài, chữ mệnh — khéo là!'), ['chữ', 'tài', 'chữ', 'mệnh', 'khéo', 'là'])
        self.assertEqual(syllables('Năm 2026 nhà ở'), ['năm', '2026', 'nhà', 'ở'])

    def test_tones(self):
        self.assertEqual(
            [tone(w) for w in ('ta', 'là', 'lá', 'lả', 'lã', 'lạ')], [None, 'huyền', 'sắc', 'hỏi', 'ngã', 'nặng']
        )
        self.assertEqual([level(w) for w in ('ta', 'là', 'cõi', 'mệnh', 'ông', 'ổng')], list('BBTTBT'))
        # Two tone marks is not valid orthography: neither bằng nor trắc.
        self.assertEqual((tone('ngườị'), level('ngườị')), ('invalid', 'X'))
        result = check_couplet('Trăm năm trong cõi ngườị ta,', KIEU[0][1])
        self.assertEqual(result['malformed'], ['ngườị'])
        self.assertTrue(result['passed'])  # syllable 5 is free, so the couplet still keeps its form
        self.assertFalse(check_couplet('Trăm ngườị trong cõi người ta,', KIEU[0][1])['tones_ok'])

    def test_rime_removes_onset_and_tone(self):
        cases = {
            'nghiêng': 'iêng',
            'nhau': 'au',
            'quê': 'ê',
            'gì': 'i',
            'gìn': 'in',
            'gia': 'a',
            'giữa': 'ưa',
            'trường': 'ương',
            'ăn': 'ăn',
            'uống': 'uông',
            'đau': 'au',
            'khuya': 'uya',
        }
        self.assertEqual({w: rime(w) for w in cases}, cases)

    def test_close_rime_merges_traditional_close_rhymes(self):
        self.assertEqual(close_rime('dâu'), close_rime('đau'))
        self.assertEqual(close_rime('phong'), close_rime('hồng'))
        self.assertEqual(close_rime('hoa'), close_rime('ta'))
        self.assertEqual(close_rime('thuyền'), close_rime('tiền'))
        for left, right in (
            ('đênh', 'sinh'),
            ('đường', 'vàng'),
            ('vui', 'thòi'),
            ('đùng', 'sông'),
            ('người', 'tài'),
            ('chờ', 'thừa'),
        ):
            self.assertEqual(close_rime(left), close_rime(right), (left, right))
        self.assertEqual(split_rime('muốn'), ('uô', 'n'))  # uô is a nucleus, not a glide
        self.assertEqual(split_rime('khoai'), ('a', 'i'))
        self.assertEqual(split_rime('kia'), ('ia', ''))
        for left, right in (('ta', 'tan'), ('nhau', 'nhà'), ('ta', 'đi'), ('ngồi', 'tài'), ('sinh', 'sông')):
            self.assertNotEqual(close_rime(left), close_rime(right), (left, right))

    def test_classical_couplets_pass(self):
        for six, eight in KIEU:
            result = check_couplet(six, eight)
            self.assertTrue(result['passed'], (six, eight, result))
        self.assertTrue(check_couplet(*KIEU[0])['rhyme_strict'])
        self.assertFalse(check_couplet(*KIEU[1])['rhyme_strict'])  # dâu/đau rhyme only leniently

    def test_each_rule_can_fail(self):
        six, eight = KIEU[0]
        length = check_couplet(six, 'Chữ tài chữ mệnh khéo là ghét nhau lắm.')
        self.assertFalse(length['length_ok'] or length['passed'])
        tones = check_couplet(six, 'Chữ tài chữ mệnh khéo lắm ghét nhau.')  # syllable 6 trắc
        self.assertTrue(tones['length_ok'])
        self.assertFalse(tones['tones_ok'] or tones['passed'])
        rhyme = check_couplet(six, 'Chữ tài chữ mệnh khéo cho ghét nhau.')
        self.assertTrue(rhyme['tones_ok'])
        self.assertFalse(rhyme['rhyme_lenient'] or rhyme['passed'])
        prose = check_couplet('Theo Sở Y tế Hà Nội,', 'số ca mắc sốt xuất huyết tăng trong tuần qua.')
        self.assertFalse(prose['passed'])

    def test_generation_results_and_copies(self):
        self.assertEqual(
            eight_from_continuation('\n  Chữ tài chữ mệnh khéo là ghét nhau.\nTrải qua'),
            'Chữ tài chữ mệnh khéo là ghét nhau.',
        )
        self.assertEqual(eight_from_continuation(' \n '), '')
        with tempfile.TemporaryDirectory() as folder:
            generated = Path(folder) / 'samples.json'
            generated.write_text(
                json.dumps(
                    [
                        {'prompt': KIEU[0][0], 'continuation': '\nChữ tài chữ mệnh khéo là ghét nhau.'},
                        {'prompt': KIEU[1][0], 'continuation': ' rồi một hôm anh ấy đi làm muộn'},
                    ],
                    ensure_ascii=False,
                ),
                encoding='utf-8',
            )
            pairs = read_pairs(generated)
            couplets = Path(folder) / 'pairs.jsonl'
            couplets.write_text(
                '\n'.join(json.dumps({'six': s, 'eight': e}, ensure_ascii=False) for s, e in KIEU), encoding='utf-8'
            )
            self.assertEqual(read_pairs(couplets), KIEU)
            stanzas = Path(folder) / 'stanzas.jsonl'
            stanzas.write_text(
                json.dumps({'id': 'k1', 'text': '\n'.join(KIEU[0])}, ensure_ascii=False), encoding='utf-8'
            )
            self.assertEqual(read_records(stanzas), [{'id': 'k1', 'six': KIEU[0][0], 'eight': KIEU[0][1]}])
            stanzas.write_text(json.dumps({'id': 'k2', 'text': KIEU[0][0]}, ensure_ascii=False), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'k2'):
                read_records(stanzas)
        summary = summarise(pairs, training_lines=['Chữ tài, chữ mệnh khéo là ghét nhau'])
        self.assertEqual((summary['pairs'], summary['passed'], summary['copied']), (2, 0.5, 0.5))
        self.assertEqual(summary['rows'][1]['eight_syllables'], 8)
        self.assertFalse(summary['rows'][1]['passed'])
        self.assertIsNone(summarise([])['passed'])


if __name__ == '__main__':
    unittest.main()
