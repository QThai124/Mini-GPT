import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from data.build_instruction_eval_w4 import OLD_QUESTIONS, TEST_TEMPLATES, VAL_TEMPLATES, take
from data.prepare_robust_instruction_dataset import TEST_TEMPLATES as ROBUST_TEST
from data.prepare_robust_instruction_dataset import TRAIN_TEMPLATES as ROBUST_TRAIN
from data.prepare_robust_instruction_dataset import VAL_TEMPLATES as ROBUST_VAL
from evaluate.instruction import category_match, definition_category
from scripts.analysis import compare_instruction_w4 as cmp
from train.common import file_hash


class CategoryTests(unittest.TestCase):
    def test_category_skips_articles_and_classifiers(self):
        self.assertEqual(definition_category('Phở là một món ăn truyền thống của Việt Nam.'), ('món', 'ăn'))
        self.assertEqual(definition_category('Phở là một loại nhạc cụ dân tộc.'), ('nhạc', 'cụ'))
        self.assertEqual(definition_category('Hà Nội là thủ đô của Việt Nam.'), ('thủ', 'đô'))
        self.assertIsNone(definition_category('Không có mệnh đề định nghĩa'))
        self.assertEqual(
            definition_category('MyAnimeList, thường được viết tắt là MAL, là một trang web.'), ('trang', 'web')
        )
        self.assertEqual(
            definition_category('Trịnh Sảng, húy là Tần, hiệu Hối Đường là con thứ của Trịnh Kinh.'), ('con', 'thứ')
        )
        self.assertIsNone(definition_category('Jin Lee-han, tên thật là Kim Hyeon-joong, sinh năm 1978.'))

    def test_match_compares_the_named_kind(self):
        self.assertEqual(category_match('Phở là món ăn của Hàn Quốc.', 'Phở là một món ăn truyền thống.'), 1.0)
        self.assertEqual(category_match('Phở là một loại nhạc cụ.', 'Phở là một món ăn truyền thống.'), 0.0)
        self.assertEqual(category_match('Phở được nấu từ bò.', 'Phở là một món ăn truyền thống.'), 0.0)
        self.assertIsNone(category_match('Phở là món ăn.', 'Không có mệnh đề'))


class SelectionTests(unittest.TestCase):
    def test_templates_are_new(self):
        old = set(ROBUST_TRAIN) | set(ROBUST_VAL) | set(ROBUST_TEST) | set(OLD_QUESTIONS)
        self.assertTrue(set(TEST_TEMPLATES).isdisjoint(old))
        self.assertTrue(set(VAL_TEMPLATES).isdisjoint(old | set(TEST_TEMPLATES)))
        self.assertEqual(len(set(TEST_TEMPLATES)), 8)

    def test_take_respects_quotas_groups_and_taken_ids(self):
        pool = [
            {'article_id': str(i), 'group': f'g{i % 6}', 'category': 'people' if i % 2 else 'general'}
            for i in range(12)
        ]
        taken = {'0'}
        chosen = take(pool, {'general': 2, 'people': 2}, 'salt:', taken)
        self.assertEqual(len(chosen), 4)
        self.assertEqual(len({r['group'] for r in chosen}), 4)
        self.assertNotIn('0', {r['article_id'] for r in chosen})
        self.assertTrue({r['article_id'] for r in chosen} <= taken)
        with self.assertRaises(ValueError):
            take(pool, {'general': 5}, 'salt:', set())


class CompareTests(unittest.TestCase):
    def write(self, path, data):
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        return Path(path)

    def test_lock_then_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.write(root / 'manifest.json', {'version': 'x'})
            runs, fixed = {}, {}
            for label in ('A1', 'A2', 'B'):
                run = root / label
                run.mkdir()
                checkpoint = run / 'last.pt'
                checkpoint.write_bytes(label.encode())
                self.write(
                    run / 'selection-lock.json',
                    {
                        'manifest_sha256': file_hash(manifest),
                        'stop_reason': 'test',
                        'selected': {
                            'checkpoint': str(checkpoint),
                            'sha256': file_hash(checkpoint),
                            'label': 'phase-2-last',
                            'score': 0.5,
                        },
                    },
                )
                runs[label] = run
            fixed['D'] = root / 'd.pt'
            fixed['D'].write_bytes(b'D')
            lock_path = root / 'lock.json'
            cmp.lock(
                Namespace(
                    manifest=manifest,
                    run=[f'{k}={v}' for k, v in runs.items()],
                    checkpoint=[f'D={fixed["D"]}'],
                    candidates=['A1', 'A2'],
                    control='B',
                    reference='D',
                    output=lock_path,
                )
            )
            lock = json.loads(lock_path.read_text(encoding='utf-8'))
            self.assertEqual(len(lock['test_checkpoint_sha256']), 4)

            def evaluation(label, f1):
                rows = []
                for suite in ('known', 'reading', 'pretrain', 'v4only'):
                    for i in range(40):
                        value = f1[suite] if i % 4 else f1[suite] - 0.1
                        rows.append(
                            {
                                'suite': suite,
                                'article_id': f'{suite}{i}',
                                'question_template': 't',
                                'prediction': 'X là món ăn.',
                                'response': ' X là một món ăn.',
                                'scores': {'token_f1': value, 'exact_match': 0.0},
                            }
                        )
                rows.append(
                    {
                        'suite': 'natural',
                        'article_id': 'p',
                        'question_template': None,
                        'prediction': '',
                        'response': None,
                        'scores': None,
                    }
                )
                return self.write(
                    root / f'{label}-test.json',
                    {
                        'split': 'test',
                        'checkpoint_sha256': lock['checkpoints'][label]['sha256'],
                        'manifest_sha256': lock['manifest_sha256'],
                        'results': rows,
                    },
                )

            base = {'known': 0.7, 'reading': 0.8, 'pretrain': 0.2, 'v4only': 0.1}
            better = {**base, 'pretrain': 0.4}
            files = {
                'A1': evaluation('A1', better),
                'A2': evaluation('A2', better),
                'B': evaluation('B', base),
                'D': evaluation('D', base),
            }
            out = root / 'result.json'
            cmp.compare(Namespace(lock=lock_path, eval=[f'{k}={v}' for k, v in files.items()], output=out))
            result = json.loads(out.read_text(encoding='utf-8'))
            self.assertTrue(result['gate']['passed'])
            self.assertEqual(result['means']['A1']['pretrain']['category_match'], 1.0)

            worse = {**better, 'reading': 0.7}
            files['A2'] = evaluation('A2', worse)
            out2 = root / 'result2.json'
            cmp.compare(Namespace(lock=lock_path, eval=[f'{k}={v}' for k, v in files.items()], output=out2))
            gate = json.loads(out2.read_text(encoding='utf-8'))['gate']
            self.assertTrue(gate['G1'])
            self.assertFalse(gate['G2'])
            self.assertFalse(gate['passed'])

    def test_compare_rejects_unlocked_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.write(root / 'manifest.json', {'version': 'x'})
            lock = self.write(
                root / 'lock.json',
                {
                    'manifest': str(manifest),
                    'manifest_sha256': file_hash(manifest),
                    'checkpoints': {'A1': {'sha256': 'a'}},
                    'candidates': ['A1'],
                    'control': 'A1',
                    'reference': 'A1',
                },
            )
            evaluation = self.write(
                root / 'e.json',
                {'split': 'test', 'checkpoint_sha256': 'other', 'manifest_sha256': file_hash(manifest), 'results': []},
            )
            with self.assertRaises(ValueError):
                cmp.compare(Namespace(lock=lock, eval=[f'A1={evaluation}'], output=root / 'r.json'))


if __name__ == '__main__':
    unittest.main()
