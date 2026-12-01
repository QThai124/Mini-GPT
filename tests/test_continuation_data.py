import unittest
from unittest.mock import patch
import torch
from data.continuation_quality import narrative_segments
from data.prepare_continuation_pilot import grouped_split,strict_rejection
from data.packed_continuation_dataset import PackedContinuationDataset
from data.prepare_continuation_prose import chunks


class ContinuationDataTests(unittest.TestCase):
    def test_packing_has_exact_shift_and_full_batch_budget(self):
        def initialize(obj,*args,**kwargs):
            obj._token_ids=torch.arange(19);obj.context_length=4
        with patch('data.next_token_dataset.NextTokenDataset.__init__',initialize):
            data=PackedContinuationDataset(manifest_path='unused',full_batch_size=3)
        self.assertEqual(len(data),3)
        self.assertEqual(data.target_count,12)
        self.assertEqual(data.dropped_tail_targets,6)
        self.assertTrue(torch.equal(torch.cat([data[i]['targets'] for i in range(3)]),torch.arange(1,13)))
        for i in range(3):self.assertTrue(torch.equal(data[i]['input_ids']+1,data[i]['targets']))
        with self.assertRaises(ValueError):PackedContinuationDataset('val',manifest_path='unused')

    def test_prose_chunks_preserve_order_and_no_spliced_context(self):
        paragraphs=['Đoạn '+str(i)+' có nội dung. '*24 for i in range(8)]
        text='\n\n'.join(paragraphs)
        result=chunks(text)
        self.assertGreater(len(result),1)
        self.assertEqual('\n'.join(result),'\n'.join(p.strip() for p in paragraphs))

    def test_source_and_shared_span_stay_in_one_split(self):
        common=' '.join('word'+str(i) for i in range(40))
        rows=[{'id':'a','source_id':'1','text':'Start.\n'+common},
              {'id':'b','source_id':'2','text':'Different. '+common+' ending.'},
              {'id':'c','source_id':'1','text':'A different translation.'}]
        splits,groups=grouped_split(rows)
        self.assertEqual(groups,1)
        self.assertEqual(sorted(len(v) for v in splits.values()),[0,0,3])

    def test_augmentation_is_contiguous_original_text(self):
        text='First paragraph.\n'+'Đoạn thứ hai có câu đầy đủ. '*12+'\n'+'Một đoạn cuối. '*20
        segments=narrative_segments(text)
        self.assertGreater(len(segments),1)
        for segment in segments:self.assertIn(segment,text)

    def test_strict_filter_catches_sample_translation_errors(self):
        self.assertEqual(strict_rejection({'vi':'Cậu bé chơi đàn. Anh cười.','en':'A boy played.'}),'unstable_child_pronoun')
        self.assertEqual(strict_rejection({'vi':'Cậu bé chơi đàn\nCậu cười.','en':'A boy played.'}),'unfinished_paragraph')
        self.assertIsNone(strict_rejection({'vi':'Cậu bé chơi đàn. Cậu mỉm cười.','en':'A boy played.'}))


if __name__=='__main__':unittest.main()
