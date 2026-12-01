"""Verify completed v3 experiments, selected weights and reported token budgets."""
import argparse
import json
import math
from pathlib import Path

import torch

from train.common import file_hash, read_json, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('runs/quality-v3-plateau'))
    p.add_argument('--output',type=Path,default=Path('outputs/quality-v3/run-audit.json'))
    a=p.parse_args();selection=read_json(a.runs/'selection-lock.json')
    assert read_json(a.runs/'progress.json')['status']=='completed'
    rows=[]
    for candidate in selection['candidates']:
        folder=Path(candidate['folder']);summary=read_json(folder/'summary.json')
        events=[json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
        assert [r['step'] for r in events]==list(range(1,summary['state']['step']+1))
        assert all(math.isfinite(r['train']['mean_nll']) and math.isfinite(r['gradient_norm']) for r in events)
        assert sum(r['train']['n_scored_tokens'] for r in events)==summary['state']['tokens_seen']==69280830
        best=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
        assert best['state']['best_val_loss']==summary['state']['best_val_loss']
        assert file_hash(folder/'best.pt')==candidate['validation']['checkpoint_sha256']
        assert best['provenance']['source_sha256']=='c3715b77896072a6548ec0260bb8b2ae2006b8d2972634fefb0734e26ad1210b'
        rows.append({'folder':folder.as_posix(),'context':candidate['context'],'phase':candidate['phase'],
            'updates':len(events),'targets_seen':summary['state']['tokens_seen'],'best_step':best['state']['step'],
            'best_tokens_seen':best['state']['tokens_seen'],'validation_nll':candidate['validation']['mean_nll'],
            'validation_ppl':candidate['validation']['perplexity'],'trainer_seconds':summary['state']['elapsed_seconds'],
            'peak_vram_bytes':max(r['peak_vram_bytes'] for r in events),
            'best_sha256':file_hash(folder/'best.pt'),'last_sha256':file_hash(folder/'last.pt'),
            'initialization_sha256':best['provenance']['initialization_checkpoint_sha256']})
        del best
    selected=selection['selected'];chosen=Path(selected['folder'])/'best.pt'
    assert file_hash(chosen)==selection['checkpoint_sha256']
    assert selected['validation']['mean_nll']==min(r['validation_nll'] for r in rows)
    results={name:read_json(a.runs/f'{name}.json') for name in ('baseline-test-common128','selected-test-common128','selected-test-native')}
    for name,result in results.items():
        assert result['n_scored_tokens']==749144 and result['split']=='test'
        assert math.isclose(math.exp(result['mean_nll']),result['perplexity'],rel_tol=1e-12)
        if name.startswith('selected'):assert result['checkpoint_sha256']==selection['checkpoint_sha256']
    baseline=results['baseline-test-common128'];new=results['selected-test-common128']
    assert baseline['evaluation_provenance']==new['evaluation_provenance']
    bundle=read_json('artifacts/models/gpt-quality-v3/bundle.json')
    assert bundle['checkpoint_sha256']==selection['checkpoint_sha256']
    by_hash={row['best_sha256']:row for row in rows}
    lineage=[];current=selection['checkpoint_sha256']
    while current in by_hash:
        row=by_hash[current];assert row['best_sha256'] not in {r['best_sha256'] for r in lineage}
        lineage.append(row);current=row['initialization_sha256']
    assert current==baseline['checkpoint_sha256']
    original=torch.load('runs/5090-v2/gpt_large-seed42/best.pt',map_location='cpu',weights_only=False)
    old_tokens=original['state']['tokens_seen'];del original
    write_json(a.output,{'status':'verified','runs':rows,'selection':selection,'test':results,
        'total_training_targets_all_candidates':sum(r['targets_seen'] for r in rows),
        'selected_weight_lineage_oldest_first':[r['folder'] for r in reversed(lineage)],
        'selected_lineage_v3_targets':sum(r['best_tokens_seen'] for r in lineage),
        'selected_lineage_v2_targets':old_tokens,
        'common128_test_ppl_reduction_fraction':1-new['perplexity']/baseline['perplexity'],
        'new_model_improves_common128_test_nll':new['mean_nll']<baseline['mean_nll'],
        'test_lock_policy':'Selection design and hash locked before the first v3 test; all phases selected using validation only'})
    print(json.dumps({'status':'verified','candidates':len(rows),'common128_ppl_reduction':1-new['perplexity']/baseline['perplexity']},indent=2))


if __name__=='__main__':main()
