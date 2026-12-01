"""Evaluate separately locked paraphrases after final model selection only."""
import argparse
from pathlib import Path
import time

from evaluate.instruction import lexical_scores
from inference.engine import InferenceEngine
from inference.instruction import answer_question
from train.common import file_hash, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--design', type=Path, default=Path('outputs/instruction-v4-results/robustness-design.json'))
    parser.add_argument('--selection-lock', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    design = read_json(args.design)
    assert file_hash(design['cases_file']) == design['cases_sha256']
    lock = read_json(args.selection_lock)
    assert design['created'] < lock['created']
    assert lock['selection_without_test']
    engine = InferenceEngine(args.bundle, device='cpu')
    assert engine.info['checkpoint_sha256'] in (lock['selected']['sha256'], design['parent_checkpoint_sha256'])
    cases = read_json(design['cases_file'])
    rows = []; start = time.perf_counter()
    for case in cases:
        answer = answer_question(engine, case['question'])
        rows.append({**case, 'prediction': answer['answer'], 'stop': answer['stop'],
                     'scores': lexical_scores(answer['answer'], case['response'])})
        if len(rows) % 16 == 0:print(len(rows), '/', len(cases), flush=True)
    summary = {key: sum(r['scores'][key] for r in rows) / len(rows)
               for key in ('token_f1', 'exact_match', 'word_trigram_repeat', 'replacement_characters')}
    write_json(args.output, {'purpose': design['purpose'], 'design_sha256': file_hash(args.design),
        'checkpoint_sha256': engine.info['checkpoint_sha256'], 'examples': len(rows),
        'summary': summary, 'seconds_cpu': time.perf_counter() - start, 'results': rows,
        'used_for_selection': False, 'scope': 'Training facts, new phrasings, facts disjoint from main known validation/test; not unseen-knowledge accuracy'})
    print(summary)


if __name__ == '__main__':main()
