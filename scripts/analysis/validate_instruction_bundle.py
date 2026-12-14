"""Check real exported instruction weights, API output, bounds and cancellation."""

import argparse
from pathlib import Path
import threading
from unittest.mock import patch

import torch

from inference.engine import InferenceEngine
from inference.instruction import INSTRUCTION_TASKS, answer_question
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--bundle', type=Path, default=Path('artifacts/models/gpt-instruction-v4'))
    p.add_argument('--output', type=Path, default=Path('outputs/instruction-v4-results/bundle-validation.json'))
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.output.exists():
        raise FileExistsError(a.output)
    engine = InferenceEngine(a.bundle, device='cpu')
    assert file_hash(a.checkpoint) == engine.info['checkpoint_sha256']
    assert engine.info['task'] in INSTRUCTION_TASKS
    saved = load_checkpoint(a.checkpoint)
    model = create_model(saved['model_config']).eval()
    model.load_state_dict(saved['model'])
    context_length = saved['model_config']['context_length']
    assert context_length == engine.manifest['batch_contract']['context_length']
    cases = []
    for length in sorted({min(8, context_length), min(128, context_length), context_length}):
        x = torch.arange(length).unsqueeze(0) % saved['model_config']['vocab_size']
        with torch.no_grad():
            same = torch.equal(model(x), engine.model(x))
        assert same
        cases.append({'tokens': length, 'bitwise_equal_logits': same})
    with patch('inference.retrieval.ReferenceSearch.search', side_effect=AssertionError('Unexpected retrieval')):
        answer = answer_question(engine, 'Hà Nội là gì?')
        repeated = answer_question(engine, 'Hà Nội là gì?')
    assert answer['new_token_ids'] == repeated['new_token_ids']
    assert answer['retrieval_used'] is False and answer['knowledge_verified'] is False
    assert answer['answer'] == answer['continuation'].strip()
    cancel = threading.Event()
    cancel.set()
    stopped = answer_question(engine, 'Hà Nội là gì?', cancel_event=cancel)
    assert stopped['stop'] == 'cancelled' and not stopped['new_token_ids']
    try:
        answer_question(engine, '0 ' * context_length)
    except ValueError:
        pass
    else:
        raise AssertionError('Overlong instruction silently truncated')
    old = InferenceEngine('artifacts/models/gpt-quality-v3', device='cpu')
    try:
        answer_question(old, 'Hà Nội là gì?')
    except ValueError:
        pass
    else:
        raise AssertionError('Untrained instruction formatting accepted for v3')
    write_json(
        a.output,
        {
            'status': 'verified',
            'checkpoint_sha256': file_hash(a.checkpoint),
            'bundle_files': engine.info['files'],
            'context_length': context_length,
            'parameters': engine.info['parameters'],
            'checkpoint_export_logits': cases,
            'repeatable_greedy': True,
            'retrieval_forbidden_during_check': True,
            'cancel_before_generation': 'passed',
            'overlong_prompt_rejected': True,
            'v3_instruction_rejected': True,
            'sample': answer,
            'scope': 'Verifies execution and weights, not truth of generated statements',
        },
    )
    print('Instruction bundle verified')


if __name__ == '__main__':
    main()
