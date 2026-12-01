"""Retain every answer to the predeclared public capability probes."""
import argparse
from pathlib import Path

from evaluate.generation import GenerationConfig
from inference.engine import InferenceEngine
from inference.instruction import answer_question
from train.common import file_hash, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=Path('runs/instruction-v4-20261116/qualitative-lock.json'))
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    engine = InferenceEngine(args.bundle, device='cpu')
    design = read_json(args.design)
    rows = []
    for question in design['questions']:
        if engine.info.get('task') == 'definition_instruction':
            result = answer_question(engine, question)
        else:
            prompt = f'Câu hỏi: {question}\nTrả lời:'
            config = GenerationConfig(max_new_tokens=112, greedy=True, valid_utf8=True, context_length=256)
            result = engine.complete(prompt, config)
            result.update(question=question, answer=result['continuation'].strip(), retrieval_used=False)
        rows.append(result)
        print(f'{len(rows)}/{len(design["questions"])}', flush=True)
    write_json(args.output, {
        'purpose': design['purpose'], 'design_sha256': file_hash(args.design),
        'checkpoint_sha256': engine.info['checkpoint_sha256'],
        'bundle_files': engine.info['files'], 'results': rows,
        'scope': 'Public diagnostic probes, not held-out accuracy and not used for model selection',
    })


if __name__ == '__main__':
    main()
