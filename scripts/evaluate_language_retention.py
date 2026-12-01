"""Measure native-tokenizer likelihood on fixed natural validation continuations."""
import argparse
from pathlib import Path
import unicodedata

import torch

from data.vi_tokenizer import load_text_tokenizer
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    spec = read_json(args.cases)
    if spec['split'] != 'v3_pretraining_validation':
        raise ValueError('This development probe accepts pretraining validation only')
    cases = spec['cases']
    if not cases or len({r['id'] for r in cases}) != len(cases):
        raise ValueError('Need nonempty, unique article IDs')
    torch.set_num_threads(2)
    saved = load_checkpoint(args.checkpoint)
    tokenizer_sha = file_hash(args.tokenizer)
    if saved['provenance']['tokenizer_sha256'] != tokenizer_sha:
        raise ValueError('Use the checkpoint native tokenizer; do not bypass its hash')
    tokenizer = load_text_tokenizer(args.tokenizer, expected_sha256=tokenizer_sha)
    model = create_model(saved['model_config'])
    model.load_state_dict(saved['model']); model.to(args.device).eval()
    raw = []
    with torch.inference_mode():
        for row in cases:
            text = row['text']
            if text != unicodedata.normalize('NFC', text): raise ValueError('Fixed cases must be NFC')
            boundary = text.find(' ', 100)
            if boundary < 0: raise ValueError('Missing fixed prefix boundary')
            prefix, suffix = text[:boundary], text[boundary:]
            pi, si = [tokenizer.encode(x, add_special_tokens=False).ids for x in (prefix, suffix)]
            if not pi or not si or tokenizer.decode(pi)+tokenizer.decode(si) != text:
                raise ValueError('Native tokenization changed the fixed input strings')
            if len(pi)+len(si) > saved['model_config']['context_length']:
                raise ValueError('Do not truncate comparison cases')
            inputs = torch.tensor([[tokenizer.token_to_id('<bos>')]+pi+si[:-1]], device=args.device)
            targets = torch.tensor(si, device=args.device)
            logits = model(inputs)[0, len(pi):]
            nll = torch.nn.functional.cross_entropy(logits, targets, reduction='sum').item()
            raw.append(dict(id=row['id'], prefix=prefix, suffix=suffix, tokens=len(si),
                            bytes=len(suffix.encode('utf-8')), sum_nll=nll))
    total = sum(r['sum_nll'] for r in raw); size = sum(r['bytes'] for r in raw)
    write_json(args.output, dict(checkpoint_sha256=file_hash(args.checkpoint),
        cases_sha256=file_hash(args.cases), native_tokenizer_sha256=tokenizer_sha,
        nats_per_utf8_byte=total/size, raw=raw,
        scope='Same plain-text prefix and suffix strings; teacher-forced suffix likelihood without EOS. Development language-retention diagnostic, not factual QA or general product quality.',
        limitations=['Compare byte-normalized scores across native tokenizations, not token perplexities.',
                     'The pretrained baseline itself remains unreliable in factual and open-ended generation.',
                     'No guarantee that these pretraining-validation articles overlap no later SFT text.']))
    print('nats/UTF8byte', total/size)


if __name__ == '__main__': main()
