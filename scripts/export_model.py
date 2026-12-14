"""Export a verified checkpoint to a small portable inference bundle."""

import argparse
from pathlib import Path
import shutil
import tempfile

import torch

from train.checkpoint import load_checkpoint
from train.common import create_model, data_provenance, file_hash, read_json, write_json


def export_model(checkpoint, manifest_path, output, *, root=Path("."), name=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing bundle: {output}")
    saved = load_checkpoint(checkpoint)
    actual = data_provenance(root, manifest_path)
    for key in ("data_version", "manifest_sha256", "tokenizer_sha256", "split_sha256", "context_length"):
        if saved["provenance"][key] != actual[key]:
            raise ValueError(f"Checkpoint/data mismatch: {key}")
    model = create_model(saved["model_config"])
    model.load_state_dict(saved["model"], strict=True)
    manifest = read_json(root / manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="export-", dir=output.parent) as folder:
        staging = Path(folder) / "bundle"
        staging.mkdir()
        torch.save(
            {
                "format": "mini-gpt-weights-v1",
                "model": model.state_dict(),
                "model_config": saved["model_config"],
                "provenance": saved["provenance"],
                "training_step": saved["state"]["step"],
            },
            staging / "model.pt",
        )
        shutil.copyfile(root / manifest["tokenizer"]["file"], staging / "tokenizer.json")
        shutil.copyfile(root / manifest_path, staging / "manifest.json")
        descriptor = {
            "format": "mini-gpt-inference-v1",
            "name": name or output.name,
            "model_config": saved["model_config"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint_sha256": file_hash(checkpoint),
            "source": saved["provenance"],
            "files": {
                filename: file_hash(staging / filename) for filename in ("model.pt", "tokenizer.json", "manifest.json")
            },
            "intended_use": "Local educational Vietnamese text completion; not an instruction-following assistant.",
            "limitations": [
                "Limited to the training sources recorded in the manifest; may not generalize",
                "May repeat or invent facts",
                f"Context limited to {actual['context_length']} tokens",
            ],
        }
        if manifest.get('task') == 'answer_only_instruction':
            descriptor['task'] = manifest.get('inference_task', 'definition_instruction')
            if descriptor['task'] not in ('definition_instruction', 'multitask_instruction'):
                raise ValueError('Unsupported instruction task in manifest')
            descriptor['prompt_format'] = 'Câu hỏi: {question}\nTrả lời:'
            descriptor['intended_use'] = (
                'Experimental Vietnamese definitions and supplied-passage reading from project-trained weights.'
            )
            descriptor['limitations'] = [
                'Mechanically derived Wikipedia definition instructions, not general assistant training',
                'May invent facts; no external retrieval or factual verification',
                'Knowledge source dates to 2023',
                f"Context limited to {actual['context_length']} tokens",
            ]
            if descriptor['task'] == 'multitask_instruction':
                descriptor['intended_use'] = (
                    'Experimental short Vietnamese instructions and supplied-passage reading from project-trained weights.'
                )
                descriptor['limitations'] = [
                    *manifest.get('design', {}).get('limitations', []),
                    'May invent facts; no external retrieval, calculator or factual verification',
                    f"Prompt and answer share a {actual['context_length']}-token context; generation stops before dropping the prompt",
                ]
        write_json(staging / "bundle.json", descriptor)
        staging.rename(output)
    return descriptor


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/v2-grouped/manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name")
    args = parser.parse_args()
    result = export_model(args.checkpoint, args.manifest, args.output, name=args.name)
    print(f"Exported {result['parameters']:,} parameters to {args.output}")


if __name__ == "__main__":
    main()
