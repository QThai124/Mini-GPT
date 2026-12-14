"""Read-only environment and inference-bundle checks."""

import argparse
import importlib
import json
from pathlib import Path
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--require-models", action="store_true")
    parser.add_argument(
        '--knowledge', type=Path, help='Reference index to check; default: the installed index the app reads'
    )
    parser.add_argument('--require-knowledge', action='store_true')
    parser.add_argument(
        '--require-gui', action='store_true', help='Require the Tkinter dependency for the desktop interface'
    )
    args = parser.parse_args()
    report = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "checks": {},
        "errors": [],
        "warnings": [],
    }
    for name in ("torch", "numpy", "tokenizers"):
        try:
            module = importlib.import_module(name)
            report["checks"][name] = str(getattr(module, "__version__", getattr(module, "TkVersion", "available")))
        except Exception as error:
            report["errors"].append(f"{name}: {error}")
    try:
        tkinter = importlib.import_module('tkinter')
        report['checks']['tkinter'] = str(tkinter.TkVersion)
        report['gui_dependency_available'] = True
    except Exception as error:
        report['gui_dependency_available'] = False
        message = f'tkinter: {error}; desktop GUI unavailable, CLI inference does not require it'
        report['errors' if args.require_gui else 'warnings'].append(message)
    if not (3, 12) <= sys.version_info[:2] < (3, 14):
        report["errors"].append("Supported Python versions: 3.12 and 3.13")
    if not report["errors"]:
        import torch

        report["cuda_available"] = torch.cuda.is_available()
        report["bundles"] = []
        from inference.engine import InferenceEngine

        for path in sorted(args.models.glob("*/bundle.json")):
            try:
                engine = InferenceEngine(path.parent)
                report["bundles"].append(
                    {"name": engine.info["name"], "parameters": engine.info["parameters"], "checksum": "verified"}
                )
                del engine
            except Exception as error:
                report["errors"].append(f"{path.parent.name}: {error}")
        if args.require_models and not report["bundles"]:
            report["errors"].append("No model bundles found")
        from inference.grounding import INDEX_ORDER, installed_reference

        knowledge = installed_reference(args.knowledge) or INDEX_ORDER[0]
        if knowledge.exists() or args.require_knowledge:
            try:
                from inference.retrieval import ReferenceSearch

                search = ReferenceSearch(knowledge)
                report['knowledge'] = {
                    'path': knowledge.as_posix(),
                    **{k: search.meta[k] for k in ('format', 'articles', 'passages', 'corpus_date', 'database_sha256')},
                }
                report['knowledge']['name_store'] = getattr(search, 'names', None) is not None
                report['knowledge']['sentence_store'] = getattr(search, 'deep', None) is not None
                report['knowledge']['checksum'] = 'verified'
            except Exception as error:
                report['errors'].append(f'knowledge: {error}')
    print(json.dumps(report, ensure_ascii=True, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
