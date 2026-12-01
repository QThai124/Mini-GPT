"""Check a freshly extracted release through its own imports and public CLIs."""
import argparse
import json
from pathlib import Path
import platform
import re
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.release.resolve()
    output = args.output.resolve()
    if output.exists():raise FileExistsError(output)
    if output.is_relative_to(root):raise ValueError('Keep acceptance evidence outside the immutable release')
    output.mkdir(parents=True)

    def run(name, argv):
        result = subprocess.run([sys.executable, *argv], cwd=root, capture_output=True, text=True, encoding='utf-8')
        (output / (name + '.stdout.txt')).write_text(result.stdout, encoding='utf-8')
        (output / (name + '.stderr.txt')).write_text(result.stderr, encoding='utf-8')
        if result.returncode:
            raise RuntimeError(f'{name} failed with code {result.returncode}; inspect saved logs')
        return result

    imports = run('imports', ['-c', 'from pathlib import Path; import inference.instruction, scripts.answer; '
        'root=Path.cwd().resolve(); assert Path(inference.instruction.__file__).resolve().is_relative_to(root); '
        'assert Path(scripts.answer.__file__).resolve().is_relative_to(root); print(root)'])
    manifest = json.loads(run('manifest', ['-m', 'scripts.verify_release']).stdout)
    tests = run('unittest', ['-m', 'unittest', 'discover', '-s', 'tests', '-v'])
    match = re.search(r'Ran (\d+) tests', tests.stderr)
    assert match and int(match.group(1)) >= 57 and '\nOK' in tests.stderr
    doctor_args = ['-m', 'scripts.doctor', '--require-models', '--require-knowledge']
    if sys.platform == 'win32':doctor_args.append('--require-gui')
    doctor = json.loads(run('doctor', doctor_args).stdout)
    assert not doctor['errors'] and len(doctor['bundles']) >= 7
    bundle = json.loads((root / 'artifacts/models/gpt-instruction-v4/bundle.json').read_text(encoding='utf-8'))
    question = 'Hà Nội là gì?'
    context = 'Hà Nội là thủ đô của Việt Nam. Sao Hỏa là hành tinh thứ tư tính từ Mặt Trời.'
    samples = {}
    for label, extra in [('question', []), ('reading', ['--context', context])]:
        path = output / (label + '.json')
        run(label, ['-m', 'scripts.answer', question, *extra, '--output', str(path)])
        result = json.loads(path.read_text(encoding='utf-8'))
        assert result['model_checkpoint_sha256'] == bundle['checkpoint_sha256']
        assert result['mode'] == 'project_model_instruction' and result['retrieval_used'] is False
        assert result['question'] == question and result['answer'] == result['continuation'].strip()
        assert result['config']['context_length'] == 256 and not result['context_truncated']
        assert result['new_token_ids'] and result['answer']
        assert result['supplied_context'] == (context if label == 'reading' else None)
        samples[label] = {'answer': result['answer'], 'stop': result['stop']}
    receipt = {'status': 'verified', 'platform': platform.platform(), 'python': sys.version,
               'release': str(root), 'imports': imports.stdout.strip(), 'manifest': manifest,
               'unit_tests': int(match.group(1)), 'bundles': doctor['bundles'],
               'environment_checks': doctor['checks'], 'warnings': doctor.get('warnings', []),
               'gui_dependency_available': doctor['gui_dependency_available'],
               'knowledge': doctor['knowledge'], 'checkpoint_sha256': bundle['checkpoint_sha256'],
               'samples': samples, 'scope': 'Packaging, execution and metadata; not a factual-quality score; no GUI check'}
    (output / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: receipt[k] for k in ('status', 'release', 'unit_tests', 'checkpoint_sha256')}))


if __name__ == '__main__':main()
