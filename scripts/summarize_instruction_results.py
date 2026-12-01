"""Build traceable tables and figures from completed v4 evaluation artifacts."""
import argparse
import csv
from pathlib import Path

from train.common import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/instruction-v4-diverse'))
    parser.add_argument('--output', type=Path, default=Path('outputs/instruction-v4-results'))
    args = parser.parse_args()
    if read_json(args.root / 'progress.json')['stage'] != 'completed':
        raise ValueError('Cannot summarize unfinished training')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    audit = read_json(output / 'run-audit.json')
    assert audit['status'] == 'verified'
    lock = read_json(args.root / 'selection-lock.json')
    test = read_json(args.root / 'selected-test.json')
    baseline = read_json(args.root / 'baseline-v3-test.json')
    natural = read_json(output / 'baseline-natural-test.json')
    assert test['checkpoint_sha256'] == lock['selected']['sha256']
    assert baseline['checkpoint_sha256'] == natural['checkpoint_sha256'] == lock['baseline']['sha256']
    assert natural['manifest_sha256'] == test['manifest_sha256'] == lock['manifest_sha256']
    rows = []
    for group, root in [('initial', Path('runs/instruction-v4')), ('diverse', args.root)]:
        for path in sorted(root.glob('*-val.json')):
            result = read_json(path)
            if path.name.startswith('baseline-'):continue
            rows.append({'group': group, 'checkpoint': path.name.removesuffix('-val.json'),
                'sha256': result['checkpoint_sha256'], 'selection_score': result['selection_score'],
                **{kind + '_' + metric: result['summaries'][kind][metric]
                   for kind in ('known', 'reading') for metric in ('token_f1', 'exact_match', 'word_trigram_repeat')}})
    with (output / 'validation-table.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {'selected': lock['selected'], 'stop_reason': lock['stop_reason'],
        'validation': rows, 'test': {'v3_question': baseline['summaries'],
            'v3_natural_known': natural['summary'], 'selected': test['summaries']},
        'budget': {key: audit[key] for key in ('all_candidate_answer_targets_spent',
                                             'selected_v4_answer_targets_in_lineage')},
        'main_run_seconds_sum': sum(r['seconds'] for r in audit['runs']),
        'scope': 'Known facts are in training; reading supplies two definitions; lexical scores are not factual accuracy'}
    write_json(output / 'summary.json', summary)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    figures = output / 'figures'; figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    groups = [
        ('Kiến thức đã học, cách hỏi mới', ['V3\ncâu hỏi', 'V3\nviết tiếp tự nhiên', 'V4\nđược chọn'],
         [baseline['summaries']['known'], natural['summary'], test['summaries']['known']]),
        ('Đọc đoạn được cung cấp', ['V3\ncâu hỏi', 'V4\nđược chọn'],
         [baseline['summaries']['reading'], test['summaries']['reading']]),
    ]
    for ax, (title, labels, records) in zip(axes, groups):
        positions = np.arange(len(records))
        for offset, metric, color, label in [(-.18, 'token_f1', '#245e9b', 'F1 trùng từ'),
                                             (.18, 'exact_match', '#df9d30', 'Khớp hoàn toàn')]:
            bars = ax.bar(positions + offset, [r[metric] * 100 for r in records], width=.35, color=color, label=label)
            ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=9)
        ax.set_xticks(positions, labels); ax.set_ylim(0, 110); ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel('Điểm (%)'); ax.set_title(title); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    axes[0].legend(loc='upper left', fontsize=8)
    fig.suptitle('Test v4 — 128 trường hợp mỗi nhóm\nĐộ trùng đáp án, không phải tỷ lệ đúng sự thật', fontsize=12)
    for suffix in ('png', 'svg'):fig.savefig(figures / ('test-comparison.' + suffix), dpi=170)
    plt.close(fig)

    selected_rows = []
    initial = [r for r in rows if r['group'] == 'initial']
    selected_rows.append(('V4\nban đầu', max(initial, key=lambda r: r['selection_score'])))
    seen = []
    labels = ['candidate-1', *sorted({r['checkpoint'].rsplit('-', 1)[0] for r in rows
                                     if r['group'] == 'diverse' and r['checkpoint'].startswith('phase-')},
                                    key=lambda value: int(value.split('-')[1]))]
    for label in labels:
        seen.extend(r for r in rows if r['group'] == 'diverse' and r['checkpoint'].startswith(label + '-'))
        selected_rows.append(('Diverse\nđầu' if label == 'candidate-1' else label.replace('phase-', 'Pha '),
                              max(seen, key=lambda r: r['selection_score'])))
    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    positions = np.arange(len(selected_rows))
    for metric, label, color in [('known_token_f1', 'Kiến thức đã học', '#245e9b'),
                                  ('reading_token_f1', 'Đọc đoạn mới', '#df9d30')]:
        values = [row[metric] * 100 for _, row in selected_rows]
        ax.plot(positions, values, marker='o', color=color, label=label)
        for x, y in zip(positions, values):ax.annotate(f'{y:.1f}', (x, y), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=9)
    ax.set_xticks(positions, [label for label, _ in selected_rows]); ax.set_ylim(0, 107)
    ax.set_ylabel('F1 trùng từ (%)'); ax.set_title('Validation: checkpoint được chọn sau mỗi pha (96 câu mỗi nhóm)')
    ax.grid(axis='y', alpha=.15); ax.legend(loc='lower right')
    for suffix in ('png', 'svg'):fig.savefig(figures / ('validation-progress.' + suffix), dpi=170)
    plt.close(fig)
    print('Saved verified tables and figures')


if __name__ == '__main__':main()
