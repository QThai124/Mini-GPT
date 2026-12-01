"""Summarize the fresh multi-template test, separately from the failed first round."""
import csv
import os
from pathlib import Path

from train.common import read_json, write_json


def main():
    root = Path('runs/instruction-v4-robust')
    output = Path('outputs/instruction-v4-results')
    assert read_json(root / 'progress.json')['stage'] == 'completed'
    audit = read_json(output / 'run-audit.json'); assert audit['status'] == 'verified'
    lock = read_json(root / 'selection-lock.json')
    baseline = read_json(root / 'baseline-diverse-test.json')
    selected = read_json(root / 'selected-test.json')
    assert baseline['checkpoint_sha256'] == lock['baseline']['sha256']
    assert selected['checkpoint_sha256'] == lock['selected']['sha256']
    assert baseline['manifest_sha256'] == selected['manifest_sha256'] == lock['manifest_sha256']
    candidates = read_json(root / 'validation-candidates.json')
    table = []
    for row in [lock['baseline'], *candidates]:
        table.append({'checkpoint': row['label'], 'sha256': row['sha256'], 'selection_score': row['score'],
            **{kind + '_' + metric: row['summaries'][kind][metric] for kind in ('known', 'reading')
               for metric in ('token_f1', 'exact_match', 'word_trigram_repeat')}})
    with (output / 'robust-validation-table.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    template_scores = {}
    for label, result in [('baseline_diverse', baseline), ('selected_robust', selected)]:
        template_scores[label] = {}
        for kind in ('known', 'reading'):
            rows = [r for r in result['results'] if r['suite'] == kind]
            template_scores[label][kind] = {}
            for template in sorted({r['question_template'] for r in rows}):
                group = [r for r in rows if r['question_template'] == template]
                template_scores[label][kind][template] = {'examples': len(group),
                    **{key: sum(r['scores'][key] for r in group) / len(group) for key in ('token_f1', 'exact_match')}}
    current_runs = [r for r in audit['runs'] if Path(r['folder']).parent == root]
    summary = {'round': 'robust', 'selected': lock['selected'], 'stop_reason': lock['stop_reason'],
        'validation': table, 'test': {'baseline_diverse': baseline['summaries'], 'selected_robust': selected['summaries']},
        'test_by_template': template_scores,
        'budget': {key: audit[key] for key in ('all_candidate_answer_targets_spent', 'selected_v4_answer_targets_in_lineage')},
        'current_round_answer_targets_spent': sum(r['answer_targets_spent'] for r in current_runs),
        'current_round_training_seconds': sum(r['seconds'] for r in current_runs),
        'scope': 'Fresh multi-template test after old test failure; known facts remain in training; lexical scores are not factual accuracy'}
    write_json(output / 'summary.json', summary)
    cache = Path('runs/report-cache').resolve(); cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False})
    figures = output / 'figures'; figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    for ax, kind, title in zip(axes, ('known', 'reading'), ('Kiến thức đã học, cách hỏi mới', 'Đọc đoạn được cung cấp')):
        positions = np.arange(2)
        for offset, metric, color, label in [(-.18, 'token_f1', '#245e9b', 'F1 trùng từ'), (.18, 'exact_match', '#df9d30', 'Khớp hoàn toàn')]:
            values = [result['summaries'][kind][metric] * 100 for result in (baseline, selected)]
            bars = ax.bar(positions+offset, values, width=.35, color=color, label=label)
            ax.bar_label(bars, fmt='%.1f', padding=3)
        ax.set_xticks(positions, ['V4 diverse\nđối chứng', 'V4 robust\nbản sửa'])
        ax.set_ylim(0, 110); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel('Điểm (%)')
        ax.set_title(title); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    axes[0].legend(loc='upper left', fontsize=8)
    fig.suptitle('Bộ test mới: 128 câu mỗi nhóm, 8 cách hỏi\nĐộ trùng đáp án, không phải tỷ lệ đúng sự thật', fontsize=12)
    for suffix in ('png', 'svg'):fig.savefig(figures / ('robust-test-comparison.' + suffix), dpi=170)
    plt.close(fig)
    stages = [('Đối chứng', lock['baseline'])]; seen = []
    labels = ['candidate-1', *sorted({r['label'].rsplit('-', 1)[0] for r in candidates if r['label'].startswith('phase-')}, key=lambda s: int(s.split('-')[1]))]
    rank = lambda row: (row['score'], row['summaries']['known']['token_f1'], row['label'])
    for label in labels:
        seen.extend(r for r in candidates if r['label'].startswith(label + '-'))
        stages.append(('Ứng viên' if label == 'candidate-1' else label.replace('phase-', 'Pha '), max(seen, key=rank)))
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    for kind, label, color in [('known', 'Kiến thức đã học', '#245e9b'), ('reading', 'Đọc đoạn mới', '#df9d30')]:
        values = [row['summaries'][kind]['token_f1']*100 for _, row in stages]
        ax.plot(range(len(stages)), values, marker='o', label=label, color=color)
        for x, y in enumerate(values):ax.annotate(f'{y:.1f}', (x, y), xytext=(0, -16 if kind == 'known' else 8), textcoords='offset points', ha='center', fontsize=9)
    ax.set_xticks(range(len(stages)), [label for label, _ in stages]); ax.set_ylim(0, 107)
    ax.set_ylabel('F1 trùng từ (%)'); ax.set_title('Validation robust — checkpoint được giữ lại sau mỗi pha')
    ax.grid(axis='y', alpha=.15); ax.legend(loc='lower right')
    for suffix in ('png', 'svg'):fig.savefig(figures / ('robust-validation-progress.' + suffix), dpi=170)
    plt.close(fig)
    print('Saved fresh-test summary and figures')


if __name__ == '__main__':main()
