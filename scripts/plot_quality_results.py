"""Publish measured v3 validation progression and the common-context test comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    audit=json.loads(Path('outputs/quality-v3/run-audit.json').read_text(encoding='utf-8'))
    assert audit['status']=='verified'
    rows=[r for r in audit['runs'] if r['context']==256]
    by_hash={r['best_sha256']:r for r in audit['runs']}
    def lineage_targets(row):
        total=row['best_tokens_seen'];parent=row['initialization_sha256'];seen={row['best_sha256']}
        while parent in by_hash:
            assert parent not in seen;seen.add(parent)
            parent_row=by_hash[parent];total+=parent_row['best_tokens_seen'];parent=parent_row['initialization_sha256']
        return total/1e6
    plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelcolor':'#14283f','text.color':'#14283f','axes.titleweight':'bold'})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={'width_ratios':[1.5,1]},layout='constrained')
    ax=axes[0];x=[lineage_targets(r) for r in rows];y=[r['validation_ppl'] for r in rows]
    ax.plot(x,y,color='#008696',marker='o',linewidth=2)
    for px,py,row in zip(x,y,rows):ax.annotate(f"{row['phase']}",(px,py),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
    ax.set(title='Validation v3, context 256',xlabel='Triệu target v3 trong lineage weights best',ylabel='Perplexity (thấp hơn tốt hơn)')
    ax.set_ylim(min(y)-2,max(y)+4);ax.grid(axis='y',alpha=.18)
    ax=axes[1];test=audit['test'];values=[test['baseline-test-common128']['perplexity'],test['selected-test-common128']['perplexity']]
    bars=ax.bar(['GPT-L v2','GPT-L v3'],values,color=['#91a1b1','#008696'],width=.55)
    ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=5)
    ax.set(title='Cùng test v3, context 128',ylabel='Perplexity',ylim=(0,max(values)*1.18))
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('Mini-GPT: cải thiện đo được trên dữ liệu mở rộng',fontsize=16,fontweight='bold')
    fig.supxlabel('Số trên đường là pha huấn luyện. Test gồm 749.144 target; PPL không đo độ đúng câu trả lời.',fontsize=9)
    target=Path('output/figures');target.mkdir(parents=True,exist_ok=True)
    fig.savefig(target/'quality-v3.png',dpi=180)
    fig.savefig(target/'quality-v3.svg')
    plt.close(fig)
    print('Saved measured quality-v3 PNG and SVG')


if __name__=='__main__':main()
