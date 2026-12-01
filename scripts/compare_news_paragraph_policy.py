"""Compare paragraph filters on saved, verified captures without training.

This diagnostic keeps the selected articles fixed, including failed captures.
It measures exact source coverage, not semantic quality or corpus admission.
"""
import argparse,collections,hashlib,json
from pathlib import Path
from data.news_live import verify_live_capture
from data.news_html import extract_html_aligned
from data.wiki_prose import normalize_source,line_rejection
from data.dantri_refinement import article_rejection


def compare(root):
    summary=json.loads((root/'summary.json').read_text(encoding='utf8'))
    selection=json.loads((root/'selection.json').read_text(encoding='utf8'))['rows']
    selected={r['raw_row']:r for r in selection}
    assert len(selected)==len(selection)==summary['counts']['selected']
    assert set(selected)=={r['raw_row'] for r in summary['results']}
    totals={k:collections.Counter() for k in ['strict','short_body']}
    details=[];examples=[]
    for result in summary['results']:
        if not result.get('verified_live') or not result.get('extracted'):continue
        folder=root/'cohort'/str(result['raw_row'])
        raw=json.loads((folder/'source-row.json').read_text(encoding='utf8'))
        assert raw==selected[raw['raw_row']]
        page,proof=verify_live_capture((folder/'body.bin').read_bytes(),json.loads((folder/'response.json').read_text(encoding='utf8')),raw)
        assert proof==result['proof'] and page==(folder/'page.html').read_bytes().decode('utf8')
        source=normalize_source(raw['text']);arms={};paragraph_sets={}
        for label,keep in [('strict',False),('short_body',True)]:
            windows,reasons,digest=extract_html_aligned(raw['text'],page,raw['publisher'],keep_short=keep)
            if keep:assert windows==result['windows'] and reasons==result['counts'] and digest==result['source_sha256']
            paragraphs={tuple(span) for w in windows for span in w['paragraph_spans']}
            for w in windows:assert source[slice(*w['source_span'])]==w['text']
            for a,b in paragraphs:assert line_rejection(source[a:b]) is None or keep
            reason=article_rejection('',windows)
            chars=sum(len(w['text']) for w in windows)
            if reason is None and chars<600:reason='under_600_retained_characters'
            arms[label]=dict(windows=len(windows),characters=chars,paragraphs=len(paragraphs),
                within_window_adjacent_paragraph_pairs=sum(len(w['paragraph_spans'])-1 for w in windows),
                editorial_candidate=reason is None,editorial_rejection=reason)
            totals[label].update({k:v for k,v in arms[label].items() if isinstance(v,int)})
            paragraph_sets[label]=paragraphs
        strict=paragraph_sets['strict'];short=paragraph_sets['short_body']
        # Window length thresholds may hide long paragraphs adjacent to a short one.
        added=short-strict;lost=strict-short
        row=dict(raw_row=raw['raw_row'],url=raw['url'],sample_group=raw['sample_group'],arms=arms,
            changed=arms['strict']!=arms['short_body'],
            newly_retained_short_paragraphs=sum(b-a<100 for a,b in added),
            newly_retained_long_paragraphs=sum(b-a>=100 for a,b in added),
            lost_strict_paragraphs=len(lost))
        details.append(row)
        for a,b in sorted(added):
            if b-a>=100:continue
            i=next(i for i,w in enumerate(result['windows']) if [a,b] in w['paragraph_spans'])
            window=result['windows'][i]
            examples.append(dict(raw_row=raw['raw_row'],url=raw['url'],source_span=[a,b],text=source[a:b],
                context=window['text'],context_source_span=window['source_span'],
                sample_id=f"{raw['raw_row']}:{a}:{b}"))
    examples.sort(key=lambda x:hashlib.sha256(('short-body-diagnostic-19373:'+x['sample_id']).encode()).digest())
    return dict(selected=len(selection),verified_extracted_articles=len(details),
        same_article_editorial_candidate_pairs=sum(all(a['editorial_candidate'] for a in d['arms'].values()) for d in details),
        changed_articles=sum(d['changed'] for d in details),
        newly_retained_short_paragraphs=sum(d['newly_retained_short_paragraphs'] for d in details),
        newly_retained_long_paragraphs=sum(d['newly_retained_long_paragraphs'] for d in details),
        lost_strict_paragraphs=sum(d['lost_strict_paragraphs'] for d in details),
        arms={k:dict(v) for k,v in totals.items()},articles=details,sample=examples[:16],
        accepted_for_training=False,trained=False,
        limitations=['Data coverage only; no model-quality claim.',
            'Editorial candidate counts precede final old-training/heldout/article-ID protection.',
            'The unchanged selection includes acquisition failures; this is not a new selection from successful articles.',
            'Short-body policy changes window boundaries and amount of text; not a pure paragraph-order intervention.'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--captures',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();report=compare(a.captures)
    report['source_summary_sha256']=hashlib.sha256((a.captures/'summary.json').read_bytes()).hexdigest()
    report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with a.output.open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in {'articles','sample'}},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
