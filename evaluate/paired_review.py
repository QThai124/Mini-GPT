"""Export unlabeled paired outputs and preserve independent reviewers' disagreements."""

from pathlib import Path
import hashlib
import html
import json


CRITERIA = ('relevance', 'entities', 'coherence')


def score(values):
    if set(values) != set(CRITERIA):
        raise ValueError('Expected the three locked criteria')
    for value in values.values():
        if value is not None and (type(value) is not int or value not in (0, 1, 2)):
            raise ValueError('Scores must be 0, 1, 2 or unfilled')
    if any(v is None for v in values.values()):
        return {'complete': False, 'total': None, 'passed': None}
    total = sum(values.values())
    return {'complete': True, 'total': total, 'passed': total >= 5 and all(values.values())}


PURPOSES = ('mechanism_pilot', 'quality_run', 'decoding_variant')


def same_settings(left, right, purpose):
    """Model comparisons need identical decoding. A decoding comparison on one
    model may differ only in the repetition scope, from whole sequence to new tokens."""
    if purpose != 'decoding_variant':
        return left == right
    rest = lambda c: {k: v for k, v in c.items() if k != 'repetition_scope'}
    return (
        rest(left) == rest(right)
        and left.get('repetition_scope', 'sequence') == 'sequence'
        and right.get('repetition_scope') == 'generated'
    )


def export_packet(control, candidate, output, *, seed=19417, purpose='mechanism_pilot'):
    output = Path(output)
    if purpose not in PURPOSES:
        raise ValueError('Unknown review purpose')
    if output.exists():
        raise ValueError('Review output already exists')
    arms = [{r['id']: r for r in rows} for rows in (control, candidate)]
    if len(control) != 56 or len(candidate) != 56 or len(arms[0]) != 56 or arms[0].keys() != arms[1].keys():
        raise ValueError('Both arms require the same 56 unique saved prompts')
    pairs, private = [], []
    order = sorted(arms[0], key=lambda i: hashlib.sha256(f'{seed}:{i}'.encode()).hexdigest())
    for n, ident in enumerate(order, 1):
        left, right = arms[0][ident], arms[1][ident]
        if left['prompt'] != right['prompt'] or not same_settings(left['config'], right['config'], purpose):
            raise ValueError('Paired prompts or generation settings differ')
        pair_id = f'P{n:03d}'
        pair = {'pair_id': pair_id, 'prompt': left['prompt']}
        swap = int(hashlib.sha256(f'side:{seed}:{ident}'.encode()).hexdigest(), 16) % 2
        choices = [('control', left), ('candidate', right)]
        if swap:
            choices.reverse()
        for side, (arm, row) in zip(('X', 'Y'), choices):
            pair[side] = row['continuation']
            private.append({'sample_id': pair_id + '-' + side, 'original_id': ident, 'arm': arm})
        pairs.append(pair)
    packet = {
        'schema': 'paired-continuation-review-v1',
        'purpose': purpose,
        'pairs': pairs,
        'rubric': {
            'criteria': list(CRITERIA),
            'pass': 'sum >=5 and no zero; length cutoff alone is not a failure; consistent fiction allowed',
        },
    }
    output.mkdir(parents=True)

    def write(name, obj):
        (output / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')

    write('packet.json', packet)
    digest = hashlib.sha256((output / 'packet.json').read_bytes()).hexdigest()
    write('mapping-private.json', private)
    for reviewer in ('A', 'B'):
        blank = {
            'schema': 'paired-continuation-labels-v1',
            'reviewer_slot': reviewer,
            'reviewer': None,
            'packet_sha256': digest,
            'status': 'unfilled',
            'rows': [{'sample_id': p['sample_id'], 'scores': dict.fromkeys(CRITERIA), 'note': ''} for p in private],
        }
        write('review-' + reviewer + '-blank.json', blank)
        sections = []
        for pair in pairs:
            sides = []
            for side in ('X', 'Y'):
                sid = pair['pair_id'] + '-' + side
                fields = ''.join(
                    f'<label>{label}<select data-key="{key}"><option value="">Chưa chấm</option><option>0</option><option>1</option><option>2</option></select></label>'
                    for key, label in zip(CRITERIA, ('Bám prompt', 'Giữ chủ thể', 'Mạch lạc'))
                )
                sides.append(
                    f'<section data-id="{sid}"><h3>Đoạn {side}</h3><div class="text">{html.escape(pair[side])}</div><div class="scores">{fields}</div><textarea aria-label="{sid} Nhận xét" placeholder="Đoạn sai và lý do"></textarea></section>'
                )
            sections.append(
                f'<article><h2>{pair["pair_id"]}</h2><div class="prompt">{html.escape(pair["prompt"])}</div><div class="columns">'
                + ''.join(sides)
                + '</div></article>'
            )
        js = (
            json.dumps(blank, ensure_ascii=False)
            .replace('<', '\\u003c')
            .replace('>', '\\u003e')
            .replace('&', '\\u0026')
        )
        page = '''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phiếu chấm Mini-GPT</title><style>body{font:16px/1.6 'Segoe UI',sans-serif;max-width:1100px;margin:24px auto;padding:0 18px;color:#172333}article{border-top:1px solid #bbc5cf;padding:20px 0}.columns{display:grid;grid-template-columns:1fr 1fr;gap:28px}.text,.prompt{white-space:pre-wrap;overflow-wrap:anywhere}.prompt{background:#eef2f5;padding:12px}.scores{display:flex;flex-wrap:wrap;gap:14px;margin-top:15px}label{display:block}select,input,button,textarea{font:inherit}select{display:block}textarea{box-sizing:border-box;width:100%;min-height:65px;margin-top:12px}button{margin:12px;padding:7px 15px}@media(max-width:700px){.columns{grid-template-columns:1fr}}</style>
<h1>Mini-GPT · Phiếu chấm REVIEWER</h1>
<p>PURPOSE</p><p>Mỗi kết quả: bám prompt, giữ chủ thể, mạch lạc từ 0 (sai), 1 (một phần/yếu), đến 2 (đúng/nhất quán). Đạt khi tổng ≥5 và không có 0. Không loại chỉ vì bị cắt ở giới hạn độ dài; chấp nhận hư cấu nhất quán. Chấm riêng trước khi trao đổi; giữ nguyên bất đồng.</p>
<p>0 bám prompt: hiểu sai/mâu thuẫn; 1: liên hệ một phần nhưng lệch; 2: viết tiếp trực tiếp. 0 chủ thể: sai vai/loại hoặc mâu thuẫn; 1: đại từ mơ hồ/chuyển không có cầu nối; 2: nhất quán. 0 mạch lạc: vô nghĩa/rời rạc; 1: đọc được từng câu nhưng nối yếu/lặp; 2: nối nghĩa qua các câu.</p>
<label>Người chấm <input id="reviewer"></label><button id="save">Lưu JSON</button><span id="progress"></span>
<p>Không tự lưu; giữ trang khi đang chấm. Các ô trống vẫn là chưa chấm, không phải điểm 0. File được tải về máy, không gửi lên mạng.</p>SECTIONS
<script>const template=TEMPLATE;
function collect(){return template.rows.map(r=>{const e=document.querySelector('[data-id="'+r.sample_id+'"]');return {sample_id:r.sample_id,scores:Object.fromEntries([...e.querySelectorAll('select')].map(s=>[s.dataset.key,s.value===''?null:Number(s.value)])),note:e.querySelector('textarea').value.trim()};});}
function update(){document.getElementById('progress').textContent=collect().filter(r=>Object.values(r.scores).every(v=>v!==null)).length+'/'+template.rows.length+' mẫu đã đủ điểm';}
document.addEventListener('change',update);update();
document.getElementById('save').onclick=()=>{const reviewer=document.getElementById('reviewer').value.trim();if(!reviewer){alert('Điền tên người chấm.');return;}const rows=collect();const obj={...template,reviewer,rows,status:rows.every(r=>Object.values(r.scores).every(v=>v!==null))?'scored':'partial',saved_at:new Date().toISOString()};const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='review-'+template.reviewer_slot+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};</script></html>'''
        purpose_text = {
            'mechanism_pilot': 'Đây là đầu ra kiểm cơ chế của pilot 8 bước; không dùng để kết luận chất lượng tăng hoặc mở train dài.',
            'quality_run': 'Chấm hai nhánh đối chứng; chưa có nhãn người chấm được điền sẵn.',
            'decoding_variant': 'Chấm hai cách giải mã trên cùng một model và cùng prompt; chưa có nhãn người chấm được điền sẵn.',
        }[purpose]
        page = (
            page.replace('REVIEWER', reviewer)
            .replace('PURPOSE', purpose_text)
            .replace('TEMPLATE', js)
            .replace('SECTIONS', ''.join(sections))
        )
        (output / f'review-{reviewer}.html').write_text(page, encoding='utf8')
    return {'pairs': 56, 'outputs': 112, 'packet_sha256': digest, 'human_labels_received': False}


def compare_reviews(packet_path, mapping_path, a, b):
    packet_path = Path(packet_path)
    digest = hashlib.sha256(packet_path.read_bytes()).hexdigest()
    mapping = json.loads(Path(mapping_path).read_text(encoding='utf8'))
    packet = json.loads(packet_path.read_text(encoding='utf8'))
    expected = {p['pair_id'] + '-' + side for p in packet['pairs'] for side in ('X', 'Y')}
    if len(mapping) != len(expected) or {r['sample_id'] for r in mapping} != expected:
        raise ValueError('Private mapping does not cover the packet')
    reviews = []
    for slot, review in zip(('A', 'B'), (a, b)):
        if (
            review.get('schema') != 'paired-continuation-labels-v1'
            or review.get('packet_sha256') != digest
            or review.get('reviewer_slot') != slot
            or not isinstance(review.get('reviewer'), str)
            or not review['reviewer'].strip()
        ):
            raise ValueError('Reviewer identity or packet does not match')
        rows = review['rows']
        by_id = {r['sample_id']: r for r in rows}
        if len(rows) != len(expected) or set(by_id) != expected:
            raise ValueError('Missing, duplicate or foreign review row')
        for row in rows:
            if not isinstance(row.get('note'), str) or not score(row['scores'])['complete']:
                raise ValueError('Incomplete review cannot be treated as scored')
            if not score(row['scores'])['passed'] and not row['note'].strip():
                raise ValueError('Failed result needs an explanation')
        reviews.append(by_id)
    if a['reviewer'].strip().casefold() == b['reviewer'].strip().casefold():
        raise ValueError('Two independent reviewer identities are required')
    disagreements = []
    for ident in sorted(expected):
        left, right = reviews[0][ident], reviews[1][ident]
        if left['scores'] != right['scores']:
            disagreements.append({'sample_id': ident, 'A': left, 'B': right})
    return {
        'reviewers': [a['reviewer'], b['reviewer']],
        'packet_sha256': digest,
        'disagreements': disagreements,
        'agreement_samples': len(expected) - len(disagreements),
        'total_samples': len(expected),
        'adjudicated': False,
        'decision': 'Human adjudication required; never average away disagreements.',
    }
