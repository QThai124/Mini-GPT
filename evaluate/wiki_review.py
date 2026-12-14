"""Blind paired grading of encyclopedic continuations from two models.

A packet pairs the outputs of two ``scripts/analysis/wiki_eval.py generate`` reports on
the same prompts and decoding profiles. Graders see the prompt, the opening
sentence of the Wikipedia article and the two outputs as X and Y in a fixed
pseudo-random order, never the model names; the mapping is written to a
separate file. Each output gets four pass/fail marks and passes only with all
four. Two graders work independently; their disagreements are kept, not voted
away. Comparison is per grader and averaged over the graders, with Cohen's kappa
between graders and a paired bootstrap over prompts (each prompt is the mean over
its decoding profiles).
"""

from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import random

CRITERIA = ("subject", "entity_type", "consistent", "fluent")
LABELS = {
    "subject": "Đúng chủ thể",
    "entity_type": "Đúng loại thực thể",
    "consistent": "Không mâu thuẫn prompt hay câu nguồn",
    "fluent": "Trôi chảy, đọc được",
}
GUIDE = {
    "subject": "Đoạn viết nói về đúng chủ thể của prompt, không chuyển sang chủ thể khác.",
    "entity_type": "Chủ thể được mô tả đúng loại (người, thành phố, quốc gia, triều đại...), không thành "
    "xã, loài hay một loại khác.",
    "consistent": "Không có chi tiết trái với prompt hoặc câu nguồn Wikipedia. Chi tiết không có trong câu "
    "nguồn nhưng không mâu thuẫn thì không tính là sai.",
    "fluent": "Câu đúng ngữ pháp tiếng Việt, đọc hiểu được. Bị cắt ở giới hạn độ dài thì không tính là sai.",
}
SCHEMA, LABEL_SCHEMA = "wiki-continuation-review-v1", "wiki-continuation-labels-v1"


def digest(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def decoding_profiles(report):
    """A generate report's decoding settings without the context length, which belongs to each model.

    A setting added to GenerationConfig after the report was written takes its
    default, which keeps the earlier behaviour.
    """
    from dataclasses import fields as config_fields
    from evaluate.generation import GenerationConfig

    defaults = {field.name: field.default for field in config_fields(GenerationConfig)}
    return {
        name: {k: v for k, v in {**defaults, **fields}.items() if k != "context_length"}
        for name, fields in report["profiles"].items()
    }


def export_packet(control, candidate, prompts_path, output, *, seed=20261204):
    """Write packet.json, mapping-private.json and a blank form (JSON and HTML) per grader slot."""
    output, prompts_path = Path(output), Path(prompts_path)
    if output.exists():
        raise ValueError("Review output already exists")
    for report in (control, candidate):
        if report.get("task") != "generate" or report.get("limit") is not None:
            raise ValueError("Both reports must be full generate runs")
    data_sha = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    if not control["data_sha256"] == candidate["data_sha256"] == data_sha:
        raise ValueError("Both reports must use this prompts file")
    if control["split"] != candidate["split"] or decoding_profiles(control) != decoding_profiles(candidate):
        raise ValueError("Split or decoding profiles differ")
    if control["weights_sha256"] == candidate["weights_sha256"]:
        raise ValueError("Both reports come from the same weights")
    sources = {}
    for line in prompts_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            sources[row["id"]] = row
    arms = []
    for report in (control, candidate):
        outputs = {(o["id"], o["profile"]): o for o in report["outputs"]}
        if len(outputs) != len(report["outputs"]):
            raise ValueError("Duplicate output in a report")
        arms.append(outputs)
    if arms[0].keys() != arms[1].keys() or not arms[0]:
        raise ValueError("The reports cover different prompts or profiles")
    pairs, private = [], []
    for number, key in enumerate(sorted(arms[0], key=lambda k: digest(seed, *k)), 1):
        left, right = arms[0][key], arms[1][key]
        if left["prompt"] != right["prompt"] or key[0] not in sources:
            raise ValueError(f"Prompt mismatch for {key}")
        source = sources[key[0]]["source"]
        pair = {
            "pair_id": f"P{number:03d}",
            "prompt": left["prompt"],
            "source_sentence": source["sentence"],
            "source_url": source["url"],
        }
        sides = [("control", left), ("candidate", right)]
        if int(digest("side", seed, *key), 16) % 2:
            sides.reverse()
        for side, (arm, row) in zip(("X", "Y"), sides):
            pair[side] = row["continuation"]
            private.append(
                {"sample_id": f"{pair['pair_id']}-{side}", "prompt_id": key[0], "profile": key[1], "arm": arm}
            )
        pairs.append(pair)
    packet = {
        "schema": SCHEMA,
        "split": control["split"],
        "pairs": pairs,
        "criteria": list(CRITERIA),
        "rule": "An output passes when all four criteria pass.",
    }
    output.mkdir(parents=True)

    def write(name, obj):
        (output / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    write("packet.json", packet)
    packet_sha = hashlib.sha256((output / "packet.json").read_bytes()).hexdigest()
    write(
        "mapping-private.json",
        {
            "packet_sha256": packet_sha,
            "seed": seed,
            "control": {k: control[k] for k in ("bundle", "weights_sha256")},
            "candidate": {k: candidate[k] for k in ("bundle", "weights_sha256")},
            "samples": private,
        },
    )
    for slot in ("A", "B"):
        blank = {
            "schema": LABEL_SCHEMA,
            "grader_slot": slot,
            "grader": None,
            "packet_sha256": packet_sha,
            "status": "unfilled",
            "rows": [{"sample_id": p["sample_id"], "marks": dict.fromkeys(CRITERIA), "note": ""} for p in private],
        }
        write(f"labels-{slot}-blank.json", blank)
        (output / f"form-{slot}.html").write_text(form_html(pairs, blank), encoding="utf-8", newline="\n")
    return {"pairs": len(pairs), "outputs": len(private), "packet_sha256": packet_sha}


# Runs after `const template=<blank labels>;`. Progress is kept in browser storage per packet and slot,
# a saved file can be loaded back, and saving warns when a failed output has no reason, since
# compare_labels refuses such a file. The saved JSON has the same fields as before.
FORM_SCRIPT = r"""
const key='wiki-review:'+template.packet_sha256+':'+template.grader_slot;
const graderBox=document.getElementById('grader');
function collect(){return template.rows.map(r=>{const e=document.querySelector('[data-id="'+r.sample_id+'"]');return {sample_id:r.sample_id,marks:Object.fromEntries([...e.querySelectorAll('select')].map(s=>[s.dataset.key,s.value===''?null:Number(s.value)])),note:e.querySelector('textarea').value.trim()};});}
function update(){document.getElementById('progress').textContent=collect().filter(r=>Object.values(r.marks).every(v=>v!==null)).length+'/'+template.rows.length+' đoạn đã chấm đủ';}
function store(){try{localStorage.setItem(key,JSON.stringify({packet_sha256:template.packet_sha256,grader_slot:template.grader_slot,grader:graderBox.value.trim(),rows:collect()}));}catch(e){}}
function fill(obj){
 if(!obj||obj.packet_sha256!==template.packet_sha256||obj.grader_slot!==template.grader_slot){alert('Tệp này không thuộc phiếu đang mở.');return false;}
 if(obj.grader)graderBox.value=obj.grader;
 for(const r of obj.rows||[]){const e=document.querySelector('[data-id="'+r.sample_id+'"]');if(!e)continue;
  for(const s of e.querySelectorAll('select')){const v=r.marks?r.marks[s.dataset.key]:null;s.value=(v===0||v===1)?String(v):'';}
  e.querySelector('textarea').value=r.note||'';}
 update();return true;}
document.addEventListener('change',()=>{update();store();});
document.addEventListener('input',store);
try{const saved=JSON.parse(localStorage.getItem(key)||'null');if(saved)fill(saved);}catch(e){}
update();
const load=document.getElementById('load');
load.onchange=()=>{const f=load.files[0];if(!f)return;f.text().then(t=>{let obj=null;try{obj=JSON.parse(t);}catch(e){alert('Không đọc được tệp.');return;}if(fill(obj))store();});};
document.getElementById('save').onclick=()=>{
 const grader=graderBox.value.trim();if(!grader){alert('Điền tên người chấm.');return;}
 const rows=collect();
 const missing=rows.filter(r=>Object.values(r.marks).some(v=>v===0)&&!r.note);
 if(missing.length&&!confirm(missing.length+' đoạn có tiêu chí Không đạt nhưng chưa ghi lý do ('+missing.slice(0,6).map(r=>r.sample_id).join(', ')+(missing.length>6?', ...':'')+'). Phiếu chỉ được nhận khi mọi đoạn không đạt đều có lý do. Vẫn lưu bản tạm?'))return;
 const obj={...template,grader,rows,status:rows.every(r=>Object.values(r.marks).every(v=>v!==null))?'graded':'partial',saved_at:new Date().toISOString()};
 const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,1)],{type:'application/json;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download='labels-'+template.grader_slot+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
"""


def form_html(pairs, blank):
    select = "".join(
        f'<label title="{html.escape(GUIDE[key])}">{LABELS[key]}<select data-key="{key}">'
        '<option value="">Chưa chấm</option><option value="1">Đạt</option>'
        '<option value="0">Không đạt</option></select></label>'
        for key in CRITERIA
    )
    sections = []
    for pair in pairs:
        sides = "".join(
            f'<section data-id="{pair["pair_id"]}-{side}"><h3>Đoạn {side}</h3>'
            f'<div class="text"><span class="lead">{html.escape(pair["prompt"])}</span>'
            f'{html.escape(pair[side])}</div><div class="marks">{select}</div>'
            f'<textarea placeholder="Lý do nếu có tiêu chí không đạt"></textarea></section>'
            for side in ("X", "Y")
        )
        sections.append(
            f'<article><h2>{pair["pair_id"]}</h2><div class="source">Câu nguồn Wikipedia: '
            f'{html.escape(pair["source_sentence"])}</div><div class="columns">{sides}</div></article>'
        )
    guide = "".join(f"<li><b>{LABELS[k]}</b>: {html.escape(GUIDE[k])}</li>" for k in CRITERIA)
    template = (
        json.dumps(blank, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    return f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phiếu chấm viết tiếp bách khoa</title><style>body{{font:16px/1.6 'Segoe UI',sans-serif;max-width:1100px;margin:24px auto;padding:0 18px;color:#172333}}article{{border-top:1px solid #bbc5cf;padding:18px 0}}.columns{{display:grid;grid-template-columns:1fr 1fr;gap:28px}}.text,.source{{white-space:pre-wrap;overflow-wrap:anywhere}}.source{{background:#eef2f5;padding:10px;font-size:14px}}.lead{{color:#5a6773}}.marks{{display:flex;flex-wrap:wrap;gap:12px;margin-top:12px}}label{{display:block}}select{{display:block;font:inherit}}textarea{{box-sizing:border-box;width:100%;min-height:55px;margin-top:10px;font:inherit}}button,input{{font:inherit}}button{{margin:12px;padding:7px 15px}}@media(max-width:700px){{.columns{{grid-template-columns:1fr}}}}</style>
<h1>Phiếu chấm viết tiếp bách khoa · người chấm {blank['grader_slot']}</h1>
<p>Mỗi đoạn X, Y viết tiếp phần chữ xám (prompt). Câu nguồn Wikipedia để đối chiếu sự thật. Chấm từng tiêu chí Đạt/Không đạt; một đoạn đạt khi cả bốn tiêu chí đạt. Chấm độc lập, không trao đổi trước khi nộp.</p>
<ul>{guide}</ul>
<label>Người chấm <input id="grader"></label><button id="save">Lưu JSON</button><label>Mở tệp JSON đã lưu <input id="load" type="file" accept=".json,application/json"></label><span id="progress"></span>
<p>Trang tự giữ phần đã chấm trong trình duyệt này; nên bấm Lưu JSON vài lần để có bản dự phòng, nạp lại bằng ô Mở tệp JSON đã lưu. Ô trống là chưa chấm, không phải Không đạt. Tệp được tải về máy, không gửi đi đâu.</p>{''.join(sections)}
<script>const template={template};{FORM_SCRIPT}</script></html>
"""


def passed(marks):
    return all(marks[key] == 1 for key in CRITERIA)


def cohen_kappa(first, second):
    """Agreement beyond chance for two graders' binary marks; None when chance agreement is 1."""
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    p1, p2 = sum(first) / n, sum(second) / n
    expected = p1 * p2 + (1 - p1) * (1 - p2)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def paired_bootstrap(first, second, resamples=10000, seed=0):
    """Mean of first - second over shared keys with a 95 % percentile interval from resampling keys."""
    keys = sorted(first)
    if set(keys) != set(second):
        raise ValueError("Both sides must cover the same keys")
    differences = [first[k] - second[k] for k in keys]
    generator = random.Random(seed)
    means = sorted(sum(generator.choice(differences) for _ in differences) / len(differences) for _ in range(resamples))
    return {
        "difference": sum(differences) / len(differences),
        "low": means[int(0.025 * resamples)],
        "high": means[int(0.975 * resamples) - 1],
        "keys": len(keys),
        "resamples": resamples,
        "seed": seed,
    }


def compare_labels(packet_path, mapping, labels):
    """Pass rates per grader and arm, kappa between two graders, and candidate - control by prompt,
    per grader and averaged over the graders."""
    packet_sha = hashlib.sha256(Path(packet_path).read_bytes()).hexdigest()
    if mapping["packet_sha256"] != packet_sha:
        raise ValueError("Mapping belongs to another packet")
    samples = {s["sample_id"]: s for s in mapping["samples"]}
    if not 1 <= len(labels) <= 2:
        raise ValueError("One or two graders")
    graded = []
    for label in labels:
        if (
            label.get("schema") != LABEL_SCHEMA
            or label.get("packet_sha256") != packet_sha
            or not isinstance(label.get("grader"), str)
            or not label["grader"].strip()
        ):
            raise ValueError("Grader identity or packet does not match")
        rows = {r["sample_id"]: r for r in label["rows"]}
        if len(rows) != len(label["rows"]) or rows.keys() != samples.keys():
            raise ValueError("Missing, duplicate or foreign rows")
        for row in rows.values():
            if set(row["marks"]) != set(CRITERIA) or any(v not in (0, 1) for v in row["marks"].values()):
                raise ValueError(f"Incomplete marks for {row['sample_id']}")
            if not passed(row["marks"]) and not row["note"].strip():
                raise ValueError(f"A failed output needs a reason: {row['sample_id']}")
        graded.append((label["grader"].strip(), rows))
    if len(graded) == 2 and graded[0][0].casefold() == graded[1][0].casefold():
        raise ValueError("Two independent graders are required")
    report = {
        "packet_sha256": packet_sha,
        "control": mapping["control"],
        "candidate": mapping["candidate"],
        "graders": {},
    }
    per_grader = []
    for name, rows in graded:
        by_prompt = {arm: defaultdict(list) for arm in ("control", "candidate")}
        rates = {}
        for arm in ("control", "candidate"):
            ids = [i for i, s in samples.items() if s["arm"] == arm]
            rates[arm] = {
                "pass": sum(passed(rows[i]["marks"]) for i in ids) / len(ids),
                **{key: sum(rows[i]["marks"][key] for i in ids) / len(ids) for key in CRITERIA},
            }
            for i in ids:
                by_prompt[arm][samples[i]["prompt_id"]].append(passed(rows[i]["marks"]))
        means = {arm: {p: sum(v) / len(v) for p, v in prompts.items()} for arm, prompts in by_prompt.items()}
        per_grader.append(means)
        report["graders"][name] = {
            "rates": rates,
            "candidate_minus_control": paired_bootstrap(means["candidate"], means["control"]),
        }
    # The primary measure: each prompt's pass rate averaged over the graders before resampling prompts.
    pooled = {
        arm: {p: sum(g[arm][p] for g in per_grader) / len(per_grader) for p in per_grader[0][arm]}
        for arm in ("control", "candidate")
    }
    report["candidate_minus_control_mean_over_graders"] = paired_bootstrap(pooled["candidate"], pooled["control"])
    if len(graded) == 2:
        (_, a), (_, b) = graded
        ids = sorted(samples)
        report["kappa"] = {
            key: cohen_kappa([a[i]["marks"][key] for i in ids], [b[i]["marks"][key] for i in ids]) for key in CRITERIA
        }
        report["kappa"]["pass"] = cohen_kappa(
            [int(passed(a[i]["marks"])) for i in ids], [int(passed(b[i]["marks"])) for i in ids]
        )
        report["disagreements"] = [
            {"sample_id": i, **samples[i], "A": a[i], "B": b[i]} for i in ids if a[i]["marks"] != b[i]["marks"]
        ]
        report["mean_pass_rate"] = {
            arm: sum(g["rates"][arm]["pass"] for g in report["graders"].values()) / 2
            for arm in ("control", "candidate")
        }
    return report
