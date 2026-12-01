"""Verify actual v3 CUDA stop/resume before the fixed-budget comparison."""
from pathlib import Path
import json,subprocess,sys
import torch
from train.checkpoint import load_checkpoint


def same(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def main():
    out=Path('runs/continuation-cuda-pilot');out.mkdir(parents=True,exist_ok=False)
    base=[sys.executable,'-m','scripts.train_continuation','--config','configs/continuation/pilot.json','--init','init/model.pt']
    full=out/'full';resume=out/'resume'
    subprocess.run([*base,'--run-dir',str(full)],check=True)
    subprocess.run([*base,'--run-dir',str(resume),'--stop-after-steps','3'],check=True)
    subprocess.run([*base,'--run-dir',str(resume),'--resume',str(resume/'last.pt')],check=True)
    a=load_checkpoint(full/'last.pt');b=load_checkpoint(resume/'last.pt')
    checks={k:same(a[k],b[k]) for k in ['model','optimizer','schedule']}
    checks['step_equal']=a['state']['step']==b['state']['step']==8
    checks['token_budget_equal']=a['state']['tokens_seen']==b['state']['tokens_seen']==8*4*256
    def losses(p):return [r['train'] for s in (p/'metrics.jsonl').read_text().splitlines() if 'train' in (r:=json.loads(s))]
    checks['train_metrics_equal']=losses(full)==losses(resume)
    (out/'verification.json').write_text(json.dumps(checks,indent=2))
    assert all(checks.values()),checks
    print('CUDA_PILOT_PASS',json.dumps(checks),flush=True)


if __name__=='__main__':main()
