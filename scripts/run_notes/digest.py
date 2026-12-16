"""Collect each run's job file, log, checkpoints and evals into one dict (used by write_notes.py)."""
import json,glob,os,re,sys,torch,warnings
warnings.filterwarnings('ignore')
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D=os.path.join(ROOT,'data')


def build():
    jobs={}
    for p in glob.glob(f'{D}/jobs/*.json'):
        if '/eval_' in p: continue
        j=json.load(open(p)); j['_id']=os.path.basename(p)[:-5]; jobs.setdefault(j['run'],[]).append(j)
    def par(j):
        s=str(j.get('source') or '')
        m=re.search(r'route_([0-9a-f]{4})_',s) or re.search(r'resume ([0-9a-f]{4}) ',s) or re.match(r'([0-9a-f]{4})_fixed',s)
        return m.group(1) if m else None
    kids={}
    for r,js in jobs.items():
        for j in js:
            p=par(j)
            if p: kids.setdefault(p,[]).append(r)
    out={}
    for r,js in jobs.items():
        j=max(js,key=lambda j:j.get('gen') or 0)
        log=f"{D}/jobs/{j['_id']}.log"; head=''; lines=[]
        if os.path.exists(log):
            L=open(log,errors='replace').read().splitlines(); head=' '.join(l for l in L[:6] if 'Wave' in l or 'Held-out' in l or 'transistor' in l.lower())[:900]
            lines=[l[:220] for l in L if l.startswith('Step ')]
        cks=sorted(glob.glob(f'{D}/route_{r}_gen*.pt'),key=lambda p:int(re.search(r'_gen(\d+)_',p).group(1)) if re.search(r'_gen(\d+)_',p) else 0)
        def sc(p):
            m=re.search(r'_gen(\d+)_([\d.]+)',p); return (float(m.group(2)),int(m.group(1))) if m else (0,0)
        bestck=max(cks,key=sc) if cks else None
        met=spec=None
        if bestck:
            try:
                b=torch.load(bestck,map_location='cpu',weights_only=False)
                met={k:round(v,3) for k,v in (b.get('metrics') or {}).items() if isinstance(v,(int,float))}
                sp=b.get('spec') or {}
                spec={k:sp.get(k) for k in ('arch','grid','hidden','mlp','warmup','route_steps','logic','layout','use_ca_decay','use_run_theta') if k in sp}
                spec['params']=sum(v.numel() for v in (b.get('state_dict') or b.get('model') or {}).values() if hasattr(v,'numel')) or None
            except Exception as e: met={'err':str(e)[:80]}
        h=j.get('hist') or []
        curve=[(x[0],round(x[1],3)) for x in h][:: max(1,len(h)//12)]
        ms={t:next((x[0] for x in h if x[1]>=t),None) for t in (0.5,0.75,0.9,0.95,0.99,1.0)}
        evs={}
        for f in sorted(glob.glob(f'{D}/eval_{r}_*.json')+glob.glob(f'{D}/gen_{r}_*.json')):
            if 'smoke' in f or 'pertick' in f: continue
            try:
                e=json.load(open(f)); evs[os.path.basename(f)]={k:[round(x*100,1) for x in e[k]] if isinstance(e.get(k),list) else e.get(k) for k in ('cases','case10','case11','layouts_solved','n') if k in e}
            except Exception: pass
        out[r]={'jobs':[x['_id'] for x in js],'status':j.get('status'),'kind':j.get('kind'),'logic':j.get('logic'),'layout':j.get('layout'),'gen':j.get('gen'),'total':j.get('total'),'best':j.get('best'),'notes':j.get('notes'),'source':j.get('source'),'parent':par(j),'children':sorted(set(kids.get(r,[]))),'stage':j.get('stage'),'final':{k:j.get(k) for k in ('deps','rmsd','train_loss')},'loghead':head,'nlogsteps':len(lines),'logfirst':lines[:1],'loglast':lines[-2:],'curve':curve,'milestones':ms,'nck':len(cks),'bestck':os.path.basename(bestck) if bestck else None,'metrics':met,'spec':spec,'evals':evs,'mtime':os.path.getmtime(f"{D}/jobs/{j['_id']}.json"),'notesfile':os.path.exists(f'{D}/runs/{r}.md')}
    return out


if __name__ == '__main__':
    print(json.dumps(build(), default=str, indent=1))
