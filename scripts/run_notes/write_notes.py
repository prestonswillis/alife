"""Write data/runs/<run>.md from hand-written prose (prose.py) plus tables built from each run's files.

    python3 scripts/run_notes/write_notes.py            # every run that has prose
    python3 scripts/run_notes/write_notes.py 7fae 0be9  # just these

Re-run after new evals land: the curve, checkpoint and eval tables (and the fresh held-out sentence in the
verdict) refresh; the prose in prose.py does not. Runs listed in SKIP have hand-maintained notes and are left alone.
A new run needs an entry in prose.PROSE before it gets a note.
"""
import json, os, re, sys, glob, datetime
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from web_viewer import evals
from prose import PROSE, ERAS
import digest

D = digest.build()
SKIP = {'515b'}  # already written by hand


def pct(v):
    return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else '—'


def ci(x):
    if not x:
        return '—'
    return f"{x[0] * 100:.1f}% [{x[1] * 100:.1f}–{x[2] * 100:.1f}]"


def settings(head):
    keep = ['layout', 'grid', 'hidden', 'warmup', 'route', 'steps', 'batch', 'lr', 'sharpness', 'gradients', 'loss',
            'fn_weight', 'train_cases', 'curriculum', 'default_g', 'a_init_g', 'cov_target', 'spread_w', 'margin_w',
            'drive_margin', 'mod_dim', 'mod_residual', 'drift_w', 'silence_w', 'rollback_max', 'decay', 'run_theta',
            'b_shared', 'lean', 'arch', 'g_cost', 'coverage_cost', 'shunt_k', 'train_noise', 'theta_fixed', 'g_max',
            'readout', 'beta', 'height']
    out = []
    for k in keep:
        if k in ('loss', 'readout', 'curriculum'):
            m = re.search(rf'(?<![\w.]){k}=(.+?)(?= [\w_]+=| device| Held-out|$)', head)
        else:
            m = re.search(rf'(?<![\w.]){re.escape(k)}=(\[[^\]]*\]|\S+(?: \([^)]*\))?)', head)
        if m:
            out.append((k, m.group(1).rstrip(',')))
    return out


def held_out(run):
    rows = [r for r in evals.list_evals(run) if r['section'] == 'Held-out' and r.get('cases')]
    if not rows:
        return None
    best = D.get(run, {}).get('bestck') or ''
    m = re.search(r'_gen(\d+)_', best)
    bg = int(m.group(1)) if m else None
    return max(rows, key=lambda r: (r['gen'] == bg, r['gen'] or 0, r['n'] or 0))


def score_label(x):
    era = ERAS[PROSE[x['_run']]['era']]
    return era['metric']


def curve_table(x):
    hist = []
    for jid in x['jobs']:
        hist += json.load(open(f"{ROOT}/data/jobs/{jid}.json")).get('hist') or []
    hist.sort(key=lambda r: r[0])
    if not hist:
        return '', []
    n = len(hist)
    idx = sorted({0, n - 1, *[round(i * (n - 1) / 10) for i in range(11)]})
    rows = [hist[i] for i in idx]
    v3 = x['kind'] == 'route' and x.get('layout') in ('random', 'curriculum') and len(hist[0]) >= 8
    lab = score_label(x)
    if v3:
        lines = [f"| step | {lab} | case 10 | case 11 | coverage |", "|--:|--:|--:|--:|--:|"]
        lines += [f"| {r[0]} | {r[1]:.3f} | {r[6]:.2f} | {r[7]:.2f} | {r[3]:.2f} |" for r in rows]
    else:
        lines = [f"| step | {lab} |", "|--:|--:|"]
        lines += [f"| {r[0]} | {r[1]:.3f} |" for r in rows]
    return '\n'.join(lines), hist


def milestones(x, hist):
    era = ERAS[PROSE[x['_run']]['era']]
    if not era.get('milestones', True) or not hist:
        return ''
    parts = []
    for t in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0):
        s = next((r[0] for r in hist if r[1] >= t), None)
        parts.append(f"{t:g} → {'step ' + str(s) if s is not None else 'never'}")
    return 'First step at or above a level: ' + ' · '.join(parts) + '.'


def metrics_table(x):
    m = x.get('metrics') or {}
    if not m or 'err' in m:
        return ''
    names = [('acc', 'cases fully correct'), ('bal_acc', 'balanced accuracy (per output)'), ('p_acc', 'P correct'),
             ('s_acc', 'S correct'), ('q00', 'case 00'), ('q10', 'case 10'), ('q01', 'case 01'), ('q11', 'case 11'),
             ('layouts_solved', 'layouts with every case right'), ('coverage', 'coverage (lit fraction)'),
             ('latency', 'latency (ticks)'), ('peak_on_min', 'weakest firing peak'), ('peak_off_max', 'strongest silent peak'),
             ('bce', 'BCE')]
    rows = []
    for k, label in names:
        if k in m:
            v = m[k]
            if k in ('q00', 'q01') and x.get('layout') in ('random', 'curriculum') and v == 0:
                continue  # inactive cases in the 2-case switch task
            rows.append(f"| {label} | {v:.3f} |" if k not in ('latency',) else f"| {label} | {v:.1f} |")
    return '| metric | value |\n|---|--:|\n' + '\n'.join(rows)


def eval_tables(run):
    rows = evals.list_evals(run)
    if not rows:
        return ''
    out, sec = [], None
    for r in rows:
        if r['section'] != sec:
            sec = r['section']
            out += ['', f"**{sec}**", '', '| eval | gen | n | cases | case 10 | case 11 |', '|---|--:|--:|--:|--:|--:|']
        out.append(f"| {r['name']} | {r['gen'] if r['gen'] is not None else '—'} | {r['n'] or '—'} | {ci(r['cases'])} | "
                   f"{ci(r['case10'])} | {ci(r['case11'])} |")
    return '\n'.join(out).strip()


def link(r):
    return f"`{r}`" if r else '—'


def build(run):
    x = D[run]
    x['_run'] = run
    p = PROSE[run]
    era = ERAS[p['era']]
    ho = held_out(run)
    curve, hist = curve_table(x)
    sett = settings(x.get('loghead') or '')
    when = datetime.datetime.fromtimestamp(x['mtime']).strftime('%Y-%m-%d')
    status = x['status']
    if status == 'running':
        status = "recorded as *running*, but no process is alive: it was stopped without updating its status"
    L = [f"# Run {run} — {p['title']}", '']
    verdict = p['verdict']
    if ho:
        verdict += (f" On the fresh held-out test (seed 777, n = {ho['n']}, gen {ho['gen']}), "
                    f"**{ho['cases'][0] * 100:.1f}%** of episodes were fully correct "
                    f"(95% CI {ho['cases'][1] * 100:.1f}–{ho['cases'][2] * 100:.1f}).")
    L += [f"**Verdict:** {verdict}", '']
    best = x.get('best')
    best_s = f"{best:.4g}" if isinstance(best, (int, float)) else '—'
    info = [('run', f"`{run}` (job{'s' if len(x['jobs']) > 1 else ''} {', '.join('`' + j + '`' for j in x['jobs'])})"),
            ('name', p['name']) if p.get('name') else None,
            ('family', era['name']),
            ('last updated', when),
            ('status', f"{status} at step {x['gen']} / {x['total']}"),
            (f"best training {era['metric']}", best_s),
            ('started from', f"{link(x.get('parent'))} — {x.get('source')}" if x.get('parent') else (x.get('source') or 'not recorded')),
            ('continued by', ', '.join(f"`{c}`" for c in x['children']) or '—')]
    spec = x.get('spec') or {}
    if spec.get('arch'):
        info.append(('architecture', f"`{spec['arch']}`" + (f" · {spec['params']:,} parameters" if spec.get('params') else '')))
    if x.get('bestck'):
        info.append(('best checkpoint', f"`{x['bestck']}` ({x['nck']} saved)"))
    info = [i for i in info if i]
    L += ['| | |', '|---|---|'] + [f"| {k} | {v} |" for k, v in info] + ['']
    L += ['## 1. Question', '', p['question'], '']
    if p.get('hyp'):
        L += [p['hyp'], '']
    L += ['## 2. Methods', '', p.get('era_methods') or era['methods'], '']
    if p.get('methods'):
        L += [p['methods'], '']
    if sett:
        L += ['| setting | value |', '|---|---|'] + [f"| {k} | `{v}` |" for k, v in sett] + ['']
    elif not x.get('loghead'):
        L += ['*No log header was recorded for this run, so its settings are not known beyond the job file.*', '']
    L += [p.get('era_test') or era['test'], '']
    L += ['## 3. Results', '']
    if curve:
        what = "best genome's fitness per generation" if p['era'] == 'cargo' else f"training held-out {era['metric']}"
        L += [f"### Learning curve ({what})", '', curve, '']
        ms = milestones(x, hist)
        if ms:
            L += [ms, '']
    if p.get('results'):
        L += [p['results'], '']
    mt = metrics_table(x)
    if mt:
        L += [f"### Best checkpoint — training held-out set", '', f"`{x['bestck']}`:", '', mt, '']
    et = eval_tables(run)
    if et:
        L += ['### Evaluations (fresh seed 777, 95% Wilson intervals)', '', et, '']
    elif era.get('evaluable'):
        L += ['### Evaluations', '', 'No fresh-seed evaluation exists for this run yet: the numbers above come from the '
              'training held-out set, which was also used to pick checkpoints. ▶ in the Evaluations pane runs the full suite.', '']
    L += ['## 4. Discussion', '', p['discussion'], '', '**Limitations.**', '']
    lim = list(p.get('limits', []))
    if not x.get('loghead'):
        lim.append('No training log was kept, so settings are reconstructed from the job file and checkpoint.')
    if p['era'] == 'v17':
        lim.append('No fresh-seed test: the current code cannot load this architecture, so the training held-out set (128 episodes, also used for checkpoint selection) is all there is.')
    if era.get('evaluable') and not ho:
        lim.append('No fresh-seed test: the training held-out set (128 episodes) also drove checkpoint selection, so its scores are optimistic.')
    if x['status'] in ('stopped', 'running') and (x['gen'] or 0) < (x['total'] or 0):
        lim.append(f"Stopped at step {x['gen']} of {x['total']}; the rest of the schedule was not run.")
    lim.append('One run and one seed, without a matched control.' if not p.get('controlled') else p['controlled'])
    L += [f"- {s}" for s in lim] + ['']
    L += ['## 5. Conclusion and next experiment', '', p['conclusion'], '']
    if p.get('next'):
        L += [f"**Next:** {p['next']}", '']
    L += ['---', '', f"*Written {datetime.date.today().isoformat()} from the run's job file, log, checkpoints and eval files. "
          'The tables refresh if this note is regenerated; the prose does not.*', '']
    return '\n'.join(L)


if __name__ == '__main__':
    os.makedirs(f'{ROOT}/data/runs', exist_ok=True)
    runs = sys.argv[1:] or [r for r in D if r not in SKIP]
    missing = [r for r in runs if r not in PROSE]
    if missing:
        print('no prose for', missing)
    for r in runs:
        if r in PROSE:
            open(f'{ROOT}/data/runs/{r}.md', 'w').write(build(r))
    print('wrote', len([r for r in runs if r in PROSE]))
