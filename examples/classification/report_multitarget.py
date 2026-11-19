import json, html
from pathlib import Path

def main():
    r=json.loads(Path('results/classification_multitarget/report.json').read_text()); rows=[]
    for model,targets in r['models'].items():
        for target,x in targets.items():
            for c in x['candidates']:
                rows.append((model,target,c['candidate'],c['reduction_fraction']*100,c['metrics']['target_f1'],x['baseline']['target_f1'],c['metrics']['teacher_agreement']))
    body=''.join(f'<tr><td>{html.escape(a)}</td><td>{b}</td><td><code>{html.escape(c)}</code></td><td>{d:.2f}%</td><td>{e:.3f}</td><td>{f:.3f}</td><td>{g:.3f}</td></tr>' for a,b,c,d,e,f,g in rows)
    cards=''.join(f'<div class="card"><h2>{m}</h2>'+''.join(f'<p><b>{t}</b>: baseline F1 {x["baseline"]["target_f1"]:.3f}; best tested F1 {max(c["metrics"]["target_f1"] for c in x["candidates"]):.3f}</p>' for t,x in ts.items())+'</div>' for m,ts in r['models'].items())
    out=Path('results/classification_multitarget/index.html'); out.write_text("<!doctype html><html><head><meta charset='utf-8'><title>NeuralSieve Multi-Target Classification</title><style>body{font-family:system-ui;max-width:1600px;margin:2rem auto;color:#20252b}.cards{display:flex;gap:1rem;flex-wrap:wrap}.card{border:1px solid #ddd;border-radius:8px;padding:1rem;min-width:280px}table{border-collapse:collapse;width:100%;font-size:.85rem}th,td{padding:.5rem;border-bottom:1px solid #ddd;text-align:left}th{background:#edf2f5;position:sticky;top:0}.scroll{overflow:auto;max-height:700px}.muted{color:#66717d}</style></head><body><h1>Multi-Target Structural Pruning</h1><p class='muted'>Targets: tabby cat, golden retriever, and tench. Each target uses all available target images plus an equal number of non-target images. All candidates are retained.</p><div class='cards'>"+cards+"</div><h2>Candidate measurements</h2><div class='scroll'><table><thead><tr><th>Model</th><th>Target</th><th>Candidate</th><th>Reduction</th><th>Candidate F1</th><th>Baseline F1</th><th>Teacher agreement</th></tr></thead><tbody>"+body+"</tbody></table></div><p><a href='report.json'>Raw JSON report</a></p></body></html>",encoding='utf-8'); print('saved',out)
if __name__=='__main__': main()
