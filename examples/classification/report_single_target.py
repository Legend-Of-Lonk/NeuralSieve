"""Build a readable HTML report for the single-target classification run."""
import argparse, html, json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--input",default="results/classification_single_target/report.json"); parser.add_argument("--output",default="results/classification_single_target/index.html"); args=parser.parse_args()
    report=json.loads(Path(args.input).read_text())
    rows=[]
    for name,data in report["models"].items():
        base=data["baseline"]
        for candidate in data["candidates"]:
            m=candidate["metrics"]
            rows.append({"model":name,"candidate":candidate["candidate"],"reduction":candidate["reduction_fraction"]*100,"params":candidate["parameters_after"],"f1":m["target_f1"],"precision":m["target_precision"],"recall":m["target_recall"],"fp":m["target_false_positive_rate"],"agreement":m["teacher_agreement"],"baseline_f1":base["target_f1"]})
    rows_json=json.dumps(rows,sort_keys=True)
    cards=[]
    for name,data in report["models"].items():
        b=data["baseline"]; best=max(data["candidates"],key=lambda c:(c["metrics"]["target_f1"],c["reduction_fraction"]),default=None)
        best_text="No candidates" if best is None else f"{best['candidate']} — {best['reduction_fraction']:.1%} reduction, F1 {best['metrics']['target_f1']:.3f}"
        cards.append(f"<section class='card'><h2>{html.escape(name)}</h2><p><b>Parameters:</b> {data['parameters']:,}</p><p><b>Baseline target F1:</b> {b['target_f1']:.3f}</p><p><b>Baseline precision / recall:</b> {b['target_precision']:.3f} / {b['target_recall']:.3f}</p><p><b>Best tested candidate:</b> {html.escape(best_text)}</p></section>")
    svg="<svg viewBox='0 0 900 320' role='img' aria-label='compression versus target F1'><line x1='60' y1='270' x2='850' y2='270' stroke='#777'/><line x1='60' y1='20' x2='60' y2='270' stroke='#777'/>"+"".join(f"<circle cx='{60+min(r['reduction'],45)/45*790:.1f}' cy='{270-r['f1']*240:.1f}' r='5' class='dot' data-model='{html.escape(r['model'])}'/><title>{html.escape(r['model'])} {html.escape(r['candidate'])}: {r['reduction']:.2f}% / F1 {r['f1']:.3f}</title>" for r in rows)+"<text x='380' y='310'>Parameter reduction (%)</text><text x='8' y='150' transform='rotate(-90 8 150)'>Target F1</text></svg>"
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text("""<!doctype html><html><head><meta charset='utf-8'><title>NeuralSieve Single-Target Classification</title><style>body{font-family:system-ui,Arial;max-width:1600px;margin:2rem auto;color:#20252b;padding:0 1rem}.muted{color:#66717d}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:1rem}.card{border:1px solid #d9e0e5;border-radius:9px;padding:1rem;background:#fff}h2{margin-top:0;color:#1769aa}.plot{border:1px solid #ddd;border-radius:8px;padding:1rem;margin:1rem 0}.plot svg{width:100%;max-height:360px}.dot{fill:#1769aa;opacity:.75}input,select{padding:.5rem;margin:.25rem;border:1px solid #ccd4da;border-radius:5px}table{border-collapse:collapse;width:100%;font-size:.85rem}th,td{padding:.5rem;border-bottom:1px solid #ddd;text-align:left;white-space:nowrap}th{background:#edf2f5;position:sticky;top:0}.scroll{overflow:auto;max-height:650px}.good{color:#176b36}.warn{color:#8a5a00}</style></head><body><h1>Single-Target Classification Report</h1><p class='muted'>Target: ImageNet class 281 — tabby cat. All other classes are treated as non-target. This report contains physical pruning measurements; no pass/fail records were discarded.</p><div class='cards'>"""+"".join(cards)+"""</div><h2>Compression versus target preservation</h2><div class='plot'>"""+svg+"""</div><h2>Candidate measurements</h2><p><input id='search' placeholder='Search model or component'><select id='sort'><option value='f1'>Target F1</option><option value='reduction'>Parameter reduction</option><option value='agreement'>Teacher agreement</option><option value='fp'>False-positive rate</option></select></p><div class='scroll'><table><thead><tr><th>Model</th><th>Candidate</th><th>Reduction</th><th>Parameters</th><th>Target F1</th><th>Precision</th><th>Recall</th><th>False-positive rate</th><th>Teacher agreement</th><th>Baseline F1</th></tr></thead><tbody id='body'></tbody></table></div><p><a href='report.json'>Raw report JSON</a></p><script>const data="""+rows_json+""";const body=document.getElementById('body');function render(){const q=document.getElementById('search').value.toLowerCase(),k=document.getElementById('sort').value;const rows=data.filter(x=>(x.model+' '+x.candidate).toLowerCase().includes(q)).sort((a,b)=>b[k]-a[k]);body.innerHTML=rows.map(x=>`<tr><td>${x.model}</td><td><code>${x.candidate}</code></td><td>${x.reduction.toFixed(2)}%</td><td>${x.params.toLocaleString()}</td><td>${x.f1.toFixed(3)}</td><td>${x.precision.toFixed(3)}</td><td>${x.recall.toFixed(3)}</td><td>${x.fp.toFixed(3)}</td><td>${x.agreement.toFixed(3)}</td><td>${x.baseline_f1.toFixed(3)}</td></tr>`).join('')}document.getElementById('search').oninput=render;document.getElementById('sort').onchange=render;render();</script></body></html>""",encoding="utf-8")
    print("saved",output)


if __name__=="__main__": main()
