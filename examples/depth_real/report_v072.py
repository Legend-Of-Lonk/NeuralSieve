"""Aggregate V0.7.2 per-sample ablations into distributional profiles."""
import csv, json, math, statistics
from pathlib import Path
from neuralsieve import ExperimentStore

METRICS=("correlation_preservation","ordinal_preservation","edge_f1","gradient_magnitude_correlation","multi_scale_gradient_correlation","normalized_error")

def main():
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--config"); args=parser.parse_args()
    profile_data={}
    if args.config:
        import yaml
        profile_data=(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}).get("profiles",{})
    out=Path("results/model_profile_v072"); out.mkdir(parents=True,exist_ok=True); store=ExperimentStore("results/v072_model_experiments.sqlite3"); rows=store.all(); groups={}
    for row in rows:
        meta=row.get("metadata") or {}; mods=row.get("configuration",{}).get("model_modifications",[]); component=(mods[0].get("component_id") if mods else "unknown"); contract=meta.get("requirement_profile_version","unknown"); groups.setdefault((contract,component),[]).append(row)
    summaries=[]
    for (contract,component),items in sorted(groups.items()):
        summary={"contract":contract,"component_id":component,"sample_count":len(items)}
        requirements=profile_data.get(contract.removesuffix("_contract"))
        if requirements:
            passes=[]
            for item in items:
                metrics=item.get("metrics",{}); passes.append(all((metrics.get(metric+"_mean",metrics.get(metric, -float("inf"))) >= rule["mean_min"] if "mean_min" in rule else metrics.get(metric+"_mean",metrics.get(metric, float("inf"))) <= rule["mean_max"]) for metric,rule in requirements.items()))
            summary["pass_rate"]=sum(passes)/len(passes); summary["pass_count"]=sum(passes); summary["requirements_evidence_status"]="measured"
        else: summary["pass_rate"]=None; summary["requirements_evidence_status"]="unavailable"
        for metric in METRICS:
            values=[]
            for item in items:
                value=item.get("metrics",{}).get(metric+"_mean",item.get("metrics",{}).get(metric))
                if value is not None: values.append(float(value if metric=="normalized_error" else 1-value))
            if not values: continue
            mean=statistics.mean(values); std=statistics.stdev(values) if len(values)>1 else 0.0; summary[metric+"_mean_degradation"]=mean; summary[metric+"_median_degradation"]=statistics.median(values); summary[metric+"_std_degradation"]=std; summary[metric+"_worst_degradation"]=max(values); summary[metric+"_p10_degradation"]=sorted(values)[max(0,math.ceil(.10*len(values))-1)]; summary[metric+"_p90_degradation"]=sorted(values)[max(0,math.ceil(.90*len(values))-1)]; summary[metric+"_ci95_low"]=mean-1.96*std/math.sqrt(len(values)); summary[metric+"_ci95_high"]=mean+1.96*std/math.sqrt(len(values))
        summaries.append(summary)
    (out/"distributional_profile.json").write_text(json.dumps(summaries,indent=2,sort_keys=True),encoding="utf-8")
    keys=sorted({key for row in summaries for key in row})
    with (out/"distributional_component_sensitivity.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys); writer.writeheader(); writer.writerows(summaries)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figures=out/"figures"; figures.mkdir(exist_ok=True)
        for contract in sorted({r["contract"] for r in summaries}):
            data=[r for r in summaries if r["contract"]==contract]; labels=[r["component_id"].replace("pretrained.blocks.","B").replace("depth_head.scratch.","D:") for r in data]; means=[r.get("edge_f1_mean_degradation",0) for r in data]; lows=[r.get("edge_f1_ci95_low",x) for r,x in zip(data,means)]; highs=[r.get("edge_f1_ci95_high",x) for r,x in zip(data,means)]; fig,ax=plt.subplots(figsize=(11,6)); ax.errorbar(range(len(labels)),means,yerr=[[max(0,m-l) for m,l in zip(means,lows)],[max(0,h-m) for h,m in zip(highs,means)]],fmt="o"); ax.set_xticks(range(len(labels)),labels,rotation=65,ha="right"); ax.set_ylabel("Edge F1 degradation"); ax.set_title(f"Distributional edge sensitivity — {contract} (95% CI)"); fig.tight_layout(); fig.savefig(figures/(contract+"_edge_errorbars.png"),dpi=160); fig.savefig(figures/(contract+"_edge_errorbars.svg")); plt.close(fig)
    except ImportError: pass
    html=["<!doctype html><html><head><meta charset='utf-8'><title>NeuralSieve V0.7.2 Distributional Sensitivity</title><style>body{font-family:Arial,sans-serif;max-width:1400px;margin:2rem auto;color:#222}table{border-collapse:collapse;width:100%;font-size:.85rem}th,td{border:1px solid #ddd;padding:.4rem}th{background:#f2f2f2;position:sticky;top:0}img{max-width:100%;border:1px solid #ddd;margin-bottom:2rem}.note{background:#fff8df;padding:1rem;border-left:4px solid #d5a400}</style></head><body><h1>NeuralSieve V0.7.2 — Distributional Component Sensitivity</h1>","<div class='note'>Ablations are reversible runtime simulations. Statistics are measured across individual samples. The first-stage sweep uses 10 samples; selected components use 25 samples. No physical pruning was performed.</div><h2>Summary table</h2><table><thead><tr><th>Contract</th><th>Component</th><th>N</th><th>Edge mean</th><th>Edge std</th><th>Edge 95% CI</th><th>Correlation mean</th><th>Ordinal mean</th><th>Gradient mean</th></tr></thead><tbody>"]
    for row in summaries:
        html.append("<tr>"+"".join([f"<td>{row.get(k,'')}</td>" for k in ("contract","component_id","sample_count")])+f"<td>{row.get('edge_f1_mean_degradation',''):.4f}</td><td>{row.get('edge_f1_std_degradation',''):.4f}</td><td>[{row.get('edge_f1_ci95_low',''):.4f}, {row.get('edge_f1_ci95_high',''):.4f}]</td><td>{row.get('correlation_preservation_mean_degradation',''):.4f}</td><td>{row.get('ordinal_preservation_mean_degradation',''):.4f}</td><td>{row.get('gradient_magnitude_correlation_mean_degradation',''):.4f}</td></tr>")
    html.append("</tbody></table><h2>Confidence-interval figures</h2>")
    for figure in sorted((out/"figures").glob("*.svg")): html.append(f"<h3>{figure.stem}</h3><img src='figures/{figure.name}' alt='{figure.stem}'>")
    html.append("<h2>Machine-readable data</h2><p><a href='distributional_profile.json'>JSON profile</a> · <a href='distributional_component_sensitivity.csv'>CSV profile</a></p></body></html>")
    (out/"index.html").write_text("\n".join(html),encoding="utf-8")
    print("rows",len(rows),"groups",len(summaries),"output",out)
    for row in summaries[:6]: print(row["contract"],row["component_id"],"n",row["sample_count"],"edge_mean",round(row.get("edge_f1_mean_degradation",0),4),"edge_ci",round(row.get("edge_f1_ci95_low",0),4),round(row.get("edge_f1_ci95_high",0),4))
    store.close()

if __name__=="__main__": main()
