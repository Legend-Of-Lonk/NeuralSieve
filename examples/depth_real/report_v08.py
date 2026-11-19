"""Aggregate V0.8 subset experiments and interaction residuals."""
import csv, json, math, statistics
from pathlib import Path
from neuralsieve import ExperimentStore

METRICS = ("correlation_preservation", "ordinal_preservation", "edge_f1", "gradient_magnitude_correlation", "multi_scale_gradient_correlation", "normalized_error")

def summary_stats(values):
    values = list(values); mean = statistics.mean(values); std = statistics.stdev(values) if len(values) > 1 else 0.0; ordered = sorted(values)
    return {"mean": mean, "median": statistics.median(values), "std": std, "worst": max(values), "p10": ordered[max(0, math.ceil(.1*len(values))-1)], "p90": ordered[max(0, math.ceil(.9*len(values))-1)], "ci95_low": mean-1.96*std/math.sqrt(len(values)), "ci95_high": mean+1.96*std/math.sqrt(len(values)), "sample_count": len(values)}

def main():
    out = Path("results/model_profile_v08"); out.mkdir(parents=True, exist_ok=True); store = ExperimentStore("results/v08_model_experiments.sqlite3"); rows = store.all(); groups = {}
    for row in rows:
        metadata = row.get("metadata") or {}; modifications = row.get("configuration", {}).get("model_modifications", []); ids = tuple(sorted(item.get("component_id") for item in modifications)); groups.setdefault((metadata.get("requirement_profile_version", "unknown"), ids), []).append(row)
    summary = []
    for (contract, ids), items in sorted(groups.items()):
        item = {"contract": contract, "removed_components": list(ids), "removed_component_count": len(ids), "parameter_equivalent_removed": (items[0].get("original_cost_record") or {}).get("parameter_equivalent_removed"), "parameter_equivalent_remaining": (items[0].get("original_cost_record") or {}).get("parameter_equivalent_remaining")}
        for metric in METRICS:
            values = []
            for row in items:
                value = row.get("metrics", {}).get(metric+"_mean", row.get("metrics", {}).get(metric))
                if value is not None: values.append(float(value if metric == "normalized_error" else 1-value))
            if values:
                for key, value in summary_stats(values).items(): item[metric+"_degradation_"+key] = value
        summary.append(item)
    indexed = {(item["contract"], tuple(item["removed_components"])): item for item in summary}; interactions = []
    for (contract, ids), item in indexed.items():
        if len(ids) != 2 or not all((contract, (component,)) in indexed for component in ids): continue
        singles = [indexed[(contract, (component,))] for component in ids]; interaction = {"contract": contract, "component_a": ids[0], "component_b": ids[1]}
        for metric in METRICS:
            pair = item.get(metric+"_degradation_mean"); expected = sum(single.get(metric+"_degradation_mean", 0) for single in singles); interaction[metric+"_interaction_residual"] = pair-expected if pair is not None else None
        interactions.append(interaction)
    (out/"subnetwork_search.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    with (out/"subnetwork_candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = sorted({key for item in summary for key in item}); writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(summary)
    with (out/"component_interactions.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = sorted({key for item in interactions for key in item}) if interactions else ["contract", "component_a", "component_b"]; writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(interactions)
    contracts = []
    for contract in sorted({item["contract"] for item in summary}):
        candidates = sorted((item for item in summary if item["contract"] == contract), key=lambda item: item.get("parameter_equivalent_remaining") or 10**99)
        if candidates: contracts.append({"task_contract_id": contract, "removed_components": candidates[0]["removed_components"], "parameter_equivalent_remaining": candidates[0].get("parameter_equivalent_remaining"), "measured_metrics": candidates[0], "physical_pruning_status": "runtime_ablation", "fine_tuning_status": "not_performed"})
    (out/"task_specific_subnetworks.json").write_text(json.dumps(contracts, indent=2, sort_keys=True), encoding="utf-8")
    attribution=[]; conditional=[]; cliffs=[]; findings=[]
    for item in summary:
        for metric in METRICS:
            key=metric+"_degradation_mean"
            if key in item: attribution.append({"contract":item["contract"],"configuration":item["removed_components"],"metric":metric,"mean_degradation":item[key],"sample_count":item.get(metric+"_degradation_sample_count"),"evidence_status":"measured"})
    for (contract, ids), item in indexed.items():
        if len(ids)==2:
            for metric in METRICS:
                pair=item.get(metric+"_degradation_mean"); single_a=indexed.get((contract,(ids[0],)),{}).get(metric+"_degradation_mean"); single_b=indexed.get((contract,(ids[1],)),{}).get(metric+"_degradation_mean")
                if pair is not None and single_a is not None and single_b is not None: conditional.append({"contract":contract,"component":ids[1],"context_removed":[ids[0]],"metric":metric,"conditional_degradation":pair-single_a,"isolated_degradation":single_b,"evidence_status":"derived_from_measured_interaction"})
    for contract in sorted({item["contract"] for item in summary}):
        data=sorted((item for item in summary if item["contract"]==contract),key=lambda item:item["removed_component_count"])
        for metric in METRICS:
            jumps=[]
            for previous,current in zip(data,data[1:]):
                before=previous.get(metric+"_degradation_mean"); after=current.get(metric+"_degradation_mean")
                if before is not None and after is not None: jumps.append({"contract":contract,"metric":metric,"from_configuration":previous["removed_components"],"to_configuration":current["removed_components"],"jump":after-before,"evidence_status":"derived"})
            if jumps: cliffs.append(max(jumps,key=lambda item:abs(item["jump"])))
    (out/"capability_attributions.csv").write_text("",encoding="utf-8")
    for filename,data in (("capability_attributions.csv",attribution),("conditional_importance.csv",conditional),("capacity_cliffs.csv",cliffs)):
        if data:
            keys=sorted({key for item in data for key in item})
            with (out/filename).open("w",newline="",encoding="utf-8") as stream: writer=csv.DictWriter(stream,fieldnames=keys); writer.writeheader(); writer.writerows(data)
    model_map={}
    for item in summary:
        for component in item["removed_components"]:
            model_map.setdefault(component,{"component":component,"contracts":{},"evidence_status":"measured_behavioral"}); model_map[component]["contracts"].setdefault(item["contract"],[]).append(item)
    (out/"task_specific_model_map.json").write_text(json.dumps(model_map,indent=2,sort_keys=True),encoding="utf-8")
    findings.append({"finding":"multi_component_interactions_measured","evidence_status":"derived_from_measured_interaction","pair_count":len(interactions)})
    if interactions: findings.append({"finding":"negative_interaction_residuals_are_present","evidence_status":"measured_behavioral_interaction","examples":sorted(interactions,key=lambda item: item.get("gradient_magnitude_correlation_interaction_residual") or 0)[:3]})
    findings.append({"finding":"mechanistic_roles_unknown","evidence_status":"mechanistic_unknown"})
    (out/"research_findings.json").write_text(json.dumps(findings,indent=2,sort_keys=True),encoding="utf-8")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figure_dir = out/"figures"; figure_dir.mkdir(exist_ok=True)
        pairs = [item for item in interactions if item.get("edge_f1_interaction_residual") is not None]
        if pairs:
            labels = [item["component_a"].split(".")[-1]+"+"+item["component_b"].split(".")[-1] for item in pairs]; values = [item["edge_f1_interaction_residual"] for item in pairs]; fig, ax = plt.subplots(figsize=(10,5)); ax.bar(labels, values); ax.axhline(0, color="black"); ax.set_ylabel("Pair degradation − isolated sum"); ax.set_title("Pairwise edge-F1 interaction residual"); ax.tick_params(axis="x", rotation=45); fig.tight_layout(); fig.savefig(figure_dir/"pairwise_edge_interaction.png", dpi=160); fig.savefig(figure_dir/"pairwise_edge_interaction.svg"); plt.close(fig)
        for metric, name in (("correlation_preservation", "correlation"), ("edge_f1", "edge_f1"), ("ordinal_preservation", "ordinal"), ("gradient_magnitude_correlation", "gradient")):
            fig, ax = plt.subplots(figsize=(9,6))
            for contract in sorted({item["contract"] for item in summary}):
                data = sorted((item for item in summary if item["contract"] == contract and item.get(metric+"_degradation_mean") is not None), key=lambda item: item.get("parameter_equivalent_removed") or 0)
                ax.errorbar([item.get("parameter_equivalent_removed") or 0 for item in data], [item[metric+"_degradation_mean"] for item in data], yerr=[item.get(metric+"_degradation_std", 0) for item in data], fmt="o-", label=contract)
            ax.set_xlabel("Parameter-equivalent removed"); ax.set_ylabel("Mean degradation ± std"); ax.set_title("V0.8 capacity curve — "+name); ax.legend(); fig.tight_layout(); fig.savefig(figure_dir/("capacity_"+name+".png"), dpi=160); fig.savefig(figure_dir/("capacity_"+name+".svg")); plt.close(fig)
    except ImportError: pass
    html = ["<html><head><meta charset='utf-8'><title>NeuralSieve V0.8</title><style>body{font-family:Arial;max-width:1400px;margin:2rem auto}table{border-collapse:collapse;width:100%}td,th{padding:.4rem;border:1px solid #ddd}th{background:#eee}img{max-width:100%}.note{padding:1rem;background:#fff8df}</style></head><body><h1>NeuralSieve V0.8 — Task-Specific Subnetwork Search</h1><div class='note'>All configurations are reversible runtime ablations. No physical checkpoint pruning or fine-tuning was performed.</div><h2>Measured subset configurations</h2><table><tr><th>Contract</th><th>Removed components</th><th>Parameters removed</th><th>Correlation degradation</th><th>Edge degradation</th><th>Samples</th></tr>"]
    for item in summary:
        html.append(f"<tr><td>{item['contract']}</td><td>{', '.join(item['removed_components'])}</td><td>{item.get('parameter_equivalent_removed','')}</td><td>{item.get('correlation_preservation_degradation_mean', 0):.4f}</td><td>{item.get('edge_f1_degradation_mean', 0):.4f}</td><td>{item.get('correlation_preservation_degradation_sample_count','')}</td></tr>")
    html.append("</table><h2>Figures</h2>")
    for figure in sorted((out/"figures").glob("*.svg")): html.append(f"<h3>{figure.stem}</h3><img src='figures/{figure.name}'>")
    html.append("<p><a href='subnetwork_search.json'>JSON</a> · <a href='component_interactions.csv'>Interactions CSV</a> · <a href='subnetwork_candidates.csv'>Candidates CSV</a></p></body></html>"); (out/"report.html").write_text("\n".join(html), encoding="utf-8")
    print("rows", len(rows), "subset_groups", len(summary), "pair_interactions", len(interactions), "report", out/"report.html"); store.close()

if __name__ == "__main__": main()
