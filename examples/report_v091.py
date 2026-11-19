"""Aggregate directly measured V0.9.1 conditional probes.

This module is analysis-only. It reads the immutable probe database and
writes derived artifacts; it never modifies experiment records.
"""
import csv
from html import escape
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from neuralsieve import ExperimentStore

METRICS = ("correlation_preservation", "ordinal_preservation", "edge_f1", "gradient_magnitude_correlation", "multi_scale_gradient_correlation", "normalized_error")
FOCUS = ("pretrained.blocks.6", "pretrained.blocks.9", "pretrained.blocks.10", "pretrained.blocks.11")
TOTAL_PARAMETERS = 24_785_089
PATHS = (
    ("trajectory_B10_B11_B9", ("pretrained.blocks.10", "pretrained.blocks.11", "pretrained.blocks.9")),
    ("trajectory_B10_B9_B11", ("pretrained.blocks.10", "pretrained.blocks.9", "pretrained.blocks.11")),
    ("trajectory_B10_B6_B11", ("pretrained.blocks.10", "pretrained.blocks.6", "pretrained.blocks.11")),
)

def stat(values):
    values = [float(value) for value in values if value is not None]
    if not values: return None
    mean = statistics.mean(values); std = statistics.stdev(values) if len(values) > 1 else 0.; ordered = sorted(values)
    return {"mean": mean, "median": statistics.median(values), "std": std, "worst": max(values), "p10": ordered[max(0, math.ceil(.1*len(values))-1)], "p90": ordered[max(0, math.ceil(.9*len(values))-1)], "ci95_low": mean-1.96*std/math.sqrt(len(values)), "ci95_high": mean+1.96*std/math.sqrt(len(values)), "sample_count": len(values), "fraction_harmed": sum(value > 0 for value in values)/len(values), "fraction_improved": sum(value < 0 for value in values)/len(values)}

def capability_state(degradation, thresholds=(.05, .15, .30, .60)):
    if degradation is None: return "unavailable"
    if degradation <= thresholds[0]: return "healthy"
    if degradation <= thresholds[1]: return "degraded"
    if degradation <= thresholds[2]: return "fragile"
    if degradation <= thresholds[3]: return "failed"
    return "collapsed"

def metadata(row):
    value = row.get("metadata") or {}
    return value, value.get("representation_metadata") or {}

def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        meta, rep = metadata(row)
        if rep.get("probe_kind") == "joint_pair":
            continue
        groups[(meta.get("requirement_profile_version", "unknown"), rep.get("base_state_id", "unknown"), rep.get("conditional_component", "unknown"))].append(row)
    return groups

def probe_summary(contract, state_id, component, rows):
    item = {"contract": contract, "base_state_id": state_id, "component_id": component, "sample_count": len(rows), "sample_indices": sorted(rep.get("sample_index") for _, rep in (metadata(row) for row in rows)), "evidence_status": "directly_measured_conditional" if len(rows) >= 5 else "screening"}
    first = rows[0]; costs = first.get("original_cost_record") or {}
    item["parameter_equivalent_removed"] = costs.get("parameter_equivalent_removed"); item["parameter_equivalent_remaining"] = costs.get("parameter_equivalent_remaining")
    for metric in METRICS:
        meta_values = [metadata(row)[0] for row in rows]
        sources = (("conditional_degradation", [(value.get("conditional_metrics") or {}).get(metric) for value in meta_values]), ("absolute_degradation", [(value.get("absolute_degradation") or {}).get(metric) for value in meta_values]), ("base_state_metric", [(value.get("base_state_metrics") or {}).get(metric) for value in meta_values]), ("modified_metric", [(row.get("metrics") or {}).get(metric) for row in rows]))
        for prefix, values in sources:
            summary = stat(values)
            if summary:
                for key, value in summary.items(): item[f"{metric}_{prefix}_{key}"] = value
    return item

def state_summary(state_id, contract, path_name, depth, summaries):
    relevant = [item for item in summaries if item["base_state_id"] == state_id]
    state = {"state_id": state_id, "parent_state_id": None if depth == 0 else f"{path_name}_step{depth-1}_{contract}", "contract_id": contract, "trajectory_id": f"{path_name}_{contract}", "step_index": depth, "cumulative_modifications": [], "measured_metrics": {}, "capability_states": {}, "evidence_status": "directly_measured_state_baseline" if relevant else "unavailable"}
    for metric in METRICS:
        value = next((item.get(f"{metric}_base_state_metric_mean") for item in relevant if item.get(f"{metric}_base_state_metric_mean") is not None), None)
        degradation = value if metric == "normalized_error" else (None if value is None else 1-value)
        state["measured_metrics"][metric] = {"value": value, "degradation": degradation, "sample_count": max((item.get(f"{metric}_base_state_metric_sample_count", 0) for item in relevant), default=0)}
        state["capability_states"][metric] = capability_state(degradation)
    if relevant:
        state["parameter_equivalent_removed"] = relevant[0].get("parameter_equivalent_removed"); state["parameter_equivalent_remaining"] = relevant[0].get("parameter_equivalent_remaining")
    return state

def write_csv(path, rows):
    keys = sorted({key for row in rows for key in row}) if rows else ["evidence_status", "reason"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(rows)

def main():
    output = Path("results/model_profile_v091"); output.mkdir(parents=True, exist_ok=True)
    store = ExperimentStore("results/databases/v091_model_experiments.sqlite3"); rows = store.all(); groups = group_rows(rows)
    summaries = [probe_summary(contract, state_id, component, items) for (contract, state_id, component), items in sorted(groups.items())]
    by_state = defaultdict(list)
    for item in summaries: by_state[item["base_state_id"]].append(item)
    write_csv(output/"conditional_component_probes.csv", summaries)
    (output/"conditional_importance.json").write_text(json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8")
    trajectories=[]; nodes=[]; edges=[]; deaths=[]; cliffs=[]; criticality=[]
    for contract in ("balanced_contract", "relaxed_contract", "aggressive_contract"):
        for path_name, path in PATHS:
            states=[]
            for depth in range(len(path)+1):
                state_id=f"{path_name}_step{depth}_{contract}"; state=state_summary(state_id, contract, path_name, depth, summaries); state["cumulative_modifications"]=list(path[:depth]); states.append(state); nodes.append(state)
                for probe in by_state.get(state_id, []):
                    edges.append({"base_state_id":state_id,"component_id":probe["component_id"],"contract_id":contract,"candidate_modification":[*path[:depth],probe["component_id"]],"sample_count":probe["sample_count"],"evidence_status":probe["evidence_status"],"conditional_importance":{metric:probe.get(f"{metric}_conditional_degradation_mean") for metric in METRICS}})
            trajectory_id=f"{path_name}_{contract}"; trajectories.append({"trajectory_id":trajectory_id,"contract_id":contract,"strategy":"direct_conditional_reprofiling","steps":states,"evidence_status":"directly_measured_state_baselines_and_conditional_probes"})
            for metric in METRICS:
                available=[(state["step_index"],state["measured_metrics"][metric]["degradation"]) for state in states if state["measured_metrics"][metric]["degradation"] is not None]; statuses=[(step,capability_state(value)) for step,value in available]
                deaths.append({"trajectory_id":trajectory_id,"contract_id":contract,"capability":metric,"first_degradation_step":next((step for step,status in statuses if status!="healthy"),None),"fragility_step":next((step for step,status in statuses if status in ("fragile","failed","collapsed")),None),"failure_step":next((step for step,status in statuses if status in ("failed","collapsed")),None),"collapse_step":next((step for step,status in statuses if status=="collapsed"),None),"evidence_status":"derived_from_direct_measurement"})
                for before, after in zip(states, states[1:]):
                    old=before["measured_metrics"][metric]["degradation"]; new=after["measured_metrics"][metric]["degradation"]
                    if old is not None and new is not None:
                        old_status = capability_state(old); new_status = capability_state(new)
                        cliffs.append({"trajectory_id":trajectory_id,"contract_id":contract,"capability":metric,"step":after["step_index"],"capacity_fraction_before":(before.get("parameter_equivalent_remaining") or 0)/TOTAL_PARAMETERS,"capacity_fraction_after":(after.get("parameter_equivalent_remaining") or 0)/TOTAL_PARAMETERS,"capacity_cliff_observed":new_status in ("failed","collapsed") and old_status not in ("failed","collapsed"),"safe_capacity_fraction":(before.get("parameter_equivalent_remaining") or 0)/TOTAL_PARAMETERS if new_status in ("failed","collapsed") and old_status not in ("failed","collapsed") else None,"failed_capacity_fraction":(after.get("parameter_equivalent_remaining") or 0)/TOTAL_PARAMETERS if new_status in ("failed","collapsed") and old_status not in ("failed","collapsed") else None,"local_degradation_jump":new-old,"evidence_status":"derived_from_direct_measurement"})
        for component in FOCUS:
            baseline_by_metric={metric:next((item.get(f"{metric}_conditional_degradation_mean") for item in summaries if item["contract"]==contract and item["component_id"]==component and "step0" in item["base_state_id"]),None) for metric in METRICS}
            for item in summaries:
                if item["contract"] != contract: continue
                for metric, baseline in baseline_by_metric.items():
                    current=item.get(f"{metric}_conditional_degradation_mean")
                    if item["component_id"]==component and current is not None and baseline is not None and current-baseline > .05:
                        criticality.append({"base_state_id":item["base_state_id"],"component_id":component,"contract":contract,"capability":metric,"importance_before":baseline,"conditional_importance":current,"importance_growth":current-baseline,"cliff_triggered":capability_state(current) in ("failed","collapsed"),"evidence_status":"directly_measured_conditional"})
    single_index={(item["contract"],item["base_state_id"],item["component_id"]):item for item in summaries}
    pair_groups=defaultdict(list)
    for row in rows:
        meta, rep=metadata(row)
        if rep.get("probe_kind")=="joint_pair": pair_groups[(meta.get("requirement_profile_version"),rep.get("base_state_id"),rep.get("conditional_component"))].append(row)
    interaction_rows=[]
    for (contract,state_id,pair_id), pair_items in sorted(pair_groups.items()):
        pair_components=pair_id.split("+")
        if len(pair_components)!=2: continue
        pair_summary=probe_summary(contract,state_id,pair_id,pair_items)
        left=single_index.get((contract,state_id,pair_components[0])); right=single_index.get((contract,state_id,pair_components[1]))
        for metric in METRICS:
            pair_value=pair_summary.get(f"{metric}_conditional_degradation_mean")
            left_value=left.get(f"{metric}_conditional_degradation_mean") if left else None; right_value=right.get(f"{metric}_conditional_degradation_mean") if right else None
            interaction_rows.append({"contract":contract,"base_state_id":state_id,"component_a":pair_components[0],"component_b":pair_components[1],"metric":metric,"joint_conditional_degradation":pair_value,"single_a_conditional_degradation":left_value,"single_b_conditional_degradation":right_value,"interaction_residual":None if None in (pair_value,left_value,right_value) else pair_value-left_value-right_value,"sample_count":pair_summary.get(f"{metric}_conditional_degradation_sample_count"),"evidence_status":"directly_measured_pair_interaction" if pair_summary.get("sample_count",0)>=5 else "screening"})
    if not interaction_rows: interaction_rows=[{"evidence_status":"unavailable","reason":"No directly measured joint A+B probe from the same damaged base state"}]
    block_path=Path("results/model_profile_v08/block_capacity_profiles.json")
    block_capacity=json.loads(block_path.read_text(encoding="utf-8")) if block_path.exists() else {"evidence_status":"unavailable","reason":"No intra-block V0.9.1 measurements available"}
    role_transitions=[{"evidence_status":"unavailable","reason":"Functional role labels require an explicit validated attribution policy"}]
    (output/"conditional_search_tree.json").write_text(json.dumps({"nodes":nodes,"edges":edges},indent=2,sort_keys=True),encoding="utf-8")
    (output/"direct_capacity_trajectories.json").write_text(json.dumps(trajectories,indent=2,sort_keys=True),encoding="utf-8")
    (output/"direct_capability_death_sequences.json").write_text(json.dumps(deaths,indent=2,sort_keys=True),encoding="utf-8")
    (output/"conditional_criticality_events.json").write_text(json.dumps(criticality,indent=2,sort_keys=True),encoding="utf-8")
    write_csv(output/"interaction_evolution.csv", interaction_rows)
    (output/"conditional_block_capacity.json").write_text(json.dumps(block_capacity,indent=2,sort_keys=True),encoding="utf-8")
    (output/"functional_role_transitions.json").write_text(json.dumps(role_transitions,indent=2,sort_keys=True),encoding="utf-8")
    write_csv(output/"capacity_cliff_intervals.csv", cliffs)
    evidence={"direct_probe_records":len(rows),"conditional_probe_groups":len(summaries),"directly_measured_groups":sum(item["evidence_status"]=="directly_measured_conditional" for item in summaries),"screening_groups":sum(item["evidence_status"]=="screening" for item in summaries),"direct_trajectories":len(trajectories),"criticality_events":len(criticality),"interaction_evolution":"directly_measured" if interaction_rows and interaction_rows[0].get("evidence_status") != "unavailable" else "unavailable","conditional_intra_block_profile":"inherited_or_unavailable"}
    profile={"contracts":["balanced_contract","relaxed_contract","aggressive_contract"],"trajectories":trajectories,"capability_death_sequences":deaths,"capacity_cliff_intervals":cliffs,"evidence_coverage":evidence,"evidence_status":"directly_measured_conditional_with_explicit_gaps"}
    (output/"task_capacity_profile_v2.json").write_text(json.dumps(profile,indent=2,sort_keys=True),encoding="utf-8")
    (output/"task_specific_model_map_v3.json").write_text(json.dumps({"conditional_importance":summaries,"evidence_status":"directly_measured_conditional"},indent=2,sort_keys=True),encoding="utf-8")
    findings=[{"finding":"conditional_importance_was_directly_measured_from_damaged_states","count":len(summaries),"evidence_status":"directly_measured_conditional"},{"finding":"screening_groups_have_lower_sample_count","count":evidence["screening_groups"],"evidence_status":"directly_measured_conditional"},{"finding":"joint_interaction_evolution","evidence_status":evidence["interaction_evolution"],**({"reason":interaction_rows[0]["reason"]} if evidence["interaction_evolution"]=="unavailable" else {"row_count":len(interaction_rows)})},{"finding":"functional_mechanisms","evidence_status":"mechanistic_unknown"}]
    (output/"research_findings.json").write_text(json.dumps(findings,indent=2,sort_keys=True),encoding="utf-8")
    figure_dir=output/"figures"; figure_dir.mkdir(exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        def plot_metrics(metrics, filename, title):
            fig, axes=plt.subplots(len(metrics), 1, figsize=(13, 3.1*len(metrics)), sharex=True)
            axes=[axes] if len(metrics)==1 else list(axes)
            for axis, metric in zip(axes, metrics):
                for trajectory in trajectories:
                    values=[step["measured_metrics"][metric]["degradation"] for step in trajectory["steps"]]
                    axis.plot(range(len(values)), values, marker="o", linewidth=2, label=trajectory["trajectory_id"].replace("trajectory_", "").replace("_balanced_contract", " / balanced").replace("_relaxed_contract", " / relaxed").replace("_aggressive_contract", " / aggressive"))
                axis.axhline(.05, color="#999", linestyle=":", linewidth=1); axis.axhline(.30, color="#d77", linestyle="--", linewidth=1)
                axis.set_ylabel(metric.replace("_", " ")); axis.grid(alpha=.2)
            axes[-1].set_xlabel("Ablation step (0 = original teacher)"); axes[0].legend(fontsize=7, ncol=2, loc="upper left"); fig.suptitle(title, y=.995); fig.tight_layout(); fig.savefig(figure_dir/(filename+".png"), dpi=150); fig.savefig(figure_dir/(filename+".svg")); plt.close(fig)
        plot_metrics(("gradient_magnitude_correlation", "multi_scale_gradient_correlation", "edge_f1"), "capability_degradation_local_detail", "Fine/local capability degradation versus original teacher")
        plot_metrics(("correlation_preservation", "ordinal_preservation", "normalized_error"), "capability_degradation_global_depth", "Global depth capability degradation versus original teacher")
        baseline_items=[item for item in summaries if "step0" in item["base_state_id"] and item["component_id"] in FOCUS and item.get("contract")=="balanced_contract"]
        if baseline_items:
            labels=[item["component_id"].split(".")[-1].replace("blocks", "B") for item in baseline_items]; values=[item.get("gradient_magnitude_correlation_conditional_degradation_mean", 0) for item in baseline_items]; edge_values=[item.get("edge_f1_conditional_degradation_mean", 0) for item in baseline_items]; x=list(range(len(labels))); width=.36; fig, axis=plt.subplots(figsize=(9,5)); axis.bar([i-width/2 for i in x], values, width, label="Gradient"); axis.bar([i+width/2 for i in x], edge_values, width, label="Edge F1"); axis.set_xticks(x, labels); axis.set_ylabel("Mean degradation"); axis.set_title("Balanced full-model component sensitivity"); axis.axhline(.05,color="#999",linestyle=":"); axis.legend(); axis.grid(axis="y",alpha=.2); fig.tight_layout(); fig.savefig(figure_dir/"baseline_gradient_edge_comparison.png",dpi=150); fig.savefig(figure_dir/"baseline_gradient_edge_comparison.svg"); plt.close(fig)
    except ImportError:
        pass
    def number(value, digits=3):
        return "—" if value is None else f"{float(value):.{digits}f}"
    def label(value):
        return escape(str(value).replace("pretrained.blocks.", "B").replace("_", " "))
    cliff_count=sum(1 for item in cliffs if item.get("capacity_cliff_observed"))
    summary_cards=(f"<div class='cards'><div><strong>{len(rows):,}</strong><span>raw probe records</span></div><div><strong>{len(summaries)}</strong><span>conditional groups</span></div><div><strong>{len(trajectories)}</strong><span>direct trajectories</span></div><div><strong>{cliff_count}</strong><span>observed cliff transitions</span></div></div>")
    findings_html="".join(f"<li><strong>{escape(item['finding'].replace('_',' ').capitalize())}</strong> <small>{escape(item.get('evidence_status',''))}</small>{('<br><span>'+escape(str(item.get('reason'))+'</span>')) if item.get('reason') else ''}</li>" for item in findings)
    trajectory_rows=[]
    for trajectory in trajectories:
        final=trajectory["steps"][-1]; failed=sum(value in ("failed","collapsed") for value in final["capability_states"].values())
        trajectory_rows.append(f"<tr><td>{label(trajectory['contract_id'])}</td><td>{label(trajectory['trajectory_id'].split('_'+trajectory['contract_id'])[0])}</td><td>{number(final.get('parameter_equivalent_remaining',0)/TOTAL_PARAMETERS*100,1)}%</td><td>{failed}</td><td><span class='tag direct'>direct</span></td></tr>")
    probe_rows=[]
    for item in summaries:
        probe_rows.append("<tr>"+"".join((f"<td>{label(item.get('contract'))}</td>",f"<td>{label(item.get('base_state_id'))}</td>",f"<td>{label(item.get('component_id'))}</td>",f"<td>{item.get('sample_count','')}</td>",f"<td>{number(item.get('gradient_magnitude_correlation_conditional_degradation_mean'))}</td>",f"<td>{number(item.get('edge_f1_conditional_degradation_mean'))}</td>",f"<td><span class='tag {'direct' if item.get('evidence_status')=='directly_measured_conditional' else 'screening'}'>{escape(item.get('evidence_status',''))}</span></td>"))+"</tr>")
    links=" · ".join(f"<a href='{name}'>{text}</a>" for name,text in (("conditional_importance.json","all probe summaries"),("conditional_search_tree.json","search tree"),("direct_capacity_trajectories.json","trajectories"),("direct_capability_death_sequences.json","death sequences"),("conditional_criticality_events.json","criticality events"),("capacity_cliff_intervals.csv","cliff CSV"),("research_findings.json","machine-readable findings")))
    architecture_image="../model_profile/figures/architecture_overview.svg"
    figure_links="".join(f"<figure><img src='figures/{name}.svg'><figcaption>{caption}</figcaption></figure>" for name,caption in (("capability_degradation_local_detail","Gradient, multiscale-gradient, and edge degradation"),("capability_degradation_global_depth","Correlation, ordinal, and normalized-error degradation"),("baseline_gradient_edge_comparison","Full-model component sensitivity: gradient versus edge")))
    html="""<!doctype html><html><head><meta charset='utf-8'><title>NeuralSieve V0.9.1</title><style>
    :root{--ink:#20252b;--muted:#66717d;--line:#dfe4e8;--blue:#1769aa;--bg:#f7f9fb;--yellow:#fff4cc}*{box-sizing:border-box}body{font-family:system-ui,-apple-system,Segoe UI,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.45;margin:0}main{max-width:1500px;margin:0 auto;padding:2.5rem 2rem 4rem}h1{font-size:2rem;margin:.2rem 0}.subtitle{color:var(--muted);font-size:1.05rem}.panel{background:white;border:1px solid var(--line);border-radius:10px;padding:1.2rem;margin:1.2rem 0;box-shadow:0 1px 2px #00000008}.note{background:var(--yellow);border-color:#ead99b}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem;margin:1.2rem 0}.cards div{background:white;border:1px solid var(--line);border-radius:10px;padding:1rem}.cards strong{display:block;font-size:1.7rem;color:var(--blue)}.cards span{color:var(--muted);font-size:.9rem}table{border-collapse:collapse;width:100%;font-size:.86rem;background:white}td,th{padding:.55rem .6rem;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:#eef2f5;position:sticky;top:0}.scroll{overflow:auto;max-height:650px}.tag{display:inline-block;border-radius:99px;padding:.12rem .45rem;font-size:.72rem}.direct{background:#dff3e5;color:#176b36}.screening{background:#fff0c2;color:#765600}small{color:var(--muted);font-weight:normal}.muted{color:var(--muted)}a{color:var(--blue)}li{margin:.55rem 0}figure{margin:1rem 0}figure img{width:100%;max-height:800px}figcaption{color:var(--muted);font-size:.9rem}@media(max-width:800px){.cards{grid-template-columns:repeat(2,1fr)}main{padding:1rem}}
    </style></head><body><main><h1>NeuralSieve V0.9.1</h1><p class='subtitle'>Direct conditional re-profiling of Depth Anything V2 Small</p>
    <div class='panel note'><strong>How to read this report.</strong> Each conditional probe compares the same samples on a damaged base state and after one additional runtime ablation. Positive conditional degradation means the additional removal harmed the metric. These are runtime ablations with parameter-equivalent accounting; no checkpoint was physically pruned and no recovery training was performed.</div>
    """+summary_cards+"<section class='panel'><h2>Executive summary</h2><ul>"+findings_html+"</ul></section><section class='panel'><h2>Performance versus the original teacher</h2><p class='muted'>The teacher is step 0. Higher curves mean greater degradation. Dotted and dashed guides indicate the healthy/degraded and fragile/failed boundaries used by the analysis.</p>"+figure_links+"</section><section class='panel'><h2>Profiled architecture</h2><p>The architecture profile is inherited from the measured DAV2 Small inventory. The highlighted experiments use transformer blocks B6, B9, B10, and B11. Runtime ablation does not physically remove checkpoint weights.</p><img src='"+architecture_image+"' style='width:100%;max-height:850px'><p><a href='../model_profile/model_profile.json'>Full architecture profile JSON</a></p></section><section class='panel'><h2>Measured trajectories</h2><p class='muted'>The table shows the final state of each directly evaluated path. Failure count is the number of capabilities classified as failed or collapsed at that state.</p><div class='scroll'><table><tr><th>Contract</th><th>Path</th><th>Capacity remaining</th><th>Failed capabilities</th><th>Evidence</th></tr>"+"".join(trajectory_rows)+"</table></div></section><section class='panel'><h2>Conditional probe table</h2><p class='muted'>N=25 is the preferred focused sample size. Gradient and edge degradation are shown explicitly here as paired conditional changes from each damaged base state.</p><div class='scroll'><table><tr><th>Contract</th><th>Damaged base state</th><th>Next component</th><th>N</th><th>Gradient degradation</th><th>Edge degradation</th><th>Evidence</th></tr>"+"".join(probe_rows)+"</table></div></section><section class='panel'><h2>Artifacts and provenance</h2><p>"+links+"</p><p class='muted'>Direct probe records: "+str(len(rows))+" · conditional groups: "+str(len(summaries))+" · screening groups: "+str(evidence["screening_groups"])+" · interaction evolution: "+escape(evidence["interaction_evolution"])+".</p></section></main></body></html>"
    (output/"report.html").write_text(html,encoding="utf-8")
    print("probe_records",len(rows),"groups",len(summaries),"trajectories",len(trajectories),"criticality_events",len(criticality),"output",output)
    store.close()

if __name__ == "__main__": main()
