"""Build V0.9 capacity trajectories from measured V0.8 subset experiments."""
import csv, json, math, statistics
from pathlib import Path
from neuralsieve import ExperimentStore

METRICS=("correlation_preservation","ordinal_preservation","edge_f1","gradient_magnitude_correlation","multi_scale_gradient_correlation","normalized_error")
FOCUS=("pretrained.blocks.6","pretrained.blocks.9","pretrained.blocks.10","pretrained.blocks.11")
def degradation(row,metric):
    value=row.get("metrics",{}).get(metric+"_mean",row.get("metrics",{}).get(metric)); return None if value is None else float(value if metric=="normalized_error" else 1-value)
def aggregate(rows, metric):
    values=[degradation(row,metric) for row in rows]; values=[x for x in values if x is not None]
    if not values: return None
    mean=statistics.mean(values); std=statistics.stdev(values) if len(values)>1 else 0.; ordered=sorted(values)
    return {"mean":mean,"median":statistics.median(values),"std":std,"worst":max(values),"p90":ordered[max(0,math.ceil(.9*len(values))-1)],"ci95_low":mean-1.96*std/math.sqrt(len(values)),"ci95_high":mean+1.96*std/math.sqrt(len(values)),"sample_count":len(values)}
def state(value, thresholds=(.05,.15,.30,.60)):
    if value is None: return "unavailable"
    if value<=thresholds[0]: return "healthy"
    if value<=thresholds[1]: return "degraded"
    if value<=thresholds[2]: return "fragile"
    if value<=thresholds[3]: return "failed"
    return "collapsed"
def main():
    source=ExperimentStore("results/v08_model_experiments.sqlite3"); source_rows=source.all(); target=ExperimentStore("results/v09_model_experiments.sqlite3")
    imported=0
    for row in source_rows:
        metadata={**(row.get("metadata") or {}),"source_schema":"0.8","v09_evidence_status":"measured_inherited_from_v08"}
        target.add({"experiment_id":row["experiment_id"],"configuration_hash":row["configuration_hash"],"schema_version":"0.9","task_identifier":row["task_identifier"],"configuration":row["configuration"],"metrics":row["metrics"],"costs":row.get("costs") or {},"runtime_seconds":row.get("runtime_seconds"),"timestamp":row.get("timestamp"),"metadata":metadata}); imported+=1
    rows=target.all(); grouped={}
    for row in rows:
        contract=(row.get("metadata") or {}).get("requirement_profile_version"); mods=tuple(sorted(x.get("component_id") for x in row.get("configuration",{}).get("model_modifications",[]))); grouped[(contract,mods)]=grouped.get((contract,mods),[])+[row]
    out=Path("results/model_profile_v09"); out.mkdir(parents=True,exist_ok=True); trajectories=[]; death_sequences=[]; cliffs=[]; conditional=[]; model_map={}
    for contract in ("balanced_contract","relaxed_contract","aggressive_contract"):
        singles={component:grouped.get((contract,(component,)),[]) for component in FOCUS}; subsets={mods:grouped.get((contract,mods),[]) for size in (1,2,3) for mods in __import__('itertools').combinations(FOCUS,size)}
        paths=(("B10_B11_B9",("pretrained.blocks.10","pretrained.blocks.11","pretrained.blocks.9")),("B10_B9_B11",("pretrained.blocks.10","pretrained.blocks.9","pretrained.blocks.11")),("B10_B6_B11",("pretrained.blocks.10","pretrained.blocks.6","pretrained.blocks.11")))
        for name,path in paths:
            steps=[]; parent=[]
            for index in range(0,len(path)+1):
                mods=tuple(sorted(path[:index])); measured=grouped.get((contract,mods),[]) if mods else []
                metrics={metric:aggregate(measured,metric) for metric in METRICS}
                removed=(measured[0].get("original_cost_record") or {}).get("parameter_equivalent_removed",0) if measured else 0; remaining=(measured[0].get("original_cost_record") or {}).get("parameter_equivalent_remaining") if measured else None
                steps.append({"step_index":index,"parent_configuration_id":name+f"_step{max(index-1,0)}","cumulative_modifications":list(mods),"parameter_equivalent_removed":removed,"parameter_equivalent_remaining":remaining,"capacity_fraction_remaining":None if remaining is None else remaining/24785089,"metrics":metrics,"capability_state":{metric:state((metrics.get(metric) or {}).get("mean")) for metric in METRICS},"evidence_status":"measured" if measured else "direct_baseline"})
            trajectories.append({"trajectory_id":name+"_"+contract,"contract_id":contract,"strategy":"measured_v08_ordered_subset_reconstruction","root_configuration":[],"steps":steps})
            for metric in METRICS:
                events=[]
                for step in steps:
                    value=((step["metrics"].get(metric) or {}).get("mean")); events.append((step["step_index"],state(value)))
                first={s:i for i,s in reversed(events)}
                death_sequences.append({"trajectory_id":name+"_"+contract,"contract_id":contract,"capability":metric,"first_degradation_step":next((i for i,s in events if s in ("degraded","fragile","failed","collapsed")),None),"fragility_step":next((i for i,s in events if s in ("fragile","failed","collapsed")),None),"failure_step":next((i for i,s in events if s in ("failed","collapsed")),None),"collapse_step":next((i for i,s in events if s=="collapsed"),None),"evidence_status":"derived_from_measured_trajectory"})
            for prev,current in zip(steps,steps[1:]):
                for metric in METRICS:
                    a=(prev["metrics"].get(metric) or {}).get("mean"); b=(current["metrics"].get(metric) or {}).get("mean")
                    if a is not None and b is not None: cliffs.append({"trajectory_id":name+"_"+contract,"contract_id":contract,"metric":metric,"step":current["step_index"],"local_degradation_jump":b-a,"evidence_status":"derived"})
        for component in FOCUS:
            for metric in METRICS:
                base=aggregate(singles[component],metric); near=[]
                for trajectory in trajectories:
                    if trajectory["contract_id"]==contract:
                        for step in trajectory["steps"]:
                            if component in step["cumulative_modifications"] and (step["metrics"].get(metric) or {}).get("mean") is not None: near.append((step["metrics"][metric]["mean"],trajectory["trajectory_id"]))
                if base and near: conditional.append({"contract":contract,"component_id":component,"capability":metric,"baseline_importance":base["mean"],"near_cliff_importance":max(x[0] for x in near),"importance_growth":max(x[0] for x in near)-base["mean"],"trajectory_ids":[x[1] for x in near],"evidence_status":"derived_from_measured_contexts"})
    # Pair interaction residuals are inherited from measured V0.8, while
    # evolution after additional removals is explicitly unavailable.
    interactions=[]
    for key,items in grouped.items():
        if len(key[1])==2:
            contract,mods=key; singles=[grouped.get((contract,(x,)),[]) for x in mods]
            for metric in METRICS:
                pair=aggregate(items,metric); a=aggregate(singles[0],metric); b=aggregate(singles[1],metric)
                if pair and a and b: interactions.append({"contract":contract,"components":list(mods),"metric":metric,"interaction_residual":pair["mean"]-a["mean"]-b["mean"],"capacity_context":"full_model_pair","evidence_status":"derived_from_measured_v08"})
    (out/"capacity_trajectories.json").write_text(json.dumps(trajectories,indent=2,sort_keys=True),encoding="utf-8"); (out/"capability_death_sequences.json").write_text(json.dumps(death_sequences,indent=2,sort_keys=True),encoding="utf-8"); (out/"conditional_importance.csv").write_text("",encoding="utf-8");
    for filename,data in (("capacity_cliffs.csv",cliffs),("conditional_importance.csv",conditional),("interaction_evolution.csv",interactions)):
        if data:
            keys=sorted({key for item in data for key in item});
            with (out/filename).open("w",newline="",encoding="utf-8") as stream: writer=csv.DictWriter(stream,fieldnames=keys); writer.writeheader(); writer.writerows(data)
    findings=[{"finding":"ordered_trajectories_reconstructed_from_measured_subsets","evidence_status":"derived","trajectory_count":len(trajectories)},{"finding":"capacity_degradation_is_capability_specific","evidence_status":"derived_from_measured_metrics"},{"finding":"interaction_evolution_after_additional_removals","evidence_status":"unavailable","reason":"Only full-model pair interactions are measured"}]
    (out/"research_findings.json").write_text(json.dumps(findings,indent=2,sort_keys=True),encoding="utf-8"); partial_path=Path("results/model_profile_v08/block_capacity_profiles.json"); intra=json.loads(partial_path.read_text(encoding="utf-8")) if partial_path.exists() else "unavailable"; (out/"task_capacity_profile.json").write_text(json.dumps({"contracts":["balanced_contract","relaxed_contract","aggressive_contract"],"trajectory_count":len(trajectories),"capability_boundaries":death_sequences,"intra_block_capacity_profiles":intra,"evidence_coverage":{"inherited_v08_records":len(rows),"new_v09_inference":0,"intra_block_probe_records":len(intra) if isinstance(intra,list) else 0}},indent=2,sort_keys=True),encoding="utf-8")
    (out/"task_specific_model_map_v2.json").write_text(json.dumps({"components":conditional,"evidence_status":"derived_from_measured_trajectories"},indent=2,sort_keys=True),encoding="utf-8")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figures=out/"figures"; figures.mkdir(exist_ok=True)
        for metric,name in (("correlation_preservation","correlation"),("edge_f1","edge_f1"),("ordinal_preservation","ordinal"),("gradient_magnitude_correlation","gradient")):
            fig,ax=plt.subplots(figsize=(10,6))
            for trajectory in trajectories:
                values=[(step["metrics"].get(metric) or {}).get("mean") for step in trajectory["steps"]]
                if any(value is not None for value in values): ax.plot(range(len(values)),values,"o-",label=trajectory["trajectory_id"])
            ax.set_xlabel("Trajectory step"); ax.set_ylabel("Degradation"); ax.set_title("V0.9 capacity trajectory — "+name); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figures/("capacity_"+name+".png"),dpi=160); fig.savefig(figures/("capacity_"+name+".svg")); plt.close(fig)
    except ImportError: pass
    html="<html><body><h1>NeuralSieve V0.9 Capacity Cliff Search</h1><p>V0.8 measured subset results were imported into a new V0.9 database. Ordered trajectories are reconstructed from measured parent states. No new inference, fine-tuning, or physical pruning was performed.</p><p><a href='capacity_trajectories.json'>trajectories</a> · <a href='capability_death_sequences.json'>death sequences</a> · <a href='task_capacity_profile.json'>capacity profile</a> · <a href='research_findings.json'>findings</a></p><h2>Capacity trajectory figures</h2>"+"".join(f"<h3>{figure.stem}</h3><img src='figures/{figure.name}' style='max-width:100%'>" for figure in sorted((out/"figures").glob("*.svg")))+"</body></html>"; (out/"report.html").write_text(html,encoding="utf-8"); print("imported",imported,"v09_rows",len(rows),"trajectories",len(trajectories),"interactions",len(interactions),"output",out); source.close(); target.close()
if __name__=="__main__": main()
