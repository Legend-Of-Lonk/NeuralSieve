"""Generic research-oriented model profile assembly and static visualization."""
import csv, json, math
from dataclasses import dataclass, asdict, field
from pathlib import Path

@dataclass
class ModelProfile:
    schema_version: str = "0.7.1"
    evidence: dict = field(default_factory=dict)
    architecture: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    compute: dict = field(default_factory=dict)
    activation: dict = field(default_factory=dict)
    component_importance: dict = field(default_factory=dict)
    capability_dependencies: dict = field(default_factory=dict)
    task_contract_sensitivity: dict = field(default_factory=dict)
    redundancy: dict = field(default_factory=dict)
    capacity: dict = field(default_factory=dict)
    interactions: dict = field(default_factory=dict)
    pruning_opportunities: dict = field(default_factory=dict)
    runtime: dict = field(default_factory=dict)
    research_summary: dict = field(default_factory=dict)
    def to_dict(self): return asdict(self)
    def save(self, path): Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

PRESERVATION_METRICS = ("correlation_preservation", "ordinal_preservation", "edge_f1", "gradient_magnitude_correlation", "multi_scale_gradient_correlation")
ALL_METRICS = PRESERVATION_METRICS + ("normalized_error",)

def _mean_metric(row, name): return row.get("metrics", {}).get(name + "_mean", row.get("metrics", {}).get(name))

def architecture_inventory(model, model_name=None):
    modules = list(model.named_modules()); leaf = [(n,m) for n,m in modules if not list(m.children())]
    params = list(model.parameters()); total = sum(p.numel() for p in params); trainable = sum(p.numel() for p in params if p.requires_grad)
    types = {}
    for _, module in modules: types[module.__class__.__name__] = types.get(module.__class__.__name__, 0) + 1
    blocks = [n for n,m in modules if n.startswith("pretrained.blocks.") and n.count(".")==2]
    heads = sum(int(getattr(m, "num_heads", 0) or 0) for _,m in modules if hasattr(m,"num_heads"))
    return {"model_name": model_name or model.__class__.__name__, "model_class": model.__class__.__name__, "total_parameters": total, "trainable_parameters": trainable, "frozen_parameters": total-trainable, "module_count": len(modules), "leaf_module_count": len(leaf), "transformer_block_count": len(blocks), "attention_layer_count": sum(1 for n,m in modules if "attn" in n and n.endswith("attn")), "attention_head_count": heads or None, "mlp_layer_count": sum(1 for n,m in modules if n.endswith("mlp")), "convolution_count": sum(1 for _,m in modules if m.__class__.__name__ in {"Conv1d","Conv2d","Conv3d"}), "normalization_count": sum(1 for _,m in modules if "Norm" in m.__class__.__name__), "activation_count": sum(1 for _,m in modules if m.__class__.__name__ in {"GELU","ReLU","SiLU","Sigmoid","Tanh"}), "module_types": types, "evidence_status": "directly_computed"}

def build_model_profile(model, components, records, model_name=None, provenance=None):
    arch=architecture_inventory(model,model_name); component_rows=[]
    for component in components:
        component_rows.append({**component.to_dict(),"parameter_share":(component.parameter_count_estimate or 0)/max(arch["total_parameters"],1),"evidence_status":"directly_computed"})
    contracts=sorted({(r.get("metadata") or {}).get("requirement_profile_version") for r in records})
    importance={}; sensitivity=[]
    for contract in contracts:
        for component in components:
            rows=[r for r in records if (r.get("metadata") or {}).get("requirement_profile_version")==contract and any(x.get("component_id")==component.component_id for x in (r.get("configuration") or {}).get("model_modifications",[]))]
            if not rows: continue
            row=rows[-1]; data={"component_id":component.component_id,"contract":contract,"sample_count":(row.get("normalized_cost_record") or {}).get("sample_count"),"evidence_status":"measured"}
            for metric in ALL_METRICS:
                value=_mean_metric(row,metric)
                if value is None: continue
                data[metric]=value; data[metric+"_delta"]=(value if metric=="normalized_error" else 1-value)
            data["runtime_seconds"]=(row.get("normalized_cost_record") or {}).get("runtime_seconds",row.get("runtime_seconds")); data["parameter_equivalent_removed"]=(row.get("original_cost_record") or {}).get("parameter_equivalent_removed",component.parameter_count_estimate)
            sensitivity.append(data); importance.setdefault(contract,[]).append(data)
    dependencies={}
    for metric in ALL_METRICS:
        items=[]
        for component in components:
            vals=[x.get(metric+"_delta") for x in sensitivity if x["component_id"]==component.component_id and x.get(metric+"_delta") is not None]
            if vals: items.append({"component_id":component.component_id,"mean_degradation":sum(vals)/len(vals),"evidence_status":"measured"})
        dependencies[metric]=sorted(items,key=lambda x:x["mean_degradation"],reverse=True)
    opportunities=[]
    for item in sensitivity:
        impact=sum(item.get(m+"_delta",0) for m in PRESERVATION_METRICS)/len(PRESERVATION_METRICS)
        opportunities.append({"component_id":item["component_id"],"contract":item["contract"],"parameter_equivalent_removed":item.get("parameter_equivalent_removed"),"mean_preservation_degradation":impact,"evidence_status":"measured_single_ablation","status":"candidate_only"})
    type_counts={}
    for c in component_rows: type_counts[c["component_type"]]=type_counts.get(c["component_type"],0)+1
    profile=ModelProfile(architecture={**arch,"major_component_counts":type_counts,"components":component_rows,"evidence_status":"directly_computed"},parameters={"components":component_rows,"evidence_status":"directly_computed"},compute={"status":"unavailable","reason":"No exact DAV2 MAC profiler was run","evidence_status":"unavailable"},activation={"status":"unavailable","reason":"Activation profiling was not requested","evidence_status":"unavailable"},component_importance={"rows":sensitivity,"metrics":ALL_METRICS,"evidence_status":"measured_single_ablation"},capability_dependencies=dependencies,task_contract_sensitivity={"contracts":contracts,"rows":sensitivity,"evidence_status":"measured_single_ablation"},redundancy={"multi_component_interactions":"unavailable","activation_similarity":"unavailable","evidence_status":"unavailable"},capacity={"single_component_only":True,"capacity_curves":"unavailable","evidence_status":"unavailable"},interactions={"status":"unavailable","reason":"No multi-component V0.7 records present","evidence_status":"unavailable"},pruning_opportunities={"candidates":sorted(opportunities,key=lambda x:(-x["parameter_equivalent_removed"],x["mean_preservation_degradation"])),"physical_pruning":"not_performed","evidence_status":"measured_single_ablation"},runtime={"rows":sensitivity,"evidence_status":"measured"},research_summary={"sample_count":max([x.get("sample_count") or 0 for x in sensitivity],default=0),"provenance":provenance or {},"limitations":["single-component ablations only","one-sample ablations in current V0.7 database","MACs and activations unavailable","no physical pruning"]},evidence={"parameter_count":"directly_computed","component_effects":"measured","capability_interpretation":"inferred_from_measured_ablation","compute":"unavailable","activation":"unavailable"})
    return profile

def export_profile_tables(profile, output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    rows=profile.component_importance["rows"]
    def write(name, data):
        if not data: return
        keys=sorted({k for row in data for k in row});
        with (output/name).open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=keys); writer.writeheader(); writer.writerows(data)
    write("component_profile.csv",profile.parameters["components"]); write("capability_dependencies.csv",[{"metric":metric,**item} for metric,items in profile.capability_dependencies.items() for item in items]); write("task_contract_sensitivity.csv",rows); write("pruning_candidates.csv",profile.pruning_opportunities["candidates"])
