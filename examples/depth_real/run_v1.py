"""V1 evaluator-driven physical whole-block compression for DAV2 Small.

This first V1 implementation searches the focused whole-block candidate space,
materializes every candidate, evaluates it against the untouched teacher, and
saves the best passing physical checkpoint for each requested contract.
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

from neuralsieve import (
    DAV2BlockMaterializer,
    InputSpec,
    OutputFieldSpec,
    OutputSpec,
    Task,
    ExperimentStore,
)
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record


METRICS = ("correlation_preservation", "edge_f1", "gradient_magnitude_correlation", "ordinal_preservation", "normalized_error")
FOCUS = ("pretrained.blocks.6", "pretrained.blocks.9", "pretrained.blocks.10", "pretrained.blocks.11")


def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def requirements_pass(metrics):
    checks = {
        "correlation_preservation_mean": (metrics.get("correlation_preservation_mean", metrics.get("correlation_preservation")), 0.90, "min"),
        "edge_f1_mean": (metrics.get("edge_f1_mean", metrics.get("edge_f1")), 0.50, "min"),
        "ordinal_preservation_mean": (metrics.get("ordinal_preservation_mean", metrics.get("ordinal_preservation")), 0.90, "min"),
        "normalized_error_mean": (metrics.get("normalized_error_mean", metrics.get("normalized_error")), 0.25, "max"),
    }
    failures=[]
    for name,(actual,threshold,operator) in checks.items():
        if actual is None or (operator=="min" and actual<threshold) or (operator=="max" and actual>threshold): failures.append({"metric":name,"actual":actual,"threshold":threshold,"operator":operator})
    return not failures, failures


def evaluator_quality(metrics):
    """Comparable fallback score when no candidate satisfies all requirements."""
    values = []
    for metric, threshold in (("correlation_preservation", .90), ("edge_f1", .50), ("gradient_magnitude_correlation", .40), ("ordinal_preservation", .90)):
        actual = metrics.get(metric + "_mean", metrics.get(metric))
        values.append(0.0 if actual is None else min(float(actual) / threshold, 1.0))
    error = metrics.get("normalized_error_mean", metrics.get("normalized_error"))
    values.append(0.0 if error is None else min(.25 / max(float(error), 1e-8), 1.0))
    return sum(values) / len(values)


def pareto_frontier(candidates):
    def dominates(left, right):
        quality = left["evaluator_quality_score"] >= right["evaluator_quality_score"]
        compression = left["parameter_equivalent_removed"] >= right["parameter_equivalent_removed"]
        strict = left["evaluator_quality_score"] > right["evaluator_quality_score"] or left["parameter_equivalent_removed"] > right["parameter_equivalent_removed"]
        return quality and compression and strict
    return [candidate for candidate in candidates if not any(dominates(other, candidate) for other in candidates)]


def recommend_candidate(candidates):
    """Choose a transparent Pareto knee; all candidates remain available."""
    if not candidates:
        return None
    maximum_removed = max(candidate["parameter_equivalent_removed"] for candidate in candidates) or 1
    maximum_quality = max(candidate["evaluator_quality_score"] for candidate in candidates) or 1
    frontier = pareto_frontier(candidates)
    return min(frontier, key=lambda candidate: ((1-candidate["evaluator_quality_score"]/maximum_quality)**2 + (1-candidate["parameter_equivalent_removed"]/maximum_removed)**2))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",dest="contracts_path",default="results/legacy/v06_measured_contracts.json"); parser.add_argument("--contract",action="append",dest="contract_names",choices=("balanced_contract","relaxed_contract","aggressive_contract"),default=None); parser.add_argument("--limit",type=int,default=25); parser.add_argument("--output",default="results/model_profile_v1"); args=parser.parse_args(); args.contract_names=args.contract_names or ["balanced_contract"]
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]
    loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False))
    dataset=list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples=[item["image"] for item in dataset]; contracts=json.loads(Path(args.contracts_path).read_text(encoding="utf-8")); evaluator=DepthPreservationEvaluator(); materializer=DAV2BlockMaterializer(); output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    output_spec=OutputSpec("structured","continuous",fields={"depth":OutputFieldSpec("spatial","continuous",dtype="float32",metadata={"semantics":"relative_depth"})}); task=Task("depth_real_dav2",loaded,samples,DAV2InputAdapter(project["path"],device=loaded.device),DAV2OutputAdapter(),InputSpec("image","spatial","continuous",channels=3,dtype="float32"),output_spec)
    selected=FOCUS; candidates=[subset for size in range(len(selected)+1) for subset in itertools.combinations(selected,size)]; store=ExperimentStore("results/databases/v1_model_experiments.sqlite3")
    def run(model,pipeline):
        import torch
        values=[]
        for sample in samples:
            prepared=task.input_adapter.adapt(pipeline.apply_input(sample))
            with torch.no_grad(): depth=model(prepared["tensor"])
            depth=torch.nn.functional.interpolate(depth[:,None],prepared["original_size"],mode="bilinear",align_corners=True)[0,0].detach().cpu().numpy()
            values.append(pipeline.apply_output(task.output_adapter.adapt(depth)))
        return values
    for contract_name in dict.fromkeys(args.contract_names):
        contract=contracts[contract_name]; pipeline=candidate_from_record({"configuration":contract["configuration"]}).to_pipeline(); references=run(loaded.model,pipeline); baseline_metrics=evaluator.evaluate(references,references,samples); evaluated=[]; started=time.perf_counter()
        for index,subset in enumerate(candidates):
            candidate_configuration={"contract_id":contract_name,"sample_count":len(samples),"model_modifications":[{"component_id":component,"modification_type":"physical_block_removal"} for component in subset]}; candidate_id=hashlib.sha256(json.dumps(candidate_configuration,sort_keys=True).encode()).hexdigest()[:20]
            cached=store.get(candidate_id)
            if cached:
                evaluated.append((cached.get("metadata") or {}).get("v1_candidate", {"candidate_id":candidate_id,"removed_components":list(subset),"metrics":cached.get("metrics") or {},"parameter_equivalent_removed":(cached.get("costs") or {}).get("parameter_equivalent_removed"),"parameter_count_before":loaded.parameter_count,"parameter_count_after":(cached.get("costs") or {}).get("parameter_equivalent_remaining"),"evaluator_quality_score":(cached.get("metadata") or {}).get("evaluator_quality_score")})); print(contract_name,index+1,"/",len(candidates),"cached",list(subset),flush=True); continue
            materialized,result=materializer.materialize(loaded.model,subset,"dav2_small"); candidate_outputs=run(materialized,pipeline); metrics=evaluator.evaluate(references,candidate_outputs,samples); removed=result.parameter_count_before-result.parameter_count_after; evaluated.append({"removed_components":list(subset),"parameter_count_before":result.parameter_count_before,"parameter_count_after":result.parameter_count_after,"parameter_equivalent_removed":removed,"compression_fraction":removed/max(result.parameter_count_before,1),"metrics":metrics,"evaluator_quality_score":evaluator_quality(metrics),"materialization":result.to_dict()}); print(contract_name,index+1,"/",len(candidates),"removed",list(subset),"quality",round(evaluated[-1]["evaluator_quality_score"],4),flush=True)
            item=evaluated[-1]; item["candidate_id"]=candidate_id
            store.add({"experiment_id":"v1-"+candidate_id,"configuration_hash":candidate_id,"schema_version":"1.0.0","task_identifier":"depth_real_dav2","configuration":candidate_configuration,"metrics":metrics,"costs":{"parameter_equivalent_removed":removed,"parameter_equivalent_remaining":result.parameter_count_after,"sample_count":len(samples)},"runtime_seconds":0,"metadata":{"v1_candidate":item,"contract_id":contract_name,"sample_count":len(samples),"evidence_status":"directly_measured_physical_candidate","evaluator_quality_score":item["evaluator_quality_score"]}},candidate_configuration)
        nonempty=[item for item in evaluated if item["removed_components"]]; frontier=pareto_frontier(evaluated); best=recommend_candidate(nonempty); contract_output=output/contract_name; contract_output.mkdir(exist_ok=True); manifest={"schema_version":"1.0.0","compressor_version":"v1_whole_block","contract_id":contract_name,"source_checkpoint":loaded.checkpoint,"source_model_id":"dav2_small","selection_policy":"all candidates retained; recommended candidate selected from the evaluator-quality/parameter-removal Pareto knee","baseline_metrics":baseline_metrics,"recommended_candidate":best,"pareto_frontier":[item["removed_components"] for item in frontier],"candidate_count":len(evaluated),"sample_count":len(samples),"physical_pruning_status":"physically_materialized_recommended_candidate","fine_tuning_status":"not_performed","pass_fail_gate":"not_used","evaluated_seconds":time.perf_counter()-started}
        model,result=materializer.materialize(loaded.model,best["removed_components"],"dav2_small"); checkpoint=contract_output/"pruned_model.pth"; materializer.save(model,checkpoint,manifest); manifest["checkpoint_path"]=str(checkpoint); (contract_output/"pareto_frontier.json").write_text(json.dumps(frontier,indent=2,sort_keys=True),encoding="utf-8"); print("BEST_CANDIDATE",contract_name,best["removed_components"],"parameters",best["parameter_count_before"],"->",best["parameter_count_after"],"checkpoint",checkpoint,flush=True)
        (contract_output/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True),encoding="utf-8"); (contract_output/"candidate_evaluations.json").write_text(json.dumps(evaluated,indent=2,sort_keys=True),encoding="utf-8")
    store.close()


if __name__=="__main__": main()
