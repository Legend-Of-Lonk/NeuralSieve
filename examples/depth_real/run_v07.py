"""V0.7 reversible DAV2 structural profiling; no checkpoint surgery."""
import argparse, json, time, uuid
from pathlib import Path
from datetime import datetime, timezone
from neuralsieve import (DatasetRequirement, ExperimentStore, InputSpec, OutputFieldSpec, OutputSpec,
                         Task, TorchHookProfiler)
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record

def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as stream: return yaml.safe_load(stream)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",default="results/v06_measured_contracts.json"); parser.add_argument("--profiles",default=None); parser.add_argument("--limit",type=int,default=10); parser.add_argument("--max-components",type=int,default=100); args=parser.parse_args()
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]
    loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False))
    dataset=list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples=[item["image"] for item in dataset]
    output_spec=OutputSpec("structured","continuous",fields={"depth":OutputFieldSpec("spatial","continuous",dtype="float32",metadata={"semantics":"relative_depth"})})
    task=Task("depth_real_dav2",loaded,samples,DAV2InputAdapter(project["path"],device=loaded.device),DAV2OutputAdapter(),InputSpec("image","spatial","continuous",channels=3,dtype="float32"),output_spec); evaluator=DepthPreservationEvaluator()
    contracts=json.loads(Path(args.contracts).read_text(encoding="utf-8")); profile_data=load_yaml(args.profiles)["profiles"] if args.profiles else config.get("profiles",{})
    profiler=TorchHookProfiler(("transformer_block","decoder_group")); components=profiler.discover_components(loaded.model)[:args.max_components]
    print("MODEL INVENTORY",json.dumps({"parameters":loaded.parameter_count,"components":len(components),"types":{t:sum(c.component_type==t for c in components) for t in sorted({c.component_type for c in components})}},sort_keys=True))
    store=ExperimentStore("results/v07_model_experiments.sqlite3")
    for contract_name in ("balanced_contract","relaxed_contract","aggressive_contract"):
        contract=contracts.get(contract_name)
        if not contract: continue
        candidate=candidate_from_record({"configuration":contract["configuration"]}); pipeline=candidate.to_pipeline()
        def run_model():
            outputs=[]
            for sample in samples:
                adapted=task.input_adapter.adapt(pipeline.apply_input(sample)); raw=loaded(adapted); outputs.append(pipeline.apply_output(task.output_adapter.adapt(raw)))
            return outputs
        reference=run_model(); baseline_metrics=evaluator.evaluate(reference,reference,samples); requirements=[DatasetRequirement(k,**v) for k,v in profile_data.get(contract_name.removesuffix("_contract"),{}).items()]
        for component in components:
            start=time.perf_counter()
            with profiler.ablate(loaded.model,component): candidate_outputs=run_model()
            metrics=evaluator.evaluate(reference,candidate_outputs,samples); checks=[{"metric":req.metric,"passed":req.check(metrics,baseline_metrics)[0]} for req in requirements]
            modified=[{"component_id":component.component_id,"component_type":component.component_type}]
            raw_costs={"parameter_equivalent_remaining":loaded.parameter_count-(component.parameter_count_estimate or 0),"parameter_equivalent_removed":component.parameter_count_estimate,"runtime_seconds":time.perf_counter()-start,"sample_count":len(samples)}
            record={"experiment_id":str(uuid.uuid4()),"canonical_configuration_hash":candidate.canonical_hash()+"-"+component.component_id.replace(".","_"),"timestamp":datetime.now(timezone.utc).isoformat(),"task_id":task.identifier,"teacher_id":"dav2_small","dataset_id":"image_folder","dataset_version":str(config["dataset"].get("path")),"evaluator_version":"DepthPreservationEvaluator-v0.7","requirement_profile_version":contract_name,"proposal_strategy":"single_component_ablation","input_configuration":[t.to_dict() for t in candidate.input_transforms],"model_configuration":modified,"output_configuration":[t.to_dict() for t in candidate.output_transforms],"representation_metadata":{"task_contract_id":contract["configuration_hash"],"simulated_structural_removal":True},"raw_metrics":metrics,"normalized_costs":raw_costs,"runtime":raw_costs["runtime_seconds"],"success_status":"measured","requirement_results":checks}
            store.add_v06(record)
            print(contract_name,component.component_id,"PASS" if all(x["passed"] for x in checks) else "FAIL",component.parameter_count_estimate,round(metrics.get("correlation_preservation_mean",0),4),round(metrics.get("edge_f1_mean",0),4),round(metrics.get("ordinal_preservation_mean",0),4))
    print("saved",len(store.all()),"reversible model-ablation records; physical pruning: none"); store.close()

if __name__=="__main__": main()
