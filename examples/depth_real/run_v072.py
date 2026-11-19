"""V0.7.2 distributional reversible component sensitivity sweep."""
import argparse, json, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from neuralsieve import DatasetRequirement, ExperimentStore, InputSpec, OutputFieldSpec, OutputSpec, Task, TorchHookProfiler
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record

def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as stream: return yaml.safe_load(stream)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",default="results/v06_measured_contracts.json"); parser.add_argument("--limit",type=int,default=10); parser.add_argument("--max-components",type=int,default=16); parser.add_argument("--component",action="append",default=[]); args=parser.parse_args()
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]
    loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False))
    dataset=list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples=[item["image"] for item in dataset]; identifiers=[item["identifier"] for item in dataset]
    output_spec=OutputSpec("structured","continuous",fields={"depth":OutputFieldSpec("spatial","continuous",dtype="float32",metadata={"semantics":"relative_depth"})})
    task=Task("depth_real_dav2",loaded,samples,DAV2InputAdapter(project["path"],device=loaded.device),DAV2OutputAdapter(),InputSpec("image","spatial","continuous",channels=3,dtype="float32"),output_spec); evaluator=DepthPreservationEvaluator()
    contracts=json.loads(Path(args.contracts).read_text(encoding="utf-8")); profile_data=config.get("profiles",{})
    profiler=TorchHookProfiler(("transformer_block","decoder_group")); components=profiler.discover_components(loaded.model)[:args.max_components]
    if args.component: components=[c for c in components if c.component_id in args.component]
    store=ExperimentStore("results/v072_model_experiments.sqlite3"); total=0
    for contract_name in ("balanced_contract","relaxed_contract","aggressive_contract"):
        contract=contracts.get(contract_name)
        if not contract: continue
        candidate=candidate_from_record({"configuration":contract["configuration"]}); pipeline=candidate.to_pipeline()
        def run_one(sample, model=None):
            adapted=task.input_adapter.adapt(pipeline.apply_input(sample)); raw=loaded(adapted); return pipeline.apply_output(task.output_adapter.adapt(raw))
        references=[run_one(sample) for sample in samples]
        requirements=[DatasetRequirement(k,**v) for k,v in profile_data.get(contract_name.removesuffix("_contract"),{}).items()]
        for component in components:
            started=time.perf_counter()
            with profiler.ablate(loaded.model,component): candidates=[run_one(sample) for sample in samples]
            elapsed=time.perf_counter()-started
            for index,(sample_id,reference,candidate_output) in enumerate(zip(identifiers,references,candidates)):
                metrics=evaluator.evaluate([reference],[candidate_output],[samples[index]])
                checks=[{"metric":req.metric,"passed":req.check(metrics,metrics)[0]} for req in requirements]
                record={"experiment_id":str(uuid.uuid4()),"canonical_configuration_hash":candidate.canonical_hash()+"-"+component.component_id.replace(".","_")+f"-sample{index}-v072","timestamp":datetime.now(timezone.utc).isoformat(),"task_id":task.identifier,"teacher_id":"dav2_small","dataset_id":"image_folder","dataset_version":str(config["dataset"].get("path")),"evaluator_version":"DepthPreservationEvaluator-v0.7.2","requirement_profile_version":contract_name,"proposal_strategy":"distributional_single_component","input_configuration":[t.to_dict() for t in candidate.input_transforms],"model_configuration":[{"component_id":component.component_id,"component_type":component.component_type}],"output_configuration":[t.to_dict() for t in candidate.output_transforms],"representation_metadata":{"task_contract_id":contract["configuration_hash"],"sample_id":sample_id,"sample_index":index,"sample_count":1,"simulated_structural_removal":True},"raw_metrics":metrics,"normalized_costs":{"parameter_equivalent_remaining":loaded.parameter_count-(component.parameter_count_estimate or 0),"parameter_equivalent_removed":component.parameter_count_estimate,"runtime_seconds":elapsed/max(len(samples),1),"sample_count":1},"runtime":elapsed/max(len(samples),1),"success_status":"measured","requirement_results":checks}
                store.add_v06(record); total+=1
            print(contract_name,component.component_id,"samples",len(samples),"elapsed",round(elapsed,2),flush=True)
    print("stored_records",len(store.all()),"new_records_this_run",total,"components",len(components),"samples",len(samples)); store.close()

if __name__=="__main__": main()
