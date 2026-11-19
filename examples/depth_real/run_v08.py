"""V0.8 reversible multi-component structural subset experiments."""
import argparse, itertools, json, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from neuralsieve import ExperimentStore, InputSpec, OutputFieldSpec, OutputSpec, Task, TorchHookProfiler, CandidateConfiguration
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record

def load_yaml(path):
    import yaml
    with open(path,encoding="utf-8") as stream: return yaml.safe_load(stream)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",default="results/v06_measured_contracts.json"); parser.add_argument("--limit",type=int,default=25); parser.add_argument("--include-triples",action="store_true"); parser.add_argument("--components",nargs="+",default=["pretrained.blocks.6","pretrained.blocks.9","pretrained.blocks.10","pretrained.blocks.11"]); args=parser.parse_args()
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]; loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False))
    dataset=list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples=[item["image"] for item in dataset]; identifiers=[item["identifier"] for item in dataset]
    output_spec=OutputSpec("structured","continuous",fields={"depth":OutputFieldSpec("spatial","continuous",dtype="float32",metadata={"semantics":"relative_depth"})}); task=Task("depth_real_dav2",loaded,samples,DAV2InputAdapter(project["path"],device=loaded.device),DAV2OutputAdapter(),InputSpec("image","spatial","continuous",channels=3,dtype="float32"),output_spec); evaluator=DepthPreservationEvaluator()
    contracts=json.loads(Path(args.contracts).read_text(encoding="utf-8")); profiler=TorchHookProfiler(("transformer_block","decoder_group")); inventory={c.component_id:c for c in profiler.discover_components(loaded.model)}; selected=[inventory[x] for x in args.components if x in inventory]; missing=[x for x in args.components if x not in inventory];
    if missing: raise ValueError("Unknown components: "+", ".join(missing))
    subsets=[tuple([x]) for x in selected]+list(itertools.combinations(selected,2));
    if args.include_triples: subsets += list(itertools.combinations(selected,3))
    store=ExperimentStore("results/v08_model_experiments.sqlite3"); total=0
    for contract_name in ("balanced_contract","relaxed_contract","aggressive_contract"):
        contract=contracts.get(contract_name)
        if not contract: continue
        candidate=candidate_from_record({"configuration":contract["configuration"]}); pipeline=candidate.to_pipeline()
        def run_one(sample):
            adapted=task.input_adapter.adapt(pipeline.apply_input(sample)); return pipeline.apply_output(task.output_adapter.adapt(loaded(adapted)))
        references=[run_one(sample) for sample in samples]
        for subset in subsets:
            mods=[{"component_id":c.component_id,"component_type":c.component_type} for c in subset]; model_candidate=CandidateConfiguration(candidate.input_transforms,tuple(mods),candidate.output_transforms); base_hash=model_candidate.canonical_hash()
            if store.has(base_hash+"-sample0-v08"): continue
            started=time.perf_counter()
            with profiler.ablate_many(loaded.model,subset): candidate_outputs=[run_one(sample) for sample in samples]
            elapsed=time.perf_counter()-started
            for index,(sample_id,reference,candidate_output) in enumerate(zip(identifiers,references,candidate_outputs)):
                metrics=evaluator.evaluate([reference],[candidate_output],[samples[index]]); record={"experiment_id":str(uuid.uuid4()),"canonical_configuration_hash":base_hash+f"-sample{index}-v08","timestamp":datetime.now(timezone.utc).isoformat(),"task_id":task.identifier,"teacher_id":"dav2_small","dataset_id":"image_folder","dataset_version":str(config["dataset"].get("path")),"evaluator_version":"DepthPreservationEvaluator-v0.8","requirement_profile_version":contract_name,"proposal_strategy":"pairwise_interaction" if len(subset)==2 else ("single_component_control" if len(subset)==1 else "local_subset"),"input_configuration":[t.to_dict() for t in candidate.input_transforms],"model_configuration":mods,"output_configuration":[t.to_dict() for t in candidate.output_transforms],"representation_metadata":{"task_contract_id":contract["configuration_hash"],"sample_id":sample_id,"sample_index":index,"sample_count":1,"simulated_structural_removal":True,"removed_component_count":len(subset)},"raw_metrics":metrics,"normalized_costs":{"parameter_equivalent_remaining":loaded.parameter_count-sum(c.parameter_count_estimate or 0 for c in subset),"parameter_equivalent_removed":sum(c.parameter_count_estimate or 0 for c in subset),"runtime_seconds":elapsed/max(len(samples),1),"sample_count":1},"runtime":elapsed/max(len(samples),1),"success_status":"measured"}
                store.add_v06(record); total+=1
            print(contract_name,"+".join(c.component_id for c in subset),"samples",len(samples),"elapsed",round(elapsed,2),flush=True)
    print("stored_records",len(store.all()),"new_records",total,"subsets",len(subsets),"contracts",3); store.close()

if __name__=="__main__": main()
