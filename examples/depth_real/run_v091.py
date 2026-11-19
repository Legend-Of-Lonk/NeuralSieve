"""V0.9.1 direct conditional re-profiling on damaged DAV2 states."""
import argparse, json, math, statistics, uuid
from datetime import datetime, timezone
from pathlib import Path
from neuralsieve import ExperimentStore, InputSpec, OutputFieldSpec, OutputSpec, Task, TorchHookProfiler, CandidateConfiguration
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record

METRICS=("correlation_preservation","ordinal_preservation","edge_f1","gradient_magnitude_correlation","multi_scale_gradient_correlation","normalized_error")
def load_yaml(path):
    import yaml
    with open(path,encoding="utf-8") as stream: return yaml.safe_load(stream)
def direction(metric, value): return value if metric=="normalized_error" else 1-value
def paired_stats(values):
    values=list(values); mean=statistics.mean(values); std=statistics.stdev(values) if len(values)>1 else 0.; ordered=sorted(values)
    return {"mean":mean,"median":statistics.median(values),"std":std,"worst":max(values),"p10":ordered[max(0,math.ceil(.1*len(values))-1)],"p90":ordered[max(0,math.ceil(.9*len(values))-1)],"ci95_low":mean-1.96*std/math.sqrt(len(values)),"ci95_high":mean+1.96*std/math.sqrt(len(values)),"sample_count":len(values),"fraction_harmed":sum(x>0 for x in values)/len(values),"fraction_improved":sum(x<0 for x in values)/len(values)}
def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",default="results/v06_measured_contracts.json"); parser.add_argument("--contract",action="append",dest="contract_names",choices=("balanced_contract","relaxed_contract","aggressive_contract")); parser.add_argument("--trajectory",action="append",dest="trajectory_names",choices=("trajectory_B10_B11_B9","trajectory_B10_B9_B11","trajectory_B10_B6_B11"),help="Restrict measurement to selected trajectory families; repeat for multiple families."); parser.add_argument("--joint-pair",action="append",dest="joint_pairs",nargs=2,metavar=("COMPONENT_A","COMPONENT_B"),default=[],help="Also measure a same-state joint probe; repeat for multiple pairs."); parser.add_argument("--limit",type=int,default=25); parser.add_argument("--components",nargs="+",default=["pretrained.blocks.6","pretrained.blocks.9","pretrained.blocks.10","pretrained.blocks.11"]); args=parser.parse_args()
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]; loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False)); dataset=list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples=[x["image"] for x in dataset]; identifiers=[x["identifier"] for x in dataset]
    output_spec=OutputSpec("structured","continuous",fields={"depth":OutputFieldSpec("spatial","continuous",dtype="float32",metadata={"semantics":"relative_depth"})}); task=Task("depth_real_dav2",loaded,samples,DAV2InputAdapter(project["path"],device=loaded.device),DAV2OutputAdapter(),InputSpec("image","spatial","continuous",channels=3,dtype="float32"),output_spec); evaluator=DepthPreservationEvaluator(); contracts=json.loads(Path(args.contracts).read_text(encoding="utf-8")); profiler=TorchHookProfiler(("transformer_block","decoder_group")); inventory={c.component_id:c for c in profiler.discover_components(loaded.model)}; candidates=[inventory[x] for x in args.components if x in inventory]
    missing=[x for x in args.components if x not in inventory]
    if missing: raise ValueError("Unknown components: "+", ".join(missing))
    store=ExperimentStore("results/databases/v091_model_experiments.sqlite3"); probe_count=0
    # Branching states: each state is directly instantiated and each next edge
    # is evaluated from that exact state, not inferred from a disconnected row.
    paths=(("trajectory_B10_B11_B9",("pretrained.blocks.10","pretrained.blocks.11","pretrained.blocks.9")),("trajectory_B10_B9_B11",("pretrained.blocks.10","pretrained.blocks.9","pretrained.blocks.11")),("trajectory_B10_B6_B11",("pretrained.blocks.10","pretrained.blocks.6","pretrained.blocks.11")))
    if args.trajectory_names: paths=tuple(item for item in paths if item[0] in args.trajectory_names)
    for contract_name in (args.contract_names or ("balanced_contract","relaxed_contract","aggressive_contract")):
        contract=contracts[contract_name]; candidate=candidate_from_record({"configuration":contract["configuration"]}); pipeline=candidate.to_pipeline()
        def run(subset):
            outputs=[]
            for sample in samples:
                prepared=task.input_adapter.adapt(pipeline.apply_input(sample))
                if subset:
                    with profiler.ablate_many(loaded.model,subset): raw=loaded(prepared)
                else: raw=loaded(prepared)
                outputs.append(pipeline.apply_output(task.output_adapter.adapt(raw)))
            return outputs
        reference=run(()); states=[()]
        for path_name,path in paths:
            for depth in range(0,len(path)+1):
                state=tuple(inventory[x] for x in path[:depth]); state_id=path_name+"_step"+str(depth)+"_"+contract_name; states.append(state)
                remaining=[inventory[x] for x in args.components if x not in path[:depth]]
                base_outputs=run(state); base_metrics=evaluator.evaluate(reference,base_outputs,samples)
                for component in remaining:
                    subset=state+(component,); modified=run(subset); modified_metrics=evaluator.evaluate(reference,modified,samples)
                    for index,(sample_id,base_output,modified_output) in enumerate(zip(identifiers,base_outputs,modified)):
                        base_one=evaluator.evaluate([reference[index]],[base_output],[samples[index]]); modified_one=evaluator.evaluate([reference[index]],[modified_output],[samples[index]])
                        conditional={}; absolute={}
                        for metric in METRICS:
                            b=base_one.get(metric,base_one.get(metric+"_mean")); m=modified_one.get(metric,modified_one.get(metric+"_mean"));
                            if b is not None and m is not None: conditional[metric]=direction(metric,m)-direction(metric,b); absolute[metric]=direction(metric,m)
                        mods=[{"component_id":x.component_id,"component_type":x.component_type} for x in subset]; cfg=CandidateConfiguration(candidate.input_transforms,tuple(mods),candidate.output_transforms); config_hash=cfg.canonical_hash()+"-"+state_id+"-probe-"+component.component_id+"-sample"+str(index)+"-v091"
                        record={"schema_version":"0.9.1","experiment_id":str(uuid.uuid4()),"canonical_configuration_hash":config_hash,"timestamp":datetime.now(timezone.utc).isoformat(),"task_id":task.identifier,"teacher_id":"dav2_small","dataset_id":"image_folder","dataset_version":str(config["dataset"].get("path")),"evaluator_version":"DepthPreservationEvaluator-v0.9.1","requirement_profile_version":contract_name,"proposal_strategy":"direct_conditional_probe","input_configuration":[x.to_dict() for x in candidate.input_transforms],"model_configuration":mods,"output_configuration":[x.to_dict() for x in candidate.output_transforms],"representation_metadata":{"base_state_id":state_id,"sample_id":sample_id,"sample_index":index,"sample_count":1,"conditional_component":component.component_id,"evidence_status":"directly_measured_conditional"},"raw_metrics":modified_one,"normalized_costs":{"parameter_equivalent_remaining":loaded.parameter_count-sum(x.parameter_count_estimate or 0 for x in subset),"parameter_equivalent_removed":sum(x.parameter_count_estimate or 0 for x in subset),"runtime_seconds":0,"sample_count":1},"runtime":0,"success_status":"measured","conditional_metrics":conditional,"absolute_degradation":absolute,"base_state_metrics":base_one}
                        store.add_v06(record); probe_count+=1
                for first_id, second_id in args.joint_pairs:
                    remaining_ids={component.component_id for component in remaining}
                    if first_id not in remaining_ids or second_id not in remaining_ids or first_id == second_id: continue
                    first, second = inventory[first_id], inventory[second_id]; pair=(first, second); subset=state+pair; modified=run(subset); pair_id="+".join(sorted((first_id, second_id)))
                    for index,(sample_id,base_output,modified_output) in enumerate(zip(identifiers,base_outputs,modified)):
                        base_one=evaluator.evaluate([reference[index]],[base_output],[samples[index]]); modified_one=evaluator.evaluate([reference[index]],[modified_output],[samples[index]]); conditional={}; absolute={}
                        for metric in METRICS:
                            b=base_one.get(metric,base_one.get(metric+"_mean")); m=modified_one.get(metric,modified_one.get(metric+"_mean"))
                            if b is not None and m is not None: conditional[metric]=direction(metric,m)-direction(metric,b); absolute[metric]=direction(metric,m)
                        mods=[{"component_id":x.component_id,"component_type":x.component_type} for x in subset]; cfg=CandidateConfiguration(candidate.input_transforms,tuple(mods),candidate.output_transforms); config_hash=cfg.canonical_hash()+"-"+state_id+"-joint-"+pair_id+"-sample"+str(index)+"-v091"
                        record={"schema_version":"0.9.1","experiment_id":str(uuid.uuid4()),"canonical_configuration_hash":config_hash,"timestamp":datetime.now(timezone.utc).isoformat(),"task_id":task.identifier,"teacher_id":"dav2_small","dataset_id":"image_folder","dataset_version":str(config["dataset"].get("path")),"evaluator_version":"DepthPreservationEvaluator-v0.9.1","requirement_profile_version":contract_name,"proposal_strategy":"direct_conditional_pair_probe","input_configuration":[x.to_dict() for x in candidate.input_transforms],"model_configuration":mods,"output_configuration":[x.to_dict() for x in candidate.output_transforms],"representation_metadata":{"base_state_id":state_id,"sample_id":sample_id,"sample_index":index,"sample_count":1,"conditional_component":pair_id,"conditional_components":[first_id,second_id],"probe_kind":"joint_pair","evidence_status":"directly_measured_pair_interaction"},"raw_metrics":modified_one,"normalized_costs":{"parameter_equivalent_remaining":loaded.parameter_count-sum(x.parameter_count_estimate or 0 for x in subset),"parameter_equivalent_removed":sum(x.parameter_count_estimate or 0 for x in subset),"runtime_seconds":0,"sample_count":1},"runtime":0,"success_status":"measured","conditional_metrics":conditional,"absolute_degradation":absolute,"base_state_metrics":base_one}
                        store.add_v06(record); probe_count+=1
                print(contract_name,state_id,"probed",len(remaining),"components",flush=True)
    print("stored_records",len(store.all()),"probe_records",probe_count); store.close()
if __name__=="__main__": main()
