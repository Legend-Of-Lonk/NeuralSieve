"""Reversible intra-block capacity probes for attention heads and MLP groups."""
import argparse, json, time
from pathlib import Path
from neuralsieve import InputSpec, OutputFieldSpec, OutputSpec, Task, TorchHookProfiler
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record

def load_yaml(path):
    import yaml
    with open(path,encoding="utf-8") as stream: return yaml.safe_load(stream)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",default="results/v06_measured_contracts.json"); parser.add_argument("--block",type=int,default=10); parser.add_argument("--limit",type=int,default=1); parser.add_argument("--output",default="results/model_profile_v08/block_capacity_profiles.json"); args=parser.parse_args()
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]; loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False)); samples=[item["image"] for item in list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]]
    output_spec=OutputSpec("structured","continuous",fields={"depth":OutputFieldSpec("spatial","continuous",dtype="float32")}); task=Task("depth_real_dav2",loaded,samples,DAV2InputAdapter(project["path"],device=loaded.device),DAV2OutputAdapter(),InputSpec("image","spatial","continuous",channels=3,dtype="float32"),output_spec); evaluator=DepthPreservationEvaluator(); contracts=json.loads(Path(args.contracts).read_text(encoding="utf-8")); profiler=TorchHookProfiler(("attention_head","mlp_group")); heads=[c for c in profiler.discover_components(loaded.model) if c.layer_index==args.block and c.component_type=="attention_head"]; groups=[c for c in profiler.discover_components(loaded.model) if c.layer_index==args.block and c.component_type=="mlp_group"]
    result=[]
    for contract_name in ("balanced_contract","relaxed_contract","aggressive_contract"):
        contract=contracts[contract_name]; candidate=candidate_from_record({"configuration":contract["configuration"]}); pipeline=candidate.to_pipeline()
        def run():
            outputs=[]
            for sample in samples:
                prepared=task.input_adapter.adapt(pipeline.apply_input(sample)); outputs.append(pipeline.apply_output(task.output_adapter.adapt(loaded(prepared))))
            return outputs
        reference=run()
        for component_type, available in (("attention_head",heads),("mlp_group",groups)):
            for retained_fraction in (1.0,.75,.5,.25,0.0):
                remove_count=round(len(available)*(1-retained_fraction)); removed=available[:remove_count]; started=time.perf_counter()
                with profiler.ablate_many(loaded.model,removed): candidate_outputs=run()
                metrics=evaluator.evaluate(reference,candidate_outputs,samples); result.append({"contract":contract_name,"block":args.block,"component_type":component_type,"nominal_groups":len(available),"retained_fraction":retained_fraction,"removed_components":[c.component_id for c in removed],"metrics":metrics,"runtime_seconds":time.perf_counter()-started,"evidence_status":"measured_reversible_mask"})
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(result,indent=2,sort_keys=True),encoding="utf-8"); print("saved",path,"records",len(result))
if __name__=="__main__": main()
