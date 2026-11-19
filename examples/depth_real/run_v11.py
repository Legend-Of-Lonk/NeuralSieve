"""V1.1 mixed-granularity physical compression screening."""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

from neuralsieve import ExperimentStore, InputSpec, OutputFieldSpec, OutputSpec, Task, TorchHookProfiler, DAV2StructuredMaterializer
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record
from examples.depth_real.run_v1 import evaluator_quality


FOCUS=("pretrained.blocks.6","pretrained.blocks.9","pretrained.blocks.10","pretrained.blocks.11")


def load_yaml(path):
    import yaml
    with open(path,encoding="utf-8") as stream: return yaml.safe_load(stream)


def compatible(candidate):
    blocks={int(item.split(".blocks.",1)[1]) for item in candidate if ".mlp.fc1[" not in item}
    mlps={int(item.split(".blocks.",1)[1].split(".mlp.fc1",1)[0]) for item in candidate if ".mlp.fc1[" in item}
    return not blocks & mlps


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",default="results/legacy/v06_measured_contracts.json"); parser.add_argument("--contract",default="balanced_contract"); parser.add_argument("--limit",type=int,default=5); parser.add_argument("--budget",type=int,default=100); parser.add_argument("--max-components",type=int,default=2); parser.add_argument("--output",default="results/model_profile_v11"); args=parser.parse_args()
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]; loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False)); dataset=list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples=[item["image"] for item in dataset]; contracts=json.loads(Path(args.contracts).read_text(encoding="utf-8")); pipeline=candidate_from_record({"configuration":contracts[args.contract]["configuration"]}).to_pipeline(); task=Task("depth_real_dav2",loaded,samples,DAV2InputAdapter(project["path"],device=loaded.device),DAV2OutputAdapter(),InputSpec("image","spatial","continuous",channels=3,dtype="float32"),OutputSpec("structured","continuous",fields={"depth":OutputFieldSpec("spatial","continuous",dtype="float32")})); profiler=TorchHookProfiler(("transformer_block","mlp_group")); inventory={item.component_id:item for item in profiler.discover_components(loaded.model)}; atoms=[component_id for component_id in inventory if component_id in FOCUS or any(component_id.startswith(block+".mlp.fc1[") for block in FOCUS)]
    candidates=[()] + [tuple([atom]) for atom in atoms]
    for size in range(2,args.max_components+1): candidates.extend(tuple(sorted(combo)) for combo in itertools.combinations(atoms,size) if compatible(combo))
    candidates=list(dict.fromkeys(candidates)); candidates=candidates if args.budget <= 0 else candidates[:args.budget]
    materializer=DAV2StructuredMaterializer(); store=ExperimentStore("results/databases/v11_model_experiments.sqlite3")
    def run(model):
        import torch
        values=[]
        for sample in samples:
            prepared=task.input_adapter.adapt(pipeline.apply_input(sample))
            with torch.no_grad(): depth=model(prepared["tensor"])
            depth=torch.nn.functional.interpolate(depth[:,None],prepared["original_size"],mode="bilinear",align_corners=True)[0,0].detach().cpu().numpy(); values.append(pipeline.apply_output(task.output_adapter.adapt(depth)))
        return values
    references=run(loaded.model); evaluated=[]; started=time.perf_counter()
    for index,subset in enumerate(candidates):
        cfg={"schema_version":"1.1.0","contract_id":args.contract,"sample_count":len(samples),"modifications":[{"component_id":component,"modification_type":"physical_structural_reduction"} for component in subset]}; candidate_id=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:20]; cached=store.get(candidate_id)
        if cached:
            item=(cached.get("metadata") or {}).get("v11_candidate") or {}; evaluated.append(item); print(index+1,"/",len(candidates),"cached",subset,flush=True); continue
        materialized,result=materializer.materialize_components(loaded.model,subset,"dav2_small"); metrics=DepthPreservationEvaluator().evaluate(references,run(materialized),samples); item={"candidate_id":candidate_id,"contract_id":args.contract,"removed_components":list(subset),"parameter_count_before":result.parameter_count_before,"parameter_count_after":result.parameter_count_after,"parameter_equivalent_removed":result.parameter_count_before-result.parameter_count_after,"compression_fraction":(result.parameter_count_before-result.parameter_count_after)/result.parameter_count_before,"evaluator_quality_score":evaluator_quality(metrics),"metrics":metrics,"physical_materialization":result.to_dict()}; evaluated.append(item); store.add({"experiment_id":"v11-"+candidate_id,"configuration_hash":candidate_id,"schema_version":"1.1.0","task_identifier":"depth_real_dav2","configuration":cfg,"metrics":metrics,"costs":{"parameter_equivalent_removed":item["parameter_equivalent_removed"],"parameter_equivalent_remaining":result.parameter_count_after,"sample_count":len(samples)},"runtime_seconds":0,"metadata":{"v11_candidate":item,"contract_id":args.contract,"sample_count":len(samples),"evidence_status":"directly_measured_physical_candidate","evaluator_quality_score":item["evaluator_quality_score"]}},cfg); print(index+1,"/",len(candidates),"tested",subset,"quality",round(item["evaluator_quality_score"],4),flush=True)
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True); (output/"candidate_evaluations.json").write_text(json.dumps(evaluated,indent=2,sort_keys=True),encoding="utf-8"); (output/"search_manifest.json").write_text(json.dumps({"schema_version":"1.1.0","database":"results/databases/v11_model_experiments.sqlite3","contract_id":args.contract,"sample_count":len(samples),"candidate_count":len(candidates),"budget":args.budget,"max_components":args.max_components,"candidate_generation":"single and compatible mixed block/MLP-group reductions","pass_fail_gate":"not_used","elapsed_seconds":time.perf_counter()-started},indent=2,sort_keys=True),encoding="utf-8"); from examples.refresh_catalog import refresh; refresh(store.path, output/"index.html"); print("stored",len(store.all()),"candidates",len(candidates),"database",store.path); store.close()


if __name__=="__main__": main()
