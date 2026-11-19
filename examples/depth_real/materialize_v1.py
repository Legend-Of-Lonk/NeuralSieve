"""Materialize and directly evaluate a V1 candidate from the SQLite registry."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from neuralsieve import DAV2BlockMaterializer, DAV2StructuredMaterializer, ExperimentStore, InputSpec, OutputFieldSpec, OutputSpec, Task
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record


def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",default="results/legacy/v06_measured_contracts.json"); parser.add_argument("--contract",required=True,choices=("balanced_contract","relaxed_contract","aggressive_contract")); parser.add_argument("--candidate-id",required=True); parser.add_argument("--limit",type=int,default=25); parser.add_argument("--database",default=None); parser.add_argument("--output",default=None); parser.add_argument("--compare",action="store_true",help="Also generate the original-versus-pruned comparison page."); parser.add_argument("--no-visual",action="store_true",help=argparse.SUPPRESS); args=parser.parse_args()
    database=args.database
    stores=[database] if database else ["results/databases/v1_model_experiments.sqlite3","results/databases/v11_model_experiments.sqlite3"]
    store=None; row=None
    for path in stores:
        candidate_store=ExperimentStore(path); candidate_row=candidate_store.get(args.candidate_id)
        if candidate_row is not None: store,row=candidate_store,candidate_row; database=path; break
        candidate_store.close()
    if row is None: raise KeyError(f"candidate not found in V1/V1.1 databases: {args.candidate_id}")
    metadata=row.get("metadata") or {}; candidate=metadata.get("v11_candidate") or metadata.get("v1_candidate") or {}; removed=candidate.get("removed_components") or []; structured=bool(metadata.get("v11_candidate"))
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]; loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False)); dataset=list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples=[item["image"] for item in dataset]; contracts=json.loads(Path(args.contracts).read_text(encoding="utf-8")); pipeline=candidate_from_record({"configuration":contracts[args.contract]["configuration"]}).to_pipeline(); task=Task("depth_real_dav2",loaded,samples,DAV2InputAdapter(project["path"],device=loaded.device),DAV2OutputAdapter(),InputSpec("image","spatial","continuous",channels=3,dtype="float32"),OutputSpec("structured","continuous",fields={"depth":OutputFieldSpec("spatial","continuous",dtype="float32")})); import torch
    def run(model):
        values=[]
        for sample in samples:
            prepared=task.input_adapter.adapt(pipeline.apply_input(sample))
            with torch.no_grad(): depth=model(prepared["tensor"])
            depth=torch.nn.functional.interpolate(depth[:,None],prepared["original_size"],mode="bilinear",align_corners=True)[0,0].detach().cpu().numpy(); values.append(pipeline.apply_output(task.output_adapter.adapt(depth)))
        return values
    evaluator=DepthPreservationEvaluator(); reference=run(loaded.model); materializer=DAV2StructuredMaterializer() if structured else DAV2BlockMaterializer(); materialized,result=(materializer.materialize_components(loaded.model,removed,"dav2_small") if structured else materializer.materialize(loaded.model,removed,"dav2_small")); candidate_outputs=run(materialized); comparison={"candidate_id":args.candidate_id,"contract_id":args.contract,"removed_components":removed,"database":database,"physical_materialization":result.to_dict(),"sample_count":len(samples),"untouched_metrics":evaluator.evaluate(reference,reference,samples),"pruned_metrics":evaluator.evaluate(reference,candidate_outputs,samples),"fine_tuning_status":"not_performed"}; output=Path(args.output or f"results/model_profile_{'v11' if structured else 'v1'}/{args.contract}/candidate_{args.candidate_id}"); output.mkdir(parents=True,exist_ok=True); checkpoint=output/"pruned_model.pth"; comparison["checkpoint_path"]=str(checkpoint); materializer.save(materialized,checkpoint,comparison); (output/"comparison.json").write_text(json.dumps(comparison,indent=2,sort_keys=True),encoding="utf-8")
    if args.compare and not args.no_visual:
        visual_output=output/"visual_comparison"; subprocess.run([sys.executable,"-m","examples.depth_real.visualize_v1","--config",args.config,"--contracts",args.contracts,"--contract",args.contract,"--candidate-id",args.candidate_id,"--database",database,"--limit",str(min(args.limit,5)),"--output",str(visual_output)],check=True)
        comparison["visual_gallery_path"]=str(visual_output/"index.html"); (output/"comparison.json").write_text(json.dumps(comparison,indent=2,sort_keys=True),encoding="utf-8")
    print(json.dumps(comparison,indent=2,sort_keys=True)); store.close()


if __name__=="__main__": main()
