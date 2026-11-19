"""Create visual untouched-versus-physically-pruned DAV2 comparisons."""
import argparse
import json
import os
import statistics
import time
from html import escape
from pathlib import Path

from neuralsieve import ExperimentStore, InputSpec, OutputFieldSpec, OutputSpec, Task, DAV2BlockMaterializer, DAV2StructuredMaterializer
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record


def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",default="results/legacy/v06_measured_contracts.json"); parser.add_argument("--contract",required=True); parser.add_argument("--candidate-id",required=True); parser.add_argument("--database",default=None); parser.add_argument("--limit",type=int,default=5); parser.add_argument("--output",default=None); args=parser.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    database=args.database or "results/databases/v1_model_experiments.sqlite3"; store=ExperimentStore(database); row=store.get(args.candidate_id)
    if row is None and args.database is None:
        store.close(); database="results/databases/v11_model_experiments.sqlite3"; store=ExperimentStore(database); row=store.get(args.candidate_id)
    if row is None: raise KeyError(f"candidate not found: {args.candidate_id}")
    metadata=row.get("metadata") or {}; candidate_record=metadata.get("v11_candidate") or metadata.get("v1_candidate") or {}; removed=candidate_record.get("removed_components") or []; structured=bool(metadata.get("v11_candidate"))
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]; loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False)); dataset=list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; contracts=json.loads(Path(args.contracts).read_text(encoding="utf-8")); pipeline=candidate_from_record({"configuration":contracts[args.contract]["configuration"]}).to_pipeline(); task=Task("depth_real_dav2",loaded,[item["image"] for item in dataset],DAV2InputAdapter(project["path"],device=loaded.device),DAV2OutputAdapter(),InputSpec("image","spatial","continuous",channels=3,dtype="float32"),OutputSpec("structured","continuous",fields={"depth":OutputFieldSpec("spatial","continuous",dtype="float32")})); materializer=DAV2StructuredMaterializer() if structured else DAV2BlockMaterializer(); pruned,materialization=(materializer.materialize_components(loaded.model,removed,"dav2_small") if structured else materializer.materialize(loaded.model,removed,"dav2_small")); output=Path(args.output or f"results/model_profile_{'v11' if structured else 'v1'}/{args.contract}/candidate_{args.candidate_id}/visual_comparison"); output.mkdir(parents=True,exist_ok=True); gallery=[]; all_errors=[]
    def run(model,sample):
        prepared=task.input_adapter.adapt(pipeline.apply_input(sample))
        with torch.no_grad(): depth=model(prepared["tensor"])
        depth=torch.nn.functional.interpolate(depth[:,None],prepared["original_size"],mode="bilinear",align_corners=True)[0,0].detach().cpu().numpy(); return pipeline.apply_output(task.output_adapter.adapt(depth))["depth"]
    for index,item in enumerate(dataset):
        reference=run(loaded.model,item["image"]); candidate=run(pruned,item["image"]); reference=np.asarray(reference,float); candidate=np.asarray(candidate,float); signed=candidate-reference; absolute=np.abs(signed); all_errors.extend(absolute.ravel()); stem=f"sample_{index:03d}"; np.save(output/(stem+"_untouched.npy"),reference); np.save(output/(stem+"_pruned.npy"),candidate); np.save(output/(stem+"_absolute_error.npy"),absolute); vmax=max(float(reference.min()),float(candidate.min())); vhigh=max(float(reference.max()),float(candidate.max())); fig,axes=plt.subplots(1,5,figsize=(25,5)); axes[0].imshow(item["image"]); axes[0].set_title("Input RGB"); axes[1].imshow(reference,cmap="inferno",vmin=vmax,vmax=vhigh); axes[1].set_title("Untouched model"); axes[2].imshow(candidate,cmap="inferno",vmin=vmax,vmax=vhigh); axes[2].set_title("Pruned model"); axes[3].imshow(signed,cmap="coolwarm"); axes[3].set_title("Signed loss"); heat=axes[4].imshow(absolute,cmap="magma",vmin=0,vmax=max(float(absolute.max()),1e-8)); axes[4].set_title("Absolute loss"); fig.colorbar(heat,ax=axes[4],fraction=.046,pad=.04); [axis.axis("off") for axis in axes]; fig.suptitle(f"{args.contract} — {stem} — removed {', '.join(x.split('.')[-1] for x in removed)}"); fig.tight_layout(); fig.savefig(output/(stem+".png"),dpi=160); fig.savefig(output/(stem+".svg")); plt.close(fig); gallery.append(f"<figure><img src='{stem}.svg'><figcaption>{stem}: mean absolute loss {absolute.mean():.5f}, max absolute loss {absolute.max():.5f}</figcaption></figure>")
    prepared=[task.input_adapter.adapt(pipeline.apply_input(item["image"])) for item in dataset]
    def benchmark(model):
        durations=[]
        for item in prepared[:1]:
            with torch.no_grad(): model(item["tensor"])
        for item in prepared:
            if loaded.device == "cuda": torch.cuda.synchronize()
            started=time.perf_counter()
            with torch.no_grad(): model(item["tensor"])
            if loaded.device == "cuda": torch.cuda.synchronize()
            durations.append((time.perf_counter()-started)*1000)
        return {"mean_ms":statistics.mean(durations),"median_ms":statistics.median(durations),"sample_count":len(durations)}
    original_parameters=sum(parameter.numel() for parameter in loaded.model.parameters()); pruned_parameters=sum(parameter.numel() for parameter in pruned.parameters()); checkpoint=output.parent/"pruned_model.pth"; original_size=os.path.getsize(teacher["checkpoint"]); pruned_size=os.path.getsize(checkpoint) if checkpoint.exists() else None; original_speed=benchmark(loaded.model); pruned_speed=benchmark(pruned); comparison={"candidate_id":args.candidate_id,"removed_components":removed,"sample_count":len(dataset),"mean_pixel_absolute_loss":float(np.mean(all_errors)) if all_errors else None,"max_pixel_absolute_loss":float(np.max(all_errors)) if all_errors else None,"parameters":{"untouched":original_parameters,"pruned":pruned_parameters,"removed":original_parameters-pruned_parameters,"reduction_fraction":(original_parameters-pruned_parameters)/original_parameters},"checkpoint_size_bytes":{"untouched":original_size,"pruned":pruned_size,"saved":None if pruned_size is None else original_size-pruned_size,"reduction_fraction":None if pruned_size is None else (original_size-pruned_size)/original_size},"model_forward_latency_ms":{"untouched":original_speed,"pruned":pruned_speed,"speedup":None if not pruned_speed["median_ms"] else original_speed["median_ms"]/pruned_speed["median_ms"]},"physical_materialization":materialization.to_dict()}; (output/"visual_summary.json").write_text(json.dumps(comparison,indent=2,sort_keys=True),encoding="utf-8"); cards="".join(f"<div><strong>{title}</strong><span>{value}</span></div>" for title,value in (("Parameters",f"{original_parameters:,} → {pruned_parameters:,} ({comparison['parameters']['reduction_fraction']:.1%} smaller)"),("Checkpoint",f"{original_size/1e6:.1f} MB → {(pruned_size/1e6 if pruned_size else 0):.1f} MB"),("Forward latency",f"{original_speed['median_ms']:.2f} ms → {pruned_speed['median_ms']:.2f} ms"),("Speedup",f"{comparison['model_forward_latency_ms']['speedup']:.2f}× median"))); (output/"index.html").write_text("<!doctype html><html><head><meta charset='utf-8'><title>V1 visual comparison</title><style>body{font-family:Arial;max-width:1500px;margin:2rem auto;color:#20252b}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem}.cards div{border:1px solid #ddd;border-radius:8px;padding:1rem}.cards strong,.cards span{display:block}.cards strong{color:#1769aa}.cards span{margin-top:.4rem;color:#555}figure{margin:2rem 0}img{width:100%}figcaption{color:#555}@media(max-width:800px){.cards{grid-template-columns:repeat(2,1fr)}}</style></head><body><h1>Untouched versus physically pruned DAV2</h1><p>Candidate <code>"+escape(args.candidate_id)+"</code>; removed components: <code>"+escape(", ".join(removed))+"</code>. The signed-loss panel shows direction; the absolute-loss panel shows magnitude.</p><div class='cards'>"+cards+"</div><h2>Visual output loss</h2>"+"".join(gallery)+"<p><a href='visual_summary.json'>Full comparison metrics</a></p></body></html>",encoding="utf-8"); print("saved",output/"index.html")
    store.close()


if __name__=="__main__": main()
