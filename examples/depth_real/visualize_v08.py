"""Visual comparison of untouched DAV2 output versus a V0.8 ablation."""
import argparse, json
from pathlib import Path
import numpy as np

def save_output_comparison(rgb, reference, candidate, output, title="V0.8 ablation"):
    """Save RGB/reference/candidate/difference panels and an HTML viewer."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    reference=np.asarray(reference,dtype=float); candidate=np.asarray(candidate,dtype=float); difference=np.abs(reference-candidate)
    np.save(output/"reference_depth.npy",reference); np.save(output/"candidate_depth.npy",candidate); np.save(output/"absolute_difference.npy",difference)
    fig,axes=plt.subplots(1,4,figsize=(20,5)); axes[0].imshow(rgb); axes[0].set_title("Input RGB"); axes[1].imshow(reference,cmap="inferno"); axes[1].set_title("Untouched DAV2 output"); axes[2].imshow(candidate,cmap="inferno"); axes[2].set_title("Ablated model output"); image=axes[3].imshow(difference,cmap="magma"); axes[3].set_title("Absolute difference"); fig.colorbar(image,ax=axes[3],fraction=.046,pad=.04); [axis.axis("off") for axis in axes]; fig.suptitle(title); fig.tight_layout(); fig.savefig(output/"comparison.png",dpi=180); fig.savefig(output/"comparison.svg"); plt.close(fig)
    (output/"index.html").write_text("<html><body><h1>"+title+"</h1><p>Untouched and runtime-ablated outputs for the same input.</p><img src='comparison.svg' style='max-width:100%'><p><a href='reference_depth.npy'>reference_depth.npy</a> · <a href='candidate_depth.npy'>candidate_depth.npy</a> · <a href='absolute_difference.npy'>absolute_difference.npy</a></p></body></html>",encoding="utf-8")

def load_yaml(path):
    import yaml
    with open(path,encoding="utf-8") as stream: return yaml.safe_load(stream)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--contracts",default="results/v06_measured_contracts.json"); parser.add_argument("--contract",default="balanced_contract"); parser.add_argument("--component",action="append",required=True); parser.add_argument("--sample-index",type=int,default=0); parser.add_argument("--output",default="results/v08_visual_diagnostics"); args=parser.parse_args()
    from neuralsieve import InputSpec, OutputFieldSpec, OutputSpec, Task, TorchHookProfiler
    from neuralsieve.data import ImageFolderDataset
    from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
    from examples.depth_real.run_v061 import candidate_from_record
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]; loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False)); dataset=list(ImageFolderDataset(config["dataset"]["path"])); sample_record=dataset[args.sample_index]; sample=sample_record["image"]
    contracts=json.loads(Path(args.contracts).read_text(encoding="utf-8")); candidate=candidate_from_record({"configuration":contracts[args.contract]["configuration"]}); pipeline=candidate.to_pipeline(); adapter=DAV2InputAdapter(project["path"],device=loaded.device); output_adapter=DAV2OutputAdapter()
    def run():
        prepared=adapter.adapt(pipeline.apply_input(sample)); return pipeline.apply_output(output_adapter.adapt(loaded(prepared)))["depth"]
    reference=run(); profiler=TorchHookProfiler(("transformer_block","decoder_group")); inventory={component.component_id:component for component in profiler.discover_components(loaded.model)}; missing=[item for item in args.component if item not in inventory]
    if missing: raise ValueError("Unknown components: "+", ".join(missing))
    with profiler.ablate_many(loaded.model,[inventory[item] for item in args.component]): altered=run()
    save_output_comparison(sample,reference,altered,args.output,title=args.contract+" — remove "+" + ".join(args.component)); print("saved",Path(args.output)/"index.html")

if __name__=="__main__": main()
