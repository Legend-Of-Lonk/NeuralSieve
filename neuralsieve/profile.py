"""Command-line research profiler; unsupported analyses are reported, not fatal."""
import argparse, json
from pathlib import Path
from .database import ExperimentStore
from .model_profile import build_model_profile, export_profile_tables
from .profile_visuals import generate_profile_visuals
from .profiler import TorchHookProfiler
from .loaders import DAV2Loader

def load_yaml(path):
    import yaml
    with open(path,encoding="utf-8") as stream: return yaml.safe_load(stream)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--experiments",required=True); parser.add_argument("--config",required=True); parser.add_argument("--output",default="results/model_profile"); parser.add_argument("--contract",choices=("balanced","relaxed","aggressive","all-contracts"),default="all-contracts"); parser.add_argument("--all-contracts",action="store_true"); parser.add_argument("--static-only",action="store_true"); args=parser.parse_args()
    if args.all_contracts: args.contract="all-contracts"
    config=load_yaml(args.config); project=config["external_projects"]["dav2"]; teacher=config["teacher"]; loaded=DAV2Loader().load(type("Project",(),{"path":project["path"]})(),teacher["checkpoint"],model_size=teacher.get("model_size","small"),device=teacher.get("device","auto"),allow_device_fallback=teacher.get("allow_device_fallback",False))
    store=ExperimentStore(args.experiments); rows=store.all();
    if args.contract!="all-contracts": rows=[r for r in rows if (r.get("metadata") or {}).get("requirement_profile_version")==args.contract+"_contract"]
    profiler=TorchHookProfiler(("transformer_block","decoder_group")); components=profiler.discover_components(loaded.model); profile=build_model_profile(loaded.model,components,rows,loaded.model_name,{"checkpoint":loaded.checkpoint,"source_project":loaded.source_project_path,"device":loaded.device,"sample_count":max([(r.get("normalized_cost_record") or {}).get("sample_count") or 0 for r in rows],default=0),"evaluator":"DepthPreservationEvaluator"})
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True); profile.save(output/"model_profile.json"); export_profile_tables(profile,output); generate_profile_visuals(profile,output)
    print("MODEL",profile.architecture["model_name"],"parameters",profile.architecture["total_parameters"]); print("COMPONENTS",profile.architecture["major_component_counts"]); print("ABLATION_ROWS",len(rows)); print("REPORT",output/"index.html"); print("EVIDENCE",json.dumps(profile.evidence,sort_keys=True)); store.close()

if __name__=="__main__": main()
