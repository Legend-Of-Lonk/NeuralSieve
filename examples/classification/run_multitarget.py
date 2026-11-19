"""Multi-target classification validation with matched structural controls."""
import copy, json, random
from pathlib import Path
import torch
from PIL import Image
from torchvision.datasets import ImageFolder
from examples.classification.run_pruning import MODELS, ROOTS, TARGET_SYNSET, TARGET_CLASS, candidates, load_model, materialize, params
from neuralsieve import SingleTargetClassificationEvaluator

TARGETS={"tabby_cat":{"synset":"n02123045","class":281},"golden_retriever":{"synset":"n02099601","class":207},"tench":{"synset":"n01440764","class":0}}

def main():
    datasets=[ImageFolder(root) for root in ROOTS]; output=Path("results/classification_multitarget"); output.mkdir(parents=True,exist_ok=True); report={"targets":{},"models":{}}
    for target_name,target_info in TARGETS.items():
        synset=target_info["synset"]; target_class=target_info["class"]; target=[p for d in datasets for p,y in d.samples if d.classes[y]==synset]; other=[p for d in datasets for p,y in d.samples if d.classes[y]!=synset]; paths=target+other[:len(target)]; report["targets"][target_name]={"synset":synset,"class":target_class,"sample_count":len(paths),"positive_count":len(target),"negative_count":len(paths)-len(target)}
        for model_name,(factory,weights,checkpoint) in MODELS.items():
            model=load_model(factory,checkpoint); transform=weights.transforms(); samples=[{"image":transform(Image.open(path).convert("RGB")),"label":target_class if path in target else -1} for path in paths]; evaluator=SingleTargetClassificationEvaluator(target_class)
            with torch.no_grad(): references=[model(s["image"].unsqueeze(0))[0].numpy() for s in samples]
            baseline=evaluator.evaluate(references,references,samples); entries=[]; pool=candidates(model_name,model)
            for candidate in pool:
                altered=materialize(model_name,model,candidate)
                with torch.no_grad(): outputs=[altered(s["image"].unsqueeze(0))[0].numpy() for s in samples]
                before=params(model); after=params(altered); entries.append({"candidate":candidate[0],"reduction_fraction":(before-after)/before,"metrics":evaluator.evaluate(references,outputs,samples)})
            controls=[]
            for entry in entries:
                peers=sorted((x for x in entries if x["candidate"]!=entry["candidate"]),key=lambda x:abs(x["reduction_fraction"]-entry["reduction_fraction"]))[:3]
                if peers:
                    control=random.Random(f"{target_name}:{model_name}:{entry['candidate']}").choice(peers)
                    controls.append({"tested_candidate":entry["candidate"],"tested_reduction":entry["reduction_fraction"],"random_control":control["candidate"],"control_reduction":control["reduction_fraction"],"tested_f1":entry["metrics"]["target_f1"],"control_f1":control["metrics"]["target_f1"]})
            report["models"].setdefault(model_name,{})[target_name]={"baseline":baseline,"candidates":entries,"matched_random_controls":controls,"parameter_count":params(model)}
            print(target_name,model_name,"samples",len(samples),"baseline_f1",round(baseline["target_f1"],3),flush=True)
    (output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)); import subprocess,sys; subprocess.run([sys.executable,'-m','examples.standardize_classification','--input',str(output/'report.json'),'--database','results/databases/classification_model_experiments.sqlite3','--output',str(output/'index.html')],check=True); print("saved",output/"report.json")

if __name__=="__main__": main()
