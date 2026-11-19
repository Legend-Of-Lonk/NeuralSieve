"""Cross-model single-target physical pruning benchmark."""
import copy, json, hashlib
from pathlib import Path
import torch
import torchvision
from PIL import Image
from torchvision.datasets import ImageFolder
from torchvision.models import ShuffleNet_V2_X0_5_Weights, MobileNet_V3_Small_Weights, ResNet18_Weights
from neuralsieve import SingleTargetClassificationEvaluator

ROOTS=(Path("data/imagenet-mini/imagenet-mini/train"), Path("data/imagenet-mini/imagenet-mini/val"))
ROOT=ROOTS[-1]
WEIGHTS=Path("results/model_weights/hub/checkpoints")
TARGET_SYNSET="n02123045"; TARGET_CLASS=281

MODELS={
 "shufflenet_v2_x0_5": (torchvision.models.shufflenet_v2_x0_5, ShuffleNet_V2_X0_5_Weights.DEFAULT, WEIGHTS/"shufflenetv2_x0.5-f707e7126e.pth"),
 "mobilenet_v3_small": (torchvision.models.mobilenet_v3_small, MobileNet_V3_Small_Weights.DEFAULT, WEIGHTS/"mobilenet_v3_small-047dcff4.pth"),
 "resnet18": (torchvision.models.resnet18, ResNet18_Weights.DEFAULT, WEIGHTS/"resnet18-f37072fd.pth"),
}

def params(model): return sum(p.numel() for p in model.parameters())

def load_model(factory, checkpoint):
    model=factory(weights=None); model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)); return model.eval()

def candidates(model_name, model):
    if model_name=="resnet18":
        return [(f"layer{layer}[1]", layer, 1) for layer in ("layer1","layer2","layer3","layer4")]
    if model_name=="shufflenet_v2_x0_5":
        return [(f"{stage}[{index}]", stage, index) for stage in ("stage2","stage3","stage4") for index in range(1, len(getattr(model, stage)))]
    if model_name=="mobilenet_v3_small":
        return [(f"features[{index}]","features",index) for index, block in enumerate(model.features) if getattr(block,"use_res_connect",False)]
    values=[]
    for index, block in enumerate(model.features):
        if hasattr(block,"stride") and hasattr(block,"out_channels"):
            stride=block.stride[0] if isinstance(block.stride,tuple) else block.stride
            input_channels=getattr(block,"in_channels",None)
            if stride==1 and input_channels==block.out_channels:
                values.append((f"features[{index}]","features",index))
    return values

def materialize(model_name, model, candidate):
    result=copy.deepcopy(model); name, parent, index=candidate
    if model_name=="resnet18":
        seq=getattr(result,parent); seq.__delitem__(index)
    elif model_name=="shufflenet_v2_x0_5":
        getattr(result,parent).__delitem__(index)
    else:
        result.features.__delitem__(index)
    return result.eval()

def main():
    datasets=[ImageFolder(root) for root in ROOTS]; transform=ResNet18_Weights.DEFAULT.transforms()
    target=[p for dataset in datasets for p,y in dataset.samples if dataset.classes[y]==TARGET_SYNSET]
    other=[p for dataset in datasets for p,y in dataset.samples if dataset.classes[y]!=TARGET_SYNSET]
    paths=target+other[:len(target)]
    samples=[{"image":transform(Image.open(path).convert("RGB")),"label":TARGET_CLASS if path in target else 0} for path in paths]
    evaluator=SingleTargetClassificationEvaluator(TARGET_CLASS)
    output=Path("results/classification_single_target"); output.mkdir(parents=True,exist_ok=True)
    report={"target_synset":TARGET_SYNSET,"target_class":TARGET_CLASS,"sample_count":len(samples),"models":{}}
    for name,(factory,weights,checkpoint) in MODELS.items():
        model=load_model(factory,checkpoint); references=[]
        with torch.no_grad(): references=[model(sample["image"].unsqueeze(0))[0].numpy() for sample in samples]
        base=evaluator.evaluate(references,references,samples); entries=[]
        for candidate in candidates(name,model):
            pruned=materialize(name,model,candidate)
            with torch.no_grad(): outputs=[pruned(sample["image"].unsqueeze(0))[0].numpy() for sample in samples]
            metrics=evaluator.evaluate(references,outputs,samples); before=params(model); after=params(pruned)
            entries.append({"candidate":candidate[0],"parameters_before":before,"parameters_after":after,"reduction_fraction":(before-after)/before,"metrics":metrics})
        report["models"][name]={"parameters":params(model),"baseline":base,"candidates":entries}
        print(name,"candidates",len(entries),"baseline_f1",round(base["target_f1"],4),flush=True)
    (output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)); print("saved",output/"report.json")

if __name__=="__main__": main()
