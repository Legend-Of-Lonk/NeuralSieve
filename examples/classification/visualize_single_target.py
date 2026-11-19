"""Create untouched-versus-pruned image panels for the classification run."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.datasets import ImageFolder
from examples.classification.run_pruning import MODELS, ROOT, TARGET_CLASS, TARGET_SYNSET, candidates, load_model, materialize


def main():
    report=json.loads(Path("results/classification_single_target/report.json").read_text()); dataset=ImageFolder(ROOT)
    target=[p for p,y in dataset.samples if dataset.classes[y]==TARGET_SYNSET][:6]; other=[p for p,y in dataset.samples if dataset.classes[y]!=TARGET_SYNSET][:6]; paths=target+other
    output=Path("results/classification_single_target/gallery"); output.mkdir(parents=True,exist_ok=True); pages=[]
    for name,(factory,weights,checkpoint) in MODELS.items():
        model=load_model(factory,checkpoint); transform=weights.transforms(); entries=report["models"][name]["candidates"]
        best=max(entries,key=lambda c:(c["metrics"]["target_f1"],c["reduction_fraction"]),default=None); pruned=None
        if best:
            chosen=next(c for c in candidates(name,model) if c[0]==best["candidate"]); pruned=materialize(name,model,chosen)
        for index,path in enumerate(paths):
            image=Image.open(path).convert("RGB"); tensor=transform(image).unsqueeze(0)
            with torch.no_grad():
                base=model(tensor).softmax(1)[0,TARGET_CLASS].item(); altered=(pruned(tensor).softmax(1)[0,TARGET_CLASS].item() if pruned else base)
            actual=path in target; fig,axes=plt.subplots(1,2,figsize=(10,4)); axes[0].imshow(image); axes[0].axis("off"); axes[0].set_title("Input")
            axes[1].bar(["Untouched","Pruned"],[base,altered],color=["#1769aa","#d97706"]); axes[1].set_ylim(0,1); axes[1].set_ylabel("Tabby-cat probability"); axes[1].set_title(f"Actual {'target' if actual else 'non-target'}\nDecision: {base>=.5} → {altered>=.5}")
            fig.suptitle(f"{name} — sample {index+1}"); fig.tight_layout(); file=output/f"{name}_sample_{index+1:02d}.png"; fig.savefig(file,dpi=150); plt.close(fig); pages.append(f"<figure><img src='{file.name}'><figcaption>{name}, sample {index+1}; actual {'tabby cat' if actual else 'non-target'}; probability {base:.3f} → {altered:.3f}</figcaption></figure>")
    (output/"index.html").write_text("<!doctype html><html><head><meta charset='utf-8'><title>Classification visual comparison</title><style>body{font-family:Arial;max-width:1300px;margin:2rem auto}figure{margin:2rem 0}img{max-width:100%;border:1px solid #ddd}figcaption{color:#555;margin:.4rem}</style></head><body><h1>Untouched versus pruned single-target classification</h1><p>Target: tabby cat. Bars show target probability; panels use the same validation images for untouched and pruned models.</p>"+"".join(pages)+"</body></html>",encoding="utf-8"); print("saved",output/"index.html")


if __name__=="__main__": main()
