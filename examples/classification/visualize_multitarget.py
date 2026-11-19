import json
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.datasets import ImageFolder
from examples.classification.run_pruning import MODELS, ROOTS, candidates, load_model, materialize
from examples.classification.run_multitarget import TARGETS

def main():
    report=json.loads(Path('results/classification_multitarget/report.json').read_text()); datasets=[ImageFolder(root) for root in ROOTS]; out=Path('results/classification_multitarget/gallery'); out.mkdir(parents=True,exist_ok=True); pages=[]
    for target_name,info in TARGETS.items():
        paths=[p for d in datasets for p,y in d.samples if d.classes[y]==info['synset']][:3]+[p for d in datasets for p,y in d.samples if d.classes[y]!=info['synset']][:3]
        for model_name,(factory,weights,checkpoint) in MODELS.items():
            model=load_model(factory,checkpoint); transform=weights.transforms(); entries=report['models'][model_name][target_name]; best=max(entries['candidates'],key=lambda c:(c['metrics']['target_f1'],c['reduction_fraction'])); chosen=next(c for c in candidates(model_name,model) if c[0]==best['candidate']); pruned=materialize(model_name,model,chosen); target_class=info['class']
            for i,path in enumerate(paths):
                image=Image.open(path).convert('RGB'); tensor=transform(image).unsqueeze(0)
                with torch.no_grad(): base=model(tensor).softmax(1)[0,target_class].item(); altered=pruned(tensor).softmax(1)[0,target_class].item()
                actual=i<3; fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].imshow(image); ax[0].axis('off'); ax[0].set_title('Input'); ax[1].bar(['Untouched','Pruned'],[base,altered],color=['#1769aa','#d97706']); ax[1].set_ylim(0,1); ax[1].set_ylabel('Target probability'); ax[1].set_title(f"Actual {'target' if actual else 'non-target'}\n{base:.3f} → {altered:.3f}"); fig.suptitle(f'{model_name} — {target_name}'); fig.tight_layout(); file=out/f'{target_name}_{model_name}_{i+1:02d}.png'; fig.savefig(file,dpi=140); plt.close(fig); pages.append(f"<figure><img src='{file.name}'><figcaption>{target_name} / {model_name} — {'target' if actual else 'non-target'}; {base:.3f} → {altered:.3f}</figcaption></figure>")
    (out/'index.html').write_text("<!doctype html><html><head><meta charset='utf-8'><title>Multi-target visual gallery</title><style>body{font-family:Arial;max-width:1300px;margin:2rem auto}figure{margin:2rem 0}img{max-width:100%;border:1px solid #ddd}figcaption{color:#555}</style></head><body><h1>Multi-target untouched versus pruned gallery</h1><p>Three target and three non-target examples are shown per model and target. Bars show target probability before and after pruning.</p>"+''.join(pages)+"</body></html>",encoding='utf-8'); print('saved',out/'index.html')
if __name__=='__main__': main()
