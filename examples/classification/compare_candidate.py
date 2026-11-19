"""Post-pruning original-versus-pruned prediction gallery for classification."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights

from neuralsieve import ExperimentStore
from .prune_adapter import build


def probs(output):
    scores = output.detach().cpu().numpy().reshape(-1)
    scores -= scores.max(); values = np.exp(scores); return values / values.sum()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--database', default='results/databases/resnet18_dog_prune_max.sqlite3'); p.add_argument('--candidate-id', default=None); p.add_argument('--output', default='results/resnet18_dog_prune_max/comparison'); p.add_argument('--images-per-class', type=int, default=10); p.add_argument('--dataset-root', default='data/imagenet-mini/imagenet-mini/val'); args = p.parse_args()
    store = ExperimentStore(args.database); rows=[]
    for row in store.all():
        item=(row.get('metadata') or {}).get('v11_candidate') or {}
        if item.get('removed_components'): rows.append(item)
    if args.candidate_id:
        item=next((x for x in rows if x.get('candidate_id')==args.candidate_id),None)
    else:
        item=max(rows,key=lambda x:(x.get('evaluator_quality_score',-1),x.get('compression_fraction',0)),default=None)
    if item is None: raise KeyError('no candidate found')
    context=build({'checkpoint':'results/model_weights/hub/checkpoints/resnet18-f37072fd.pth','dataset_root':args.dataset_root,'samples_per_class':args.images_per_class})
    model=context['model']; backend=context['backend']; evaluator=context['evaluator']; pruned,cost=backend.materialize(model,item['removed_components'])
    dataset=ImageFolder(args.dataset_root); transform=ResNet18_Weights.DEFAULT.transforms(); dog=evaluator.dog_classes
    dog_paths=[x for x in dataset.samples if x[1] in dog][:args.images_per_class]; other_paths=[x for x in dataset.samples if x[1] not in dog][:args.images_per_class]; selected=dog_paths+other_paths
    categories=ResNet18_Weights.DEFAULT.meta['categories']; output=Path(args.output); images=output/'images'; images.mkdir(parents=True,exist_ok=True); records=[]
    for index,(path,label) in enumerate(selected):
        image=Image.open(path).convert('RGB'); sample={'image':transform(image),'label':label}; original=backend.predict(model,sample); reduced=backend.predict(pruned,sample); op=probs(torch.as_tensor(original)); pp=probs(torch.as_tensor(reduced));
        def top(values): return [{'class_index':int(i),'label':categories[int(i)],'probability':float(values[i])} for i in values.argsort()[-5:][::-1]]
        image_name=f'{index:03d}_{Path(path).name}'; image.save(images/image_name)
        records.append({'image':str(path),'gallery_image':f'images/{image_name}','actual_class_index':label,'actual_label':categories[label],'actual_is_dog':label in dog,'original_top5':top(op),'pruned_top5':top(pp),'original_dog_probability':float(op[list(dog)].sum()),'pruned_dog_probability':float(pp[list(dog)].sum()),'top1_same':int(op.argmax())==int(pp.argmax())})
    summary={'candidate_id':item['candidate_id'],'removed_components':item['removed_components'],'compression_fraction':item['compression_fraction'],'candidate_metrics':item.get('metrics'),'physical_materialization':cost,'image_count':len(records),'top1_agreement':sum(x['top1_same'] for x in records)/max(len(records),1),'original_dog_mean':sum(x['original_dog_probability'] for x in records)/max(len(records),1),'pruned_dog_mean':sum(x['pruned_dog_probability'] for x in records)/max(len(records),1),'records':records}
    (output/'comparison.json').write_text(json.dumps(summary,indent=2,sort_keys=True),encoding='utf-8')
    cards=[]
    for x in records:
        def rows(key): return ''.join(f"<li>{v['label']}: {v['probability']:.1%}</li>" for v in x[key])
        cards.append(f"<article><img src='{x['gallery_image']}'><h3>{'DOG' if x['actual_is_dog'] else 'NON-DOG'} · {x['actual_label']}</h3><p>Dog probability: {x['original_dog_probability']:.1%} → {x['pruned_dog_probability']:.1%}; top-1 {'same' if x['top1_same'] else 'changed'}</p><div class='cols'><section><b>Original</b><ol>{rows('original_top5')}</ol></section><section><b>Pruned</b><ol>{rows('pruned_top5')}</ol></section></div></article>")
    html="<!doctype html><html><head><meta charset='utf-8'><title>Original versus pruned dog classifier</title><style>body{font-family:system-ui;max-width:1500px;margin:2rem auto;color:#20252b}.summary{padding:1rem;background:#eef5fb;border-radius:8px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:1rem}article{border:1px solid #ddd;border-radius:8px;padding:1rem}img{width:100%;height:240px;object-fit:contain;background:#f5f5f5}.cols{display:grid;grid-template-columns:1fr 1fr;gap:1rem}li{font-size:.9rem;margin:.25rem}</style></head><body><h1>Untouched versus pruned ResNet-18</h1><div class='summary'><p>Candidate <code>"+item['candidate_id']+"</code>; removed: <code>"+", ".join(item['removed_components'])+"</code>; physical reduction: <b>"+f"{item['compression_fraction']:.1%}"+"</b>.</p><p>Top-1 agreement across the gallery: <b>"+f"{summary['top1_agreement']:.1%}"+"</b>. Dog confidence mean: "+f"{summary['original_dog_mean']:.1%}"+" → "+f"{summary['pruned_dog_mean']:.1%}"+".</p></div><div class='grid'>"+''.join(cards)+"</div><p><a href='comparison.json'>Raw comparison JSON</a></p></body></html>"
    (output/'index.html').write_text(html,encoding='utf-8'); print('saved',output/'index.html'); store.close()


if __name__=='__main__': main()
