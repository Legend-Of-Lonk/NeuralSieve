"""Materialize a DistilBERT candidate and generate its comparison page."""
import argparse, html, json, os
from pathlib import Path
os.environ.setdefault('HF_HOME', str(Path('results/huggingface_cache').resolve()))
os.environ.setdefault('HF_DATASETS_CACHE', str(Path('results/huggingface_cache/datasets').resolve()))
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from neuralsieve import ExperimentStore

def main():
    p=argparse.ArgumentParser(); p.add_argument('--database',default='results/databases/text_sentiment_model_experiments.sqlite3'); p.add_argument('--candidate-id',required=True); p.add_argument('--model',default='distilbert-base-uncased-finetuned-sst-2-english'); p.add_argument('--limit',type=int,default=25); p.add_argument('--output',default=None); p.add_argument('--compare',action='store_true'); a=p.parse_args()
    store=ExperimentStore(a.database); row=store.get(a.candidate_id)
    if row is None: raise KeyError(f'candidate not found: {a.candidate_id}')
    item=(row.get('metadata') or {}).get('v11_candidate') or {}; components=item.get('removed_components') or [None]; indices=[int(component.rsplit('[',1)[1].rstrip(']')) for component in components]; original=AutoModelForSequenceClassification.from_pretrained(a.model).eval(); pruned=AutoModelForSequenceClassification.from_pretrained(a.model).eval(); [delattr(pruned.distilbert.transformer.layer, str(index)) for index in []];
    for index in sorted(indices,reverse=True): del pruned.distilbert.transformer.layer[index]
    component=', '.join(components); output=Path(a.output or f'results/text_sentiment/candidate_{a.candidate_id}'); output.mkdir(parents=True,exist_ok=True)
    if not a.compare:
        torch.save({'state_dict':pruned.state_dict(),'metadata':item},output/'pruned_model.pth'); print('saved',output/'pruned_model.pth'); store.close(); return
    tokenizer=AutoTokenizer.from_pretrained(a.model); data=load_dataset('stanfordnlp/sst2',split=f'validation[:{a.limit}]'); rows=[]
    with torch.no_grad():
        for sample in data:
            encoded=tokenizer(sample['sentence'],return_tensors='pt',truncation=True); base=int(original(**encoded).logits.argmax(-1).item()); altered=int(pruned(**encoded).logits.argmax(-1).item()); rows.append({'text':sample['sentence'],'label':int(sample['label']),'original':base,'pruned':altered})
    (output/'comparison.json').write_text(json.dumps({'candidate_id':a.candidate_id,'removed_component':component,'samples':rows},indent=2),encoding='utf-8'); table=''.join(f"<tr><td>{html.escape(r['text'])}</td><td>{r['label']}</td><td>{r['original']}</td><td>{r['pruned']}</td><td>{'unchanged' if r['original']==r['pruned'] else 'changed'}</td></tr>" for r in rows); comparison=output/'comparison'; comparison.mkdir(parents=True,exist_ok=True); (comparison/'index.html').write_text("<!doctype html><html><head><meta charset='utf-8'><title>Original versus pruned sentiment</title><style>body{font-family:system-ui;max-width:1400px;margin:2rem auto}table{border-collapse:collapse;width:100%}th,td{padding:.6rem;border-bottom:1px solid #ddd;text-align:left}th{background:#edf2f5}</style></head><body><h1>Original versus pruned sentiment</h1><p>Candidate <code>"+html.escape(a.candidate_id)+"</code>; removed <code>"+html.escape(component)+"</code>. Outputs: 0 negative, 1 positive.</p><table><thead><tr><th>Input text</th><th>Expected</th><th>Original</th><th>Pruned</th><th>Status</th></tr></thead><tbody>"+table+"</tbody></table></body></html>",encoding='utf-8'); print('saved',comparison/'index.html'); store.close()
if __name__=='__main__': main()
