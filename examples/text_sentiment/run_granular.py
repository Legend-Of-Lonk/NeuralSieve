"""Granular DistilBERT search: layers, attention heads, FFN groups, and mixes."""
import argparse, copy, itertools, json, os
from pathlib import Path
os.environ.setdefault('HF_HOME', str(Path('results/huggingface_cache').resolve())); os.environ.setdefault('HF_DATASETS_CACHE', str(Path('results/huggingface_cache/datasets').resolve()))
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from neuralsieve import ExperimentStore, add_physical_candidate
from examples.text_sentiment.evaluator import SentimentEvaluator
from examples.text_sentiment.distilbert_materializer import DistilBERTMaterializer

def compatible(ids):
    whole={x.split('layer[',1)[1].split(']',1)[0] for x in ids if '.attention.' not in x and '.ffn.' not in x}
    return not any(x.split('layer[',1)[1].split(']',1)[0] in whole for x in ids if '.attention.' in x or '.ffn.' in x)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='distilbert-base-uncased-finetuned-sst-2-english'); p.add_argument('--limit',type=int,default=25); p.add_argument('--max-components',type=int,default=2); p.add_argument('--granularity',choices=('layers','fine','all'),default='all'); p.add_argument('--budget',type=int,default=100); p.add_argument('--database',default='results/databases/text_sentiment_model_experiments.sqlite3'); a=p.parse_args()
    data=load_dataset('stanfordnlp/sst2',split=f'validation[:{a.limit}]'); samples=[{'text':r['sentence'],'label':r['label']} for r in data]; tokenizer=AutoTokenizer.from_pretrained(a.model); model=AutoModelForSequenceClassification.from_pretrained(a.model).eval(); evaluator=SentimentEvaluator(); materializer=DistilBERTMaterializer()
    def run(candidate):
        with torch.no_grad(): return [candidate(**tokenizer(s['text'],return_tensors='pt',truncation=True)).logits[0].cpu() for s in samples]
    references=run(model); atoms=materializer.discover_components(model); atoms=[x for x in atoms if a.granularity=='all' or (a.granularity=='layers' and '.attention.' not in x and '.ffn.' not in x) or (a.granularity=='fine' and ('.attention.' in x or '.ffn.' in x))]; candidates=[tuple()] + [tuple([x]) for x in atoms]
    for size in range(2,a.max_components+1): candidates.extend(tuple(combo) for combo in itertools.combinations(atoms,size) if compatible(combo))
    candidates=candidates if a.budget<=0 else candidates[:a.budget]; store=ExperimentStore(a.database); before=sum(p.numel() for p in model.parameters()); baseline=evaluator.evaluate(references,references,samples); add_physical_candidate(store,{'removed_components':[],'parameter_count_before':before,'parameter_count_after':before,'parameter_equivalent_removed':0,'compression_fraction':0,'evaluator_quality_score':baseline['evaluator_quality'],'metrics':baseline,'physical_materialization':{'physical_pruning_status':'untouched_baseline','materializer':'DistilBERTMaterializer'}},task_identifier='text_sentiment_sst2',contract_id='sentiment_sst2',sample_count=len(samples),evidence_status='directly_measured_baseline',provenance={'model_architecture':'distilbert'}); results=[]
    for index,ids in enumerate(candidates):
        if not ids: continue
        altered,materialization=materializer.materialize(model,ids); metrics=evaluator.evaluate(references,run(altered),samples); item={'removed_components':list(ids),'parameter_count_before':before,'parameter_count_after':materialization['parameter_count_after'],'parameter_equivalent_removed':materialization['parameter_equivalent_removed'],'compression_fraction':materialization['compression_fraction'],'evaluator_quality_score':metrics['evaluator_quality'],'metrics':metrics,'physical_materialization':materialization}; add_physical_candidate(store,item,task_identifier='text_sentiment_sst2',contract_id='sentiment_sst2',sample_count=len(samples),provenance={'model_architecture':'distilbert'}); results.append(item); print(index+1,'/',len(candidates),ids,round(metrics['evaluator_quality'],4),flush=True)
    output=Path('results/text_sentiment'); output.mkdir(parents=True,exist_ok=True); (output/'granular_candidate_evaluations.json').write_text(json.dumps(results,indent=2,sort_keys=True)); store.close(); from examples.refresh_catalog import refresh; refresh(a.database,output/'index.html')
if __name__=='__main__': main()
