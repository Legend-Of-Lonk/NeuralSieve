"""Physically prune DistilBERT layers using the user-owned sentiment evaluator."""
import argparse, copy, json, os, itertools
from pathlib import Path
os.environ.setdefault('HF_DATASETS_CACHE', str(Path('results/huggingface_cache/datasets').resolve()))
os.environ.setdefault('HF_HOME', str(Path('results/huggingface_cache').resolve()))
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from neuralsieve import ExperimentStore, add_physical_candidate
from .evaluator import SentimentEvaluator

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='distilbert-base-uncased-finetuned-sst-2-english'); p.add_argument('--limit',type=int,default=25); p.add_argument('--max-layers',type=int,default=1,help='maximum number of transformer layers to remove together'); p.add_argument('--database',default='results/databases/text_sentiment_model_experiments.sqlite3'); args=p.parse_args()
    data=load_dataset('stanfordnlp/sst2',split=f'validation[:{args.limit}]'); samples=[{'text':r['sentence'],'label':r['label']} for r in data]; tokenizer=AutoTokenizer.from_pretrained(args.model); model=AutoModelForSequenceClassification.from_pretrained(args.model).eval(); evaluator=SentimentEvaluator()
    def run(candidate):
        values=[]
        with torch.no_grad():
            for sample in samples:
                encoded=tokenizer(sample['text'],return_tensors='pt',truncation=True); values.append(candidate(**encoded).logits[0].cpu())
        return values
    references=run(model); store=ExperimentStore(args.database); results=[]; before=sum(p.numel() for p in model.parameters()); baseline_metrics=evaluator.evaluate(references,references,samples); add_physical_candidate(store,{'removed_components':[],'parameter_count_before':before,'parameter_count_after':before,'parameter_equivalent_removed':0,'compression_fraction':0.0,'evaluator_quality_score':baseline_metrics['evaluator_quality'],'metrics':baseline_metrics,'physical_materialization':{'physical_pruning_status':'untouched_baseline','materializer':'DistilBertLayerMaterializer'}},task_identifier='text_sentiment_sst2',contract_id='sentiment_sst2',sample_count=len(samples),evidence_status='directly_measured_baseline',provenance={'model_architecture':'distilbert','model_name':args.model})
    layer_count=len(model.distilbert.transformer.layer)
    for size in range(1,min(args.max_layers,layer_count)+1):
        for indices in itertools.combinations(range(layer_count),size):
            candidate=copy.deepcopy(model)
            for index in sorted(indices,reverse=True): del candidate.distilbert.transformer.layer[index]
            candidate.eval(); outputs=run(candidate); metrics=evaluator.evaluate(references,outputs,samples); after=sum(p.numel() for p in candidate.parameters()); removed=[f'distilbert.transformer.layer[{index}]' for index in indices]; item={'removed_components':removed,'parameter_count_before':before,'parameter_count_after':after,'parameter_equivalent_removed':before-after,'compression_fraction':(before-after)/before,'evaluator_quality_score':metrics['evaluator_quality'],'metrics':metrics,'physical_materialization':{'physical_pruning_status':'physically_materialized','materializer':'DistilBertLayerMaterializer','component_type':'transformer_layer'}}; add_physical_candidate(store,item,task_identifier='text_sentiment_sst2',contract_id='sentiment_sst2',sample_count=len(samples),provenance={'model_architecture':'distilbert','model_name':args.model}); results.append(item); print(indices,'quality',round(metrics['evaluator_quality'],4),flush=True)
    output=Path('results/text_sentiment'); output.mkdir(parents=True,exist_ok=True); (output/'candidate_evaluations.json').write_text(json.dumps(results,indent=2,sort_keys=True)); store.close(); from examples.refresh_catalog import refresh; refresh(args.database, output/'index.html'); print('saved',args.database)
if __name__=='__main__': main()
