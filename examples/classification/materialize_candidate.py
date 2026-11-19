"""Materialize a standardized torchvision classification candidate."""
import argparse, json
from pathlib import Path
from neuralsieve import ExperimentStore
from examples.classification.run_pruning import MODELS, candidates, load_model, materialize

def main():
    p=argparse.ArgumentParser(); p.add_argument('--database',default='results/databases/classification_model_experiments.sqlite3'); p.add_argument('--candidate-id',required=True); p.add_argument('--output',default=None); args=p.parse_args(); store=ExperimentStore(args.database); row=store.get(args.candidate_id)
    if row is None: raise KeyError(f'candidate not found: {args.candidate_id}')
    meta=row.get('metadata') or {}; model_name=meta.get('model_architecture'); item=meta.get('v11_candidate') or {}; removed=(item.get('removed_components') or [None])[0]
    if model_name not in MODELS: raise ValueError(f'unsupported model backend: {model_name}')
    model=load_model(*MODELS[model_name][::2]); chosen=next(c for c in candidates(model_name,model) if c[0]==removed); pruned=materialize(model_name,model,chosen); output=Path(args.output or f'results/classification_multitarget/candidate_{args.candidate_id}/pruned_model.pth'); output.parent.mkdir(parents=True,exist_ok=True); import torch; torch.save({'state_dict':pruned.state_dict(),'metadata':item},output); print('saved',output); store.close()
if __name__=='__main__': main()
