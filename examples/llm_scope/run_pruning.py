"""CPU-bounded Qwen scope compression search."""
import argparse, hashlib, itertools, json, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ.setdefault('HF_HOME',str(Path('results/huggingface_cache').resolve()))
from neuralsieve import ExperimentStore, add_physical_candidate
from .run import PROMPTS
from .conditional_probe import EXPANDED_PROMPTS
from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct'); p.add_argument('--budget',type=int,default=32); p.add_argument('--max-components',type=int,default=1); p.add_argument('--max-new-tokens',type=int,default=32); p.add_argument('--workers',type=int,default=1,help='parallel candidate evaluations; CPU only'); p.add_argument('--device',default='auto',choices=('auto','cpu','cuda')); p.add_argument('--prompt-set',default='original',choices=('original','expanded')); p.add_argument('--database',default='results/databases/llm_scope_model_experiments.sqlite3'); a=p.parse_args(); samples=EXPANDED_PROMPTS if a.prompt_set=='expanded' else PROMPTS; contract_id='exact_arithmetic_v2' if a.prompt_set=='expanded' else 'exact_arithmetic'; task_id='llm_exact_arithmetic_v2' if a.prompt_set=='expanded' else 'llm_exact_arithmetic'
    if a.workers < 1: raise SystemExit('--workers must be at least 1')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    device=torch.device('cuda' if a.device=='cuda' or (a.device=='auto' and torch.cuda.is_available()) else 'cpu')
    if device.type == 'cuda' and a.workers > 1: raise SystemExit('use --workers 1 on CUDA; each candidate is a full physical model copy')
    if device.type == 'cpu' and a.workers > 1:
        configured=int(os.environ.get('OMP_NUM_THREADS','4'))
        torch.set_num_threads(max(1, configured // a.workers))
        torch.set_num_interop_threads(1)
    tokenizer=AutoTokenizer.from_pretrained(a.model); model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype='auto').to(device).eval(); materializer=QwenMaterializer(); evaluator=ArithmeticScopeEvaluator()
    def run(candidate):
        outputs=[]
        for sample in samples:
            text=tokenizer.apply_chat_template([{'role':'user','content':sample['prompt']}],tokenize=False,add_generation_prompt=True); encoded=tokenizer(text,return_tensors='pt').to(device)
            with torch.no_grad(): generated=candidate.generate(**encoded,max_new_tokens=a.max_new_tokens,do_sample=False)
            outputs.append(tokenizer.decode(generated[0][encoded['input_ids'].shape[1]:],skip_special_tokens=True).strip())
        return outputs
    references=run(model); atoms=materializer.discover_components(model); candidates=[tuple()]+[tuple([x]) for x in atoms]
    for size in range(2,a.max_components+1): candidates.extend(tuple(x) for x in itertools.combinations(atoms,size))
    candidates=candidates if a.budget<=0 else candidates[:a.budget]; store=ExperimentStore(a.database); before=sum(p.numel() for p in model.parameters()); baseline=evaluator.evaluate(references,references,samples); add_physical_candidate(store,{'removed_components':[],'parameter_count_before':before,'parameter_count_after':before,'parameter_equivalent_removed':0,'compression_fraction':0,'evaluator_quality_score':baseline['evaluator_quality'],'metrics':baseline,'physical_materialization':{'physical_pruning_status':'untouched_baseline','materializer':'QwenMaterializer'}},task_identifier=task_id,contract_id=contract_id,sample_count=len(samples),evidence_status='directly_measured_baseline',provenance={'model_architecture':'qwen2','evaluator_version':evaluator.version,'prompt_set':a.prompt_set}); results=[]
    def evaluate_candidate(ids):
        altered,materialization=materializer.materialize(model,ids)
        metrics=evaluator.evaluate(references,run(altered),samples)
        return {'removed_components':list(ids),'parameter_count_before':before,'parameter_count_after':materialization['parameter_count_after'],'parameter_equivalent_removed':materialization['parameter_equivalent_removed'],'compression_fraction':materialization['compression_fraction'],'evaluator_quality_score':metrics['evaluator_quality'],'metrics':metrics,'physical_materialization':materialization}
    def candidate_id(ids):
        configuration={'schema_version':'1.1.0','contract_id':contract_id,'sample_count':len(samples),'modifications':[{'component_id':component,'modification_type':'physical_structural_reduction'} for component in ids]}
        return hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()[:20]
    pending=[ids for ids in candidates if ids and not store.has(candidate_id(ids))]
    skipped=len(candidates)-1-len(pending)
    if skipped: print('resuming:',skipped,'candidates already stored; evaluating',len(pending),'new candidates',flush=True)
    executor=ThreadPoolExecutor(max_workers=a.workers) if a.workers > 1 else None
    try:
        measured=executor.map(evaluate_candidate,pending) if executor else map(evaluate_candidate,pending)
        for index,item in enumerate(measured,1):
            add_physical_candidate(store,item,task_identifier=task_id,contract_id=contract_id,sample_count=len(samples),provenance={'model_architecture':'qwen2','evaluator_version':evaluator.version,'prompt_set':a.prompt_set}); results.append(item); print(index,'/',len(pending),round(item['evaluator_quality_score'],3),item['removed_components'],flush=True)
    finally:
        if executor: executor.shutdown(wait=True)
    out=Path('results/llm_scope'); out.mkdir(parents=True,exist_ok=True); (out/'candidate_evaluations.json').write_text(json.dumps(results,indent=2,sort_keys=True)); store.close(); from examples.refresh_catalog import refresh; refresh(a.database,out/'index.html')
if __name__=='__main__': main()
