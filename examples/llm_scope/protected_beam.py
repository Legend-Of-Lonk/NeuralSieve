"""Protected-core, evaluator-guided cumulative Qwen compression search."""
import hashlib, json
from pathlib import Path
from neuralsieve import ExperimentStore, add_physical_candidate
from .conditional_probe import EXPANDED_PROMPTS
from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer


def _candidate_id(ids):
    config={'schema_version':'1.1.0','contract_id':'exact_arithmetic_v2','sample_count':len(EXPANDED_PROMPTS),'modifications':[{'component_id':x,'modification_type':'physical_structural_reduction'} for x in sorted(ids)]}
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:20]


def run_from_config(config):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    model_name=config.get('model','Qwen/Qwen2.5-0.5B-Instruct'); database=config.get('database','results/databases/llm_scope_v2.sqlite3'); output=Path(config.get('output','results/llm_scope_v2_beam')); offline=bool(config.get('offline',False)); device_name=config.get('device','auto'); device=torch.device('cuda' if device_name=='cuda' or (device_name=='auto' and torch.cuda.is_available()) else 'cpu')
    protected=set(config.get('protected_components',['model.layers[4]','model.layers[10]'])); steps=int(config.get('steps',4)); beam_width=int(config.get('beam_width',4)); branch_factor=int(config.get('branch_factor',8)); pool_size=int(config.get('pool_size',32)); minimum_quality=float(config.get('minimum_quality',0.95)); max_new_tokens=int(config.get('max_new_tokens',24)); pool_limits=config.get('pool_limits',{'layer':8,'attention':8,'mlp':16})
    tokenizer=AutoTokenizer.from_pretrained(model_name,local_files_only=offline); model=AutoModelForCausalLM.from_pretrained(model_name,torch_dtype='auto',local_files_only=offline).to(device).eval(); materializer=QwenMaterializer(); evaluator=ArithmeticScopeEvaluator(); store=ExperimentStore(database)
    def run(candidate):
        outputs=[]
        for sample in EXPANDED_PROMPTS:
            text=tokenizer.apply_chat_template([{'role':'user','content':sample['prompt']}],tokenize=False,add_generation_prompt=True); encoded=tokenizer(text,return_tensors='pt').to(device)
            with torch.no_grad(): generated=candidate.generate(**encoded,max_new_tokens=max_new_tokens,do_sample=False)
            outputs.append(tokenizer.decode(generated[0][encoded['input_ids'].shape[1]:],skip_special_tokens=True).strip())
        return outputs
    references=run(model); baseline=evaluator.evaluate(references,references,EXPANDED_PROMPTS); before=sum(p.numel() for p in model.parameters())
    add_physical_candidate(store,{'removed_components':[],'parameter_count_before':before,'parameter_count_after':before,'parameter_equivalent_removed':0,'compression_fraction':0,'evaluator_quality_score':baseline['evaluator_quality'],'metrics':baseline,'physical_materialization':{'physical_pruning_status':'untouched_baseline','materializer':'QwenMaterializer'}},task_identifier='llm_exact_arithmetic_v2',contract_id='exact_arithmetic_v2',sample_count=len(EXPANDED_PROMPTS),evidence_status='directly_measured_baseline',provenance={'model_architecture':'qwen2','evaluator_version':evaluator.version,'search_origin':'protected_core_beam'})
    pool_items=[]
    for row in store.all():
        item=(row.get('metadata') or {}).get('v11_candidate') or {}; ids=item.get('removed_components') or []
        if len(ids)==1 and ids[0] not in protected: pool_items.append(item)
    by_kind={'layer':[],'attention':[],'mlp':[]}
    for item in pool_items:
        component=item['removed_components'][0]
        kind='mlp' if '.mlp.' in component else 'attention' if '.self_attn.' in component else 'layer'
        by_kind[kind].append(item)
    for kind in by_kind:
        by_kind[kind].sort(key=lambda item:(item.get('evaluator_quality_score',0),item.get('compression_fraction',0)),reverse=True)
    pool=[]
    for kind in ('layer','attention','mlp'):
        for item in by_kind[kind][:int(pool_limits.get(kind,0))]:
            component=item['removed_components'][0]
            if component not in pool: pool.append(component)
    pool=pool[:pool_size]
    if not pool: raise RuntimeError('no atomic candidates available for protected beam search')
    # Interleave structural kinds so branch_factor cannot accidentally consume
    # the entire layer slice before attention/MLP reductions are considered.
    # The pool remains ranked within each kind, while the search sees a fair
    # first expansion across the available granularities.
    balanced_pool=[]
    kind_pools={}
    for kind in ('layer','attention','mlp'):
        kind_pools[kind]=[x['removed_components'][0] for x in by_kind[kind][:int(pool_limits.get(kind,0))]]
    while len(balanced_pool)<pool_size and any(kind_pools.values()):
        for kind in ('layer','attention','mlp'):
            if kind_pools[kind]:
                component=kind_pools[kind].pop(0)
                if component not in balanced_pool: balanced_pool.append(component)
    pool=balanced_pool[:pool_size]
    beam=[{'ids':tuple(),'quality':baseline['evaluator_quality'],'compression_fraction':0.0,'metrics':baseline}]; evaluated=[]
    def rank(item):
        quality=item['quality']; return (quality>=minimum_quality,-max(0.0,minimum_quality-quality),item['compression_fraction'],quality)
    for step in range(1,steps+1):
        expanded=[]; seen=set()
        for state in beam:
            # Continue to expose all granularities from every state. Without
            # this round-robin selection, a small branch factor makes the
            # ordering of the pool a hidden search constraint.
            available=[x for x in pool if x not in state['ids']]
            for component in available[:branch_factor]:
                ids=tuple(sorted(set(state['ids'])|{component})); key=_candidate_id(ids)
                if key in seen: continue
                seen.add(key); existing=store.get(key)
                if existing:
                    item=(existing.get('metadata') or {}).get('v11_candidate') or {}; expanded.append({'ids':ids,'quality':item.get('evaluator_quality_score',0),'compression_fraction':item.get('compression_fraction',0),'metrics':item.get('metrics') or {}}); continue
                try: altered,materialization=materializer.materialize(model,ids); metrics=evaluator.evaluate(references,run(altered),EXPANDED_PROMPTS)
                except (ValueError,RuntimeError) as exc:
                    evaluated.append({'removed_components':list(ids),'error':f'{type(exc).__name__}: {exc}','evidence_status':'materialization_failed'}); continue
                item={'removed_components':list(ids),'parameter_count_before':before,'parameter_count_after':materialization['parameter_count_after'],'parameter_equivalent_removed':materialization['parameter_equivalent_removed'],'compression_fraction':materialization['compression_fraction'],'evaluator_quality_score':metrics['evaluator_quality'],'metrics':metrics,'physical_materialization':materialization}
                add_physical_candidate(store,item,task_identifier='llm_exact_arithmetic_v2',contract_id='exact_arithmetic_v2',sample_count=len(EXPANDED_PROMPTS),provenance={'model_architecture':'qwen2','evaluator_version':evaluator.version,'search_origin':'protected_core_beam','parent_state':list(state['ids'])}); expanded.append({'ids':ids,'quality':metrics['evaluator_quality'],'compression_fraction':materialization['compression_fraction'],'metrics':metrics}); evaluated.append(item); print('step',step,'quality',round(metrics['evaluator_quality'],3),'removal',round(materialization['compression_fraction']*100,2),ids,flush=True)
        beam=sorted(expanded,key=rank,reverse=True)[:beam_width]
        if not beam: break
    output.mkdir(parents=True,exist_ok=True); (output/'beam_results.json').write_text(json.dumps({'baseline':baseline,'protected_components':sorted(protected),'beam':beam,'evaluated':evaluated},indent=2,sort_keys=True),encoding='utf-8'); store.close(); from examples.refresh_catalog import refresh; refresh(database,output/'index.html'); print('saved',output,flush=True)


def main(config_path):
    import yaml
    run_from_config(yaml.safe_load(Path(config_path).read_text(encoding='utf-8')))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--config',required=True); args=parser.parse_args(); main(args.config)
