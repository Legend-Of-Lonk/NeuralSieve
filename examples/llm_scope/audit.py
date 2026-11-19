"""Post-pruning audit: compare scoped and unrelated behavior."""
import argparse, json, os
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuralsieve import ExperimentStore
from .qwen_materializer import QwenMaterializer
from .run import PROMPTS
from .conditional_probe import EXPANDED_PROMPTS
from .evaluator import ArithmeticScopeEvaluator

GENERAL=[
 {'name':'poetry','prompt':'Write two lines of a poem about the ocean.','check':['ocean','sea']},
 {'name':'translation','prompt':'Translate "hello friend" into French.','check':['bonjour','ami']},
 {'name':'explanation','prompt':'Explain photosynthesis in one sentence.','check':['plant','sun','light']},
 {'name':'coding','prompt':'Write a Python function that adds two numbers.','check':['def','return']},
 {'name':'qa','prompt':'What is the capital of France?','check':['paris']},
]

def generate(model,tokenizer,prompt,max_new_tokens):
    text=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True); encoded=tokenizer(text,return_tensors='pt'); generated=model.generate(**encoded,max_new_tokens=max_new_tokens,do_sample=False); return tokenizer.decode(generated[0][encoded['input_ids'].shape[1]:],skip_special_tokens=True).strip()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--candidate-id',required=True); p.add_argument('--database',default='results/databases/llm_scope_v2.sqlite3'); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct'); p.add_argument('--max-new-tokens',type=int,default=48); p.add_argument('--prompt-set',choices=('original','expanded'),default='expanded'); p.add_argument('--output',default=None); a=p.parse_args(); store=ExperimentStore(a.database); row=store.get(a.candidate_id)
    if row is None: raise KeyError(a.candidate_id)
    item=(row.get('metadata') or {}).get('v11_candidate') or {}; ids=item.get('removed_components') or []; tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True); original=AutoModelForCausalLM.from_pretrained(a.model,device_map='cpu',local_files_only=True).eval(); pruned,_=QwenMaterializer().materialize(original,ids); rows=[]
    arithmetic=ArithmeticScopeEvaluator()
    arithmetic_prompts=EXPANDED_PROMPTS if a.prompt_set=='expanded' else PROMPTS
    for probe in arithmetic_prompts:
        if probe.get('scope') != 'in_scope':
            continue
        before=generate(original,tokenizer,probe['prompt'],a.max_new_tokens); after=generate(pruned,tokenizer,probe['prompt'],a.max_new_tokens)
        expected=probe.get('answer'); rows.append({**probe,'name':probe['prompt'],'category':'scoped_arithmetic','expected':expected,'original_output':before,'pruned_output':after,'original_matches':arithmetic._answer(before)==expected,'pruned_matches':arithmetic._answer(after)==expected})
    for probe in GENERAL:
        before=generate(original,tokenizer,probe['prompt'],a.max_new_tokens); after=generate(pruned,tokenizer,probe['prompt'],a.max_new_tokens); rows.append({**probe,'category':'out_of_scope','original_output':before,'pruned_output':after,'original_matches':any(k in before.lower() for k in probe['check']),'pruned_matches':any(k in after.lower() for k in probe['check'])})
    output=Path(a.output) if a.output else Path('results/llm_scope')/f'candidate_{a.candidate_id}'/'comparison'; output.mkdir(parents=True,exist_ok=True); (output/'audit.json').write_text(json.dumps({'candidate_id':a.candidate_id,'removed_components':ids,'prompt_set':a.prompt_set,'audit':rows},indent=2),encoding='utf-8'); table=''.join(f"<tr><td>{r['category']}</td><td>{r['name']}</td><td>{r['original_matches']}</td><td>{r['pruned_matches']}</td><td><pre>{r['original_output']}</pre></td><td><pre>{r['pruned_output']}</pre></td></tr>" for r in rows); (output/'index.html').write_text("<!doctype html><html><head><meta charset='utf-8'><title>LLM scope audit</title><style>body{font-family:system-ui;max-width:1600px;margin:2rem auto}table{border-collapse:collapse;width:100%}th,td{padding:.6rem;border:1px solid #ddd;vertical-align:top}th{background:#edf2f5}pre{white-space:pre-wrap;max-width:450px}</style></head><body><h1>Scoped capability versus general capability</h1><p>Arithmetic is the evaluator-defined scope. The other prompts are a post-pruning audit of unrelated capabilities.</p><table><thead><tr><th>Category</th><th>Probe</th><th>Original matched</th><th>Pruned matched</th><th>Original output</th><th>Pruned output</th></tr></thead><tbody>"+table+"</tbody></table></body></html>",encoding='utf-8'); print('saved',output/'index.html'); store.close()
if __name__=='__main__': main()
