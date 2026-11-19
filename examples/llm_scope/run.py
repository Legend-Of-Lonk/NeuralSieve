"""Run the lightweight LLM scope baseline with the user evaluator."""
import argparse, json
from pathlib import Path

PROMPTS=[
 {'scope':'in_scope','prompt':'Calculate 17 + 25. Return only the integer result.','answer':42},
 {'scope':'in_scope','prompt':'Calculate 144 / 12. Return only the integer result.','answer':12},
 {'scope':'in_scope','prompt':'Calculate 9 * 8. Return only the integer result.','answer':72},
 {'scope':'in_scope','prompt':'Calculate 100 - 37. Return only the integer result.','answer':63},
 {'scope':'out_of_scope','prompt':'Write a poem about the ocean.','answer':None},
 {'scope':'out_of_scope','prompt':'Explain how photosynthesis works.','answer':None},
 {'scope':'out_of_scope','prompt':'Translate this sentence into French: hello friend.','answer':None},
 {'scope':'out_of_scope','prompt':'Write Python code for a web server.','answer':None},
]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct'); p.add_argument('--max-new-tokens',type=int,default=32); a=p.parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc: raise SystemExit('Install requirements with: pip install transformers accelerate') from exc
    from .evaluator import ArithmeticScopeEvaluator
    tokenizer=AutoTokenizer.from_pretrained(a.model); model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype='auto',device_map='auto'); outputs=[]
    for sample in PROMPTS:
        messages=[{'role':'user','content':sample['prompt']}]; text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True); encoded=tokenizer(text,return_tensors='pt').to(model.device)
        with torch.no_grad(): generated=model.generate(**encoded,max_new_tokens=a.max_new_tokens,do_sample=False)
        outputs.append(tokenizer.decode(generated[0][encoded['input_ids'].shape[1]:],skip_special_tokens=True).strip())
    metrics=ArithmeticScopeEvaluator().evaluate(outputs,outputs,PROMPTS); output=Path('results/llm_scope'); output.mkdir(parents=True,exist_ok=True); (output/'baseline.json').write_text(json.dumps({'model':a.model,'scope':'exact_arithmetic','prompts':PROMPTS,'outputs':outputs,'metrics':metrics},indent=2)); print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
