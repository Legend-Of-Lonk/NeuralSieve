"""End-to-end Qwen V2 pipeline orchestrator."""
import os
import subprocess
import sys
from pathlib import Path


def _run(module, args):
    command=[sys.executable,'-m',module,*args]
    print('RUN', ' '.join(command), flush=True)
    subprocess.run(command, check=True)


def run_from_config(config):
    database=config.get('database','results/databases/llm_scope_v2_pipeline.sqlite3')
    model=config.get('model','Qwen/Qwen2.5-0.5B-Instruct')
    device=config.get('device','auto')
    output=Path(config.get('output','results/llm_scope_v2_pipeline'))
    output.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('HF_HUB_OFFLINE','1' if config.get('offline',False) else '0')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1' if config.get('offline',False) else '0')
    if config.get('atomic',True):
        _run('examples.llm_scope.run_pruning',['--model',model,'--budget',str(config.get('atomic_budget',0)),'--max-components','1','--max-new-tokens',str(config.get('max_new_tokens',32)),'--workers','1','--device',device,'--prompt-set','expanded','--database',database])
    interactions=output/'interactions'
    if config.get('pairs',True):
        _run('examples.llm_scope.promote',['--database',database,'--model',model,'--top',str(config.get('pair_top',10)),'--include-all-layers','--depth','2','--budget',str(config.get('pair_budget',200)),'--max-new-tokens',str(config.get('max_new_tokens',32)),'--device',device,'--prompt-set','expanded'])
    if config.get('analyze',True):
        _run('examples.llm_scope.analyze_interactions',['--database',database,'--output',str(interactions)])
    conditional=output/'conditional'
    if config.get('conditional',True):
        _run('examples.llm_scope.conditional_probe',['--database',database,'--interactions',str(interactions/'interaction_pairs.json'),'--output',str(conditional),'--top',str(config.get('conditional_top',5)),'--max-new-tokens',str(config.get('max_new_tokens',24)),'--device',device])
    path=output/'path'; path.mkdir(parents=True,exist_ok=True)
    if config.get('activation',True):
        _run('examples.llm_scope.activation_patch',['--conditional',str(conditional/'conditional_probes.json'),'--output',str(path/'refined_activation_patching.json'),'--device',device])
        _run('examples.llm_scope.token_position_patch',['--output',str(path/'token_position_patching.json'),'--device',device])
        _run('examples.llm_scope.group_activation_patch',['--output',str(path/'group_activation_patching.json'),'--device',device])
    if config.get('beam',True):
        from .protected_beam import run_from_config as run_beam
        beam_config={**config,'database':database,'output':str(output/'beam'),'protected_components':config.get('protected_components',['model.layers[4]','model.layers[10]']),'offline':config.get('offline',False)}
        run_beam(beam_config)
    print('NeuralSieve V2 pipeline complete:',output,flush=True)


def main(config_path):
    import yaml
    run_from_config(yaml.safe_load(Path(config_path).read_text(encoding='utf-8')))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--config',required=True); args=parser.parse_args(); main(args.config)
