"""Convert classification measurements into the canonical V1.1 registry/catalog."""
import argparse, hashlib, json
from pathlib import Path
from neuralsieve import ExperimentStore, add_physical_candidate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='results/classification_multitarget/report.json'); p.add_argument('--database',default='results/databases/classification_model_experiments.sqlite3'); p.add_argument('--output',default='results/classification_multitarget/index.html'); args=p.parse_args()
    report=json.loads(Path(args.input).read_text()); store=ExperimentStore(args.database); count=0
    for model,targets in report['models'].items():
        for target,group in targets.items():
            contract=f'{model}:{target}'
            for candidate in group['candidates']:
                cfg={'schema_version':'1.1.0','contract_id':contract,'model_architecture':model,'sample_count':group['baseline']['image_count'],'modifications':[{'component_id':candidate['candidate'],'modification_type':'physical_structural_reduction'}]}
                candidate_id=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:20]
                before=group['parameter_count']; after=round(before*(1-candidate['reduction_fraction']))
                item={'candidate_id':candidate_id,'contract_id':contract,'removed_components':[candidate['candidate']],'parameter_count_before':before,'parameter_count_after':after,'parameter_equivalent_removed':before-after,'compression_fraction':candidate['reduction_fraction'],'evaluator_quality_score':candidate['metrics'].get('target_f1'),'metrics':candidate['metrics'],'physical_materialization':{'physical_pruning_status':'physically_materialized','materializer':'torchvision_structured_backend','model_architecture':model}}
                add_physical_candidate(store,item,task_identifier='single_target_classification',contract_id=contract,sample_count=group['baseline']['image_count'],provenance={'model_architecture':model,'target_name':target})
                count+=1
    store.close(); from examples.refresh_catalog import refresh; refresh(args.database, args.output); print('stored',count,'database',args.database,'catalog',args.output)
if __name__=='__main__': main()
