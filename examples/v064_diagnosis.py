"""V0.6.4 surrogate/frontier diagnosis and focused proposal generation."""
import csv, json, math, random
from pathlib import Path
from neuralsieve import ExperimentStore, CandidateConfiguration, configuration_distance, novelty_score
from examples.depth_real.run_v061 import candidate_from_record, candidate_pool

TARGETS = ("correlation_preservation", "ordinal_preservation", "edge_f1", "normalized_error", "gradient_magnitude_correlation")

def fields(candidate):
    values = {"input_width":518.,"input_height":518.,"output_width":518.,"output_height":518.,"output_bits":32.,"gray":0.,"input_quant":0.,"blur":0.,"input_pixels":518.*518.*3.,"output_pixels":518.*518.}
    for t in candidate.input_transforms:
        p=t.parameters
        if t.name=="resize": values.update(input_width=float(p["width"]),input_height=float(p.get("height",p["width"])))
        elif t.name=="grayscale": values["gray"]=1.; values["input_pixels"]=values["input_width"]*values["input_height"]
        elif t.name=="quantize": values["input_quant"]=float(p["bits"])
        elif t.name=="gaussian_blur": values["blur"]=float(p["sigma"])
    for t in candidate.output_transforms:
        p=t.parameters
        if t.name=="spatial_resize_field": values.update(output_width=float(p["width"]),output_height=float(p.get("height",p["width"])))
        elif t.name=="quantize_field": values["output_bits"]=float(p["bits"])
    values["input_pixels"]=values["input_width"]*values["input_height"]*(1 if values["gray"] else 3)
    values["output_pixels"]=values["output_width"]*values["output_height"]
    values["transform_count"]=len(candidate.input_transforms)+len(candidate.output_transforms)
    values["log_input_pixels"]=math.log2(max(values["input_pixels"],1)); values["log_output_pixels"]=math.log2(max(values["output_pixels"],1))
    values["log_output_bits"]=math.log2(max(values["output_bits"],1)); values["combined_bits"]=values["input_pixels"]*32+values["output_pixels"]*values["output_bits"]
    values["resolution_ratio"]=values["input_pixels"]/max(values["output_pixels"],1)
    return values

def vectors(candidates, scheme):
    names=("input_width","input_height","output_width","output_height","output_bits","gray","input_quant","blur")
    derived=names+("input_pixels","output_pixels","log_input_pixels","log_output_pixels","log_output_bits","combined_bits","resolution_ratio","transform_count")
    return [[fields(c)[name] for name in (names if scheme=="raw" else derived)] for c in candidates]

def models():
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.linear_model import Ridge
    from sklearn.dummy import DummyRegressor
    return {"mean":DummyRegressor(strategy="mean"),"ridge":Ridge(alpha=1.0),"knn":KNeighborsRegressor(n_neighbors=8,weights="distance"),"extra_trees":ExtraTreesRegressor(n_estimators=80,min_samples_leaf=2,random_state=7,n_jobs=-1),"random_forest":RandomForestRegressor(n_estimators=80,min_samples_leaf=2,random_state=7,n_jobs=-1),"hist_gradient":HistGradientBoostingRegressor(max_iter=120,random_state=7)}

def fit_predict(model, train_x, train_y, test_x):
    model.fit(train_x,train_y); return [float(x) for x in model.predict(test_x)]

def main():
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    store=ExperimentStore("results/v06_experiments.sqlite3"); rows=store.all(); pairs=[(candidate_from_record(r),r) for r in rows]
    guided=[(c,r) for c,r in pairs if (r.get("metadata") or {}).get("proposal_strategy")=="surrogate"]
    base=[(c,r) for c,r in pairs if (r.get("metadata") or {}).get("proposal_strategy")!="surrogate"]
    rng=random.Random(7); shuffled=list(base); rng.shuffle(shuffled); cut=int(.8*len(shuffled)); train,val=shuffled[:cut],shuffled[cut:]
    report={"database_rows":len(rows),"guided_rows":len(guided),"model_comparison":[],"validation":{},"guided_diagnostics":[]}
    for scheme in ("raw","derived"):
        for model_name,prototype in models().items():
            for target in TARGETS:
                model=type(prototype)(**prototype.get_params()); actual=[r["metrics"][target] for c,r in val]; pred=fit_predict(model,vectors([c for c,r in train],scheme),[r["metrics"][target] for c,r in train],vectors([c for c,r in val],scheme))
                report["model_comparison"].append({"encoding":scheme,"model":model_name,"metric":target,"mae":mean_absolute_error(actual,pred),"rmse":mean_squared_error(actual,pred)**.5,"r2":r2_score(actual,pred) if len(set(actual))>1 else None})
    # Frontier diagnostics: train only on pre-guided rows, then compare every
    # selected point with the uncertainty, novelty, and nearest-neighbour gap.
    for target in TARGETS:
        from sklearn.ensemble import ExtraTreesRegressor
        model=ExtraTreesRegressor(n_estimators=100,random_state=7,min_samples_leaf=2,n_jobs=-1); model.fit(vectors([c for c,r in base],"derived"),[r["metrics"][target] for c,r in base])
        for c,r in guided:
            x=vectors([c],"derived"); prediction=float(model.predict(x)[0]); trees=[float(t.predict(x)[0]) for t in model.estimators_]; distances=[configuration_distance(c,o) for o,_ in base]; nearest=min(distances) if distances else None
            report["guided_diagnostics"].append({"configuration_id":r["configuration_hash"],"metric":target,"predicted":prediction,"measured":r["metrics"][target],"absolute_error":abs(prediction-r["metrics"][target]),"signed_error":prediction-r["metrics"][target],"uncertainty":(sum((x-sum(trees)/len(trees))**2 for x in trees)/len(trees))**.5,"novelty":novelty_score(c,[o for o,_ in base]),"nearest_distance":nearest,"proposal_strategy":"surrogate"})
    out=Path("results"); out.mkdir(exist_ok=True); (out/"v064_surrogate_diagnostics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    with (out/"v064_model_comparison.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=["encoding","model","metric","mae","rmse","r2"]); writer.writeheader(); writer.writerows(report["model_comparison"])
    # Candidate proposals are generated from the legal pool only and are never
    # treated as measured until the normal DAV2 runner evaluates them.
    pool=list(candidate_pool().values()); existing={r["configuration_hash"] for r in rows}; candidates=[c for c in pool if c.canonical_hash() not in existing]
    scoring_model=ExtraTreesRegressor(n_estimators=100,random_state=7,min_samples_leaf=2,n_jobs=-1)
    scoring_model.fit(vectors([c for c,r in base],"derived"),[r["metrics"]["edge_f1"] for c,r in base])
    scored=[]
    for c in candidates:
        x=vectors([c],"derived"); pred=float(scoring_model.predict(x)[0]); trees=[float(t.predict(x)[0]) for t in scoring_model.estimators_]; unc=(sum((v-sum(trees)/len(trees))**2 for v in trees)/len(trees))**.5
        scored.append((unc+0.2*novelty_score(c,[o for o,_ in base])-0.1*pred,c))
    scored.sort(reverse=True,key=lambda item:item[0]); selected=[]
    for _,c in scored:
        if all(configuration_distance(c,old)>=1.0 for old in selected): selected.append(c)
        if len(selected)>=35: break
    (out/"v064_targeted_candidates.json").write_text(json.dumps([c.to_dict() for c in selected],indent=2),encoding="utf-8")
    print("rows",len(rows),"guided",len(guided),"models",len(report["model_comparison"]),"targeted",len(selected))
    for target in TARGETS:
        values=[x["absolute_error"] for x in report["guided_diagnostics"] if x["metric"]==target]; print(target,"guided_mae",sum(values)/len(values))
    store.close()

if __name__=="__main__": main()
