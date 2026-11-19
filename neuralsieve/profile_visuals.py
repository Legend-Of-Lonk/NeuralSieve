import base64, json
from pathlib import Path

def generate_profile_visuals(profile, output):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    output=Path(output); figures=output/"figures"; figures.mkdir(parents=True,exist_ok=True)
    components=profile.parameters["components"]; labels=[c["component_id"].replace("pretrained.blocks.","B").replace("depth_head.scratch.","D:") for c in components]; params=[c.get("parameter_count_estimate") or 0 for c in components]
    def save(fig,name):
        fig.tight_layout(); fig.savefig(figures/(name+".png"),dpi=160); fig.savefig(figures/(name+".svg")); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,6)); ax.barh(labels,params); ax.set_title("Parameters by profiled component"); ax.set_xlabel("Parameters"); save(fig,"parameter_distribution")
    # Architecture overview is intentionally a major-stage graph, not every op.
    fig,ax=plt.subplots(figsize=(14,3)); stages=["Input","Patch embedding"]+[f"Block {i}" for i in range(profile.architecture.get("transformer_block_count",0))]+["Refinement 1","Refinement 2","Refinement 3","Refinement 4","Depth output"]; ax.plot(range(len(stages)),[0]*len(stages),"o-",lw=2); ax.set_xticks(range(len(stages)),stages,rotation=45,ha="right"); ax.set_yticks([]); ax.set_title("DAV2 major-stage architecture overview"); save(fig,"architecture_overview")
    rows=profile.component_importance["rows"]; contracts=sorted({r["contract"] for r in rows}); metrics=["correlation_preservation_delta","ordinal_preservation_delta","edge_f1_delta","gradient_magnitude_correlation_delta","normalized_error_delta"]
    for contract in contracts:
        data=[next((r for r in rows if r["contract"]==contract and r["component_id"]==c["component_id"]),{}) for c in components]; matrix=np.array([[r.get(m,0) for m in metrics] for r in data]); fig,ax=plt.subplots(figsize=(10,7)); im=ax.imshow(matrix,aspect="auto",cmap="magma"); ax.set_xticks(range(len(metrics)),["corr","ordinal","edge F1","gradient","NMAE"]); ax.set_yticks(range(len(labels)),labels); ax.set_title(f"Measured component degradation — {contract}"); fig.colorbar(im,ax=ax,label="degradation"); save(fig,"capability_heatmap_"+contract.replace("_contract",""))
    for metric,title in (("correlation_preservation_delta","Correlation sensitivity"),("ordinal_preservation_delta","Ordinal sensitivity"),("edge_f1_delta","Edge-F1 sensitivity"),("gradient_magnitude_correlation_delta","Gradient sensitivity"),("normalized_error_delta","Normalized-error change")):
        fig,ax=plt.subplots(figsize=(11,6)); vals=[]
        for c in components:
            xs=[r.get(metric,0) for r in rows if r["component_id"]==c["component_id"]]; vals.append(sum(xs)/len(xs) if xs else 0)
        ax.barh(labels,vals); ax.set_title(title+" by component"); ax.set_xlabel("Measured degradation / change"); save(fig,"component_"+metric.replace("_delta",""))
    fig,ax=plt.subplots(figsize=(10,6));
    for contract in contracts:
        vals=[next((r.get("correlation_preservation_delta",0) for r in rows if r["contract"]==contract and r["component_id"]==c["component_id"]),0) for c in components]; ax.plot(range(len(labels)),vals,"o-",label=contract.replace("_contract",""))
    ax.set_xticks(range(len(labels)),labels,rotation=60,ha="right"); ax.set_ylabel("Correlation degradation"); ax.set_title("Task-contract sensitivity"); ax.legend(); save(fig,"contract_sensitivity")
    for metric,name in (("correlation_preservation_delta","parameter_vs_correlation_impact"),("edge_f1_delta","parameter_vs_edge_impact"),("ordinal_preservation_delta","parameter_vs_ordinal_impact")):
        vals=[sum([r.get(metric,0) for r in rows if r["component_id"]==c["component_id"]])/max(len([r for r in rows if r["component_id"]==c["component_id"]]),1) for c in components]; fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(params,vals); 
        for x,y,l in zip(params,vals,labels): ax.annotate(l,(x,y),fontsize=7)
        ax.set_xlabel("Parameters associated with component"); ax.set_ylabel("Measured impact"); ax.set_title(name); save(fig,name)
    fig,ax=plt.subplots(figsize=(10,5)); runtimes=[sum([r.get("runtime_seconds") or 0 for r in rows if r["component_id"]==c["component_id"]])/max(len([r for r in rows if r["component_id"]==c["component_id"]]),1) for c in components]; ax.bar(labels,runtimes); ax.set_ylabel("Seconds"); ax.set_title("Runtime by ablated component"); ax.tick_params(axis="x",rotation=65); save(fig,"runtime_by_component")
    fig,ax=plt.subplots(figsize=(7,5)); enc=sum(c["parameter_count_estimate"] for c in components if c["component_type"]!="decoder_group"); dec=sum(c["parameter_count_estimate"] for c in components if c["component_type"]=="decoder_group"); ax.bar(["Encoder/backbone","Decoder/refinement"],[enc,dec]); ax.set_ylabel("Profiled associated parameters"); ax.set_title("Encoder versus decoder parameter share"); save(fig,"encoder_decoder_comparison")
    html=["<html><head><title>NeuralSieve Model Profile</title></head><body><h1>NeuralSieve Model Profile</h1>","<p>Evidence is labeled in model_profile.json. Current ablation evidence is single-component and one-sample.</p>"]
    for p in sorted(figures.glob("*.svg")): html.append(f"<h2>{p.stem}</h2><img src='figures/{p.name}' style='max-width:100%'>")
    html.append("</body></html>"); (output/"index.html").write_text("\n".join(html),encoding="utf-8")
