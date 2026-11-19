"""Export the measured V0.6 response surface and measured-only contracts."""
import csv, json
from pathlib import Path
from neuralsieve import ExperimentStore, evaluate_profile

PROFILES = {
    "relaxed": {"correlation_preservation":{"mean_min":.90},"edge_f1":{"mean_min":.50},"ordinal_preservation":{"mean_min":.90},"normalized_error":{"mean_max":.25}},
    "strict": {"correlation_preservation":{"mean_min":.98},"edge_f1":{"mean_min":.90},"ordinal_preservation":{"mean_min":.98},"normalized_error":{"mean_max":.10}},
    "near_exact": {"correlation_preservation":{"mean_min":.995},"edge_f1":{"mean_min":.97},"ordinal_preservation":{"mean_min":.995},"normalized_error":{"mean_max":.02}},
}

def main():
    store = ExperimentStore("results/v06_experiments.sqlite3"); rows = store.all(); out = Path("results"); out.mkdir(exist_ok=True)
    columns = ["configuration_id","proposal_strategy","correlation","ordinal","edge_f1","normalized_error","gradient_correlation","input_bits_per_sample","output_bits_per_sample","combined_bits_per_sample","runtime","relaxed_pass","strict_pass","near_exact_pass"]
    with (out / "v06_response_surface.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        for row in rows:
            metadata = row.get("metadata") or {}; costs = row.get("normalized_costs") or row.get("normalized_cost_record") or {}; metrics = row.get("metrics") or {}
            writer.writerow({"configuration_id":row["configuration_hash"],"proposal_strategy":metadata.get("proposal_strategy","unknown"),"correlation":metrics.get("correlation_preservation"),"ordinal":metrics.get("ordinal_preservation"),"edge_f1":metrics.get("edge_f1"),"normalized_error":metrics.get("normalized_error"),"gradient_correlation":metrics.get("gradient_magnitude_correlation"),"input_bits_per_sample":costs.get("input_bits_per_sample"),"output_bits_per_sample":costs.get("output_bits_per_sample"),"combined_bits_per_sample":costs.get("combined_bits_per_sample"),"runtime":row.get("runtime_seconds"),**{f"{name}_pass":evaluate_profile(row, profile)["passed"] for name,profile in PROFILES.items()}})
    contracts = {}
    for name, profile in PROFILES.items():
        valid = [row for row in rows if evaluate_profile(row, profile)["passed"]]
        if valid:
            contracts[name + "_contract"] = {"configuration":valid[0]["configuration"],"configuration_hash":valid[0]["configuration_hash"],"metrics":valid[0]["metrics"],"costs":valid[0].get("normalized_costs") or valid[0].get("normalized_cost_record"),"requirements":profile}
    # Descriptive operating points are selected only from actual measurements.
    ordered = sorted(rows, key=lambda row:(row.get("normalized_costs") or {}).get("combined_bits_per_sample") or float("inf"))
    for name, index in (("aggressive",0),("extreme",min(1,len(ordered)-1)),("balanced",len(ordered)//2),("high_fidelity",len(ordered)-1)):
        if ordered: contracts[name + "_contract"]={"configuration":ordered[index]["configuration"],"configuration_hash":ordered[index]["configuration_hash"],"metrics":ordered[index]["metrics"],"costs":ordered[index].get("normalized_costs") or ordered[index].get("normalized_cost_record"),"measured":True}
    (out / "v06_measured_contracts.json").write_text(json.dumps(contracts, indent=2, sort_keys=True), encoding="utf-8")
    print("exported", len(rows), "rows to", out / "v06_response_surface.csv")
    print("contracts", ", ".join(sorted(contracts)))
    store.close()

if __name__ == "__main__": main()
