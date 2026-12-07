"""Ravi: evaluate preregistered neural controls; choose family by development only."""
import argparse,json,pathlib
import numpy as np
import torch
from exact_bindings import data
from exact_bindings.learning import ObservationGRU
from exact_bindings.experiment import exact_scores,save

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",required=True);args=ap.parse_args();out=pathlib.Path(args.output)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    primary=json.loads((out/"training-summary.json").read_text());controls=json.loads((out/"neural-controls-training.json").read_text())
    registration=json.loads((out/"neural-controls-registration.json").read_text());start=json.loads((out/"held-evaluation-start.json").read_text())
    assert registration["unix_time"]<start["unix_time"] and len(controls)==6
    held={s:data.load(out/"data",s) for s in data.SPLITS if s.startswith("held_")};rows=[];choices=[]
    for row in controls:
        model=ObservationGRU(row["configuration"]["hidden"]);model.load_state_dict(torch.load(row["checkpoint"],weights_only=True))
        for split,episodes in held.items():
            scores=exact_scores("gru32",model,episodes)
            rows.append(dict(method=row["method"],seed=row["seed"],split=split,NLL_per_episode=scores,mean_NLL=float(np.mean(scores))))
    initial=json.loads((out/"evaluation.json").read_text())["fitted_models"]
    selected=[]
    for seed in [23213,23221,23239]:
        candidates=[r for r in primary if r["seed"]==seed and r["method"]=="gru32"]+[r for r in controls if r["seed"]==seed]
        chosen=min(candidates,key=lambda r:r["best_development_NLL"])
        choices.append(dict(seed=seed,chosen=chosen["method"],development_NLL=chosen["best_development_NLL"],family_training_budget_seconds=90))
        for row in initial+rows:
            if row["method"]==chosen["method"] and row["seed"]==seed:
                selected.append(dict(row,method="gru_family_development_selected",source_configuration=chosen["method"]))
    save(out/"neural-controls-evaluation.json",dict(fitted_models=rows,family_selection=choices,family_scores=selected,
        interpretation="Family choice uses development scores only;90active seconds total search per seed vs30 per latent estimator. Family rows reuse already-trained checkpoints."))
    print(json.dumps(dict(neural_control_models=6,choices=choices)),flush=True)
if __name__=="__main__":main()
