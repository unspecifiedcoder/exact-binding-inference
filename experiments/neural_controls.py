"""Ravi: development-registered stronger GRU controls; no held-out reads."""
import argparse,json,pathlib,time,copy
import numpy as np
import torch
from exact_bindings import data
from exact_bindings.learning import ObservationGRU
from exact_bindings.experiment import exact_scores,save

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--protocol",required=True);ap.add_argument("--output",required=True);args=ap.parse_args()
    p=json.loads(pathlib.Path(args.protocol).read_text());out=pathlib.Path(args.output)
    if (out/"held-evaluation-start.json").exists():raise RuntimeError("held-out evaluation already began; new controls require a fresh held-out protocol")
    save(out/"registered-neural-control-protocol.json",p)
    save(out/"neural-controls-registration.json",dict(unix_time=time.time(),held_out_evaluation_started=False))
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    train=data.load(out/"data","train");dev=data.load(out/"data","development");rows=[]
    for seed in p["training_seeds"]:
        for config in p["configurations"]:
            tick=time.perf_counter();torch.manual_seed(seed);model=ObservationGRU(config["hidden"])
            opt=torch.optim.Adam(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
            active=time.perf_counter()-tick;steps=0;chooser=np.random.default_rng(seed+1000);best=float("inf");best_state=None;best_step=0;trace=[];threshold=0
            def check():
                nonlocal best,best_state,best_step
                score=float(np.mean(exact_scores("gru32",model,dev)))
                if score<best:best=score;best_state=copy.deepcopy(model.state_dict());best_step=steps
                trace.append(dict(steps=steps,active_seconds=active,development_NLL=score))
                print(json.dumps(dict(method=config["name"],seed=seed,**trace[-1])),flush=True)
            check();thresholds=p["checkpoint_seconds"][1:]
            while active<p["active_training_seconds_per_configuration_seed"]:
                tick=time.perf_counter();idx=chooser.integers(0,len(train),p["batch_size"]);batch=[train[int(i)] for i in idx]
                opt.zero_grad(set_to_none=True);loss=-model.log_likelihood(batch).mean()/32;loss.backward()
                if not bool(torch.isfinite(loss)) or any(not bool(torch.isfinite(v.grad).all()) for v in model.parameters()):raise ArithmeticError("nonfinite neural-control update")
                opt.step();active+=time.perf_counter()-tick;steps+=1
                if threshold<len(thresholds) and active>=thresholds[threshold]:
                    check()
                    while threshold<len(thresholds) and active>=thresholds[threshold]:threshold+=1
            if trace[-1]["steps"]!=steps:check()
            target=out/"checkpoints"/f"{seed}-{config['name']}.pt";torch.save(best_state,target)
            row=dict(method=config["name"],seed=seed,configuration=config,optimizer_steps=steps,active_training_seconds=active,best_development_NLL=best,best_step=best_step,trace=trace,checkpoint=str(target),parameter_count=sum(v.numel() for v in model.parameters()))
            rows.append(row);save(out/"neural-controls-training.json",rows)
    print(json.dumps(dict(done=True,neural_control_jobs=len(rows))),flush=True)
if __name__=="__main__":main()
