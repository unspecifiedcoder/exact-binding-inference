"""Ravi: reproduce a clock-selected primary checkpoint by its recorded step count."""
import argparse,json,pathlib
import numpy as np
import torch
from exact_bindings import data
from exact_bindings.experiment import make_model,likelihood,snapshot

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run",required=True);ap.add_argument("--method",required=True);ap.add_argument("--seed",type=int,required=True);args=ap.parse_args()
    run=pathlib.Path(args.run);p=json.loads((run/"registered-protocol.json").read_text())
    row=json.loads((run/"training"/f"{args.seed}-{args.method}.json").read_text())
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model=make_model(args.method,args.seed,p);params=list(model.parameters()) if args.method=="gru32" else [model]
    opt=torch.optim.Adam(params,lr=row["learning_rate"]);chooser=np.random.default_rng(args.seed+1000);generator=torch.Generator().manual_seed(args.seed+2000)
    train=data.load(run/"data","train")
    for _ in range(row["best_step"]):
        indices=chooser.integers(0,len(train),p["batch_size"]);batch=[train[int(i)] for i in indices]
        opt.zero_grad(set_to_none=True);loss=-likelihood(args.method,model,batch,generator).mean()/len(batch[0]["y"]);loss.backward();opt.step()
    actual=snapshot(args.method,model);expected=torch.load(row["checkpoint"],weights_only=True)
    error=max(float((actual[k]-expected[k]).abs().max()) for k in expected)
    assert error<1e-9,error
    result=dict(method=args.method,seed=args.seed,replayed_updates=row["best_step"],max_checkpoint_difference=error)
    (run/f"replay-{args.seed}-{args.method}.json").write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=="__main__":main()
