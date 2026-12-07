"""Ravi: matched-update exactness control and fitted-model gradient diagnostics."""
import argparse,json,pathlib,time
import numpy as np
import torch
from exact_bindings import data
from exact_bindings.learning import initial_logits,episode_batch,batched_log_likelihood
from exact_bindings.experiment import save

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",required=True);args=ap.parse_args();out=pathlib.Path(args.output)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    train=data.load(out/"data","train");dev=data.load(out/"data","development");seed=23213
    exact=torch.nn.Parameter(initial_logits(seed));sample=torch.nn.Parameter(initial_logits(seed))
    oe=torch.optim.Adam([exact],lr=.03);os=torch.optim.Adam([sample],lr=.03)
    chooser=np.random.default_rng(seed+1000);generator=torch.Generator().manual_seed(seed+2000);maximum=0.;trace=[]
    for step in range(100):
        idx=chooser.integers(0,len(train),8);x,y=episode_batch([train[int(i)] for i in idx])
        oe.zero_grad(set_to_none=True);os.zero_grad(set_to_none=True)
        le=-batched_log_likelihood(exact,x,y).mean()/32
        ls=-batched_log_likelihood(sample,x,y,particles=16,generator=generator).mean()/32
        le.backward();ls.backward();ge=float((exact.grad-sample.grad).abs().max());maximum=max(maximum,ge)
        oe.step();os.step();pe=float((exact.detach()-sample.detach()).abs().max())
        assert ge<1e-9 and pe<1e-8,(step,ge,pe)
        trace.append(dict(step=step+1,gradient_max_error=ge,parameter_max_error=pe))
    diagnostics=[];x,y=episode_batch(dev[:8])
    for seed in [23213,23221,23239]:
        checkpoint=torch.load(out/"checkpoints"/f"{seed}-dense_exact.pt",weights_only=True)
        theta=checkpoint["theta"].requires_grad_();full=batched_log_likelihood(theta,x,y).mean()/32;target=torch.autograd.grad(full,theta)[0]
        for n in [4,16]:
            gradients=[];objectives=[]
            for rep in range(40):
                lp=batched_log_likelihood(theta,x,y,particles=n,generator=torch.Generator().manual_seed(24500+rep)).mean()/32
                gradients.append(torch.autograd.grad(lp,theta)[0]);objectives.append(float(lp.detach()))
            grads=torch.stack(gradients);mean=grads.mean(0)
            diagnostics.append(dict(seed=seed,particles=n,draws=40,exact_NLL=-float(full.detach()),mean_sampled_NLL=-float(np.mean(objectives)),mean_squared_gradient_variation=float(((grads-mean)**2).mean()),mean_gradient_L2_error=float((mean-target).norm())))
    save(out/"optimizer-control.json",dict(matched_update_steps=100,maximum_gradient_discrepancy=maximum,trace=trace,fitted_gradient_diagnostics=diagnostics,
        interpretation="N16 enumerates the V8 first-role prior exactly. Clock-limited fitted-model differences can arise from update counts/checkpoint selection, not a different mathematical inference objective. N4 log-loss is a different stochastic objective."))
    print(json.dumps(dict(matched_updates=100,max_gradient_discrepancy=maximum,diagnostic_rows=len(diagnostics))),flush=True)
if __name__=="__main__":main()
