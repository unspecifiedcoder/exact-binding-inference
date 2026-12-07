"""Ravi: descriptive post-review diagnostics, never used for model selection."""
import argparse,copy,json,pathlib
import numpy as np
import torch
from exact_bindings import data
from exact_bindings.learning import initial_logits,episode_batch,batched_log_likelihood,probabilities,ObservationGRU
from exact_bindings.experiment import exact_scores,save

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",required=True);args=ap.parse_args();out=pathlib.Path(args.output)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    a=json.loads((out/"evaluation.json").read_text());b=json.loads((out/"neural-controls-evaluation.json").read_text());rows=a["fitted_models"]+b["family_scores"]
    held={s:data.load(out/"data",s) for s in data.SPLITS if s.startswith("held_")};initial=[];bootstrap=[];curvature=[];perturbed=[]
    for seed in [23213,23221,23239]:
        theta=initial_logits(seed)
        for split,episodes in held.items():
            scores=exact_scores("dense_exact",theta,episodes)
            initial.append(dict(seed=seed,split=split,mean_initial_latent_NLL=float(np.mean(scores)),NLL_per_episode=scores))
    pairs=[("owner_exact","dense_exact"),("rb_stratified_4","dense_exact"),("rb_stratified_16","dense_exact"),("dense_exact","gru_family_development_selected")]
    rng=np.random.default_rng(24601)
    for split in held:
        for method,baseline in pairs:
            diffs=[]
            for seed in [23213,23221,23239]:
                left=next(r for r in rows if r["seed"]==seed and r["split"]==split and r["method"]==method)
                right=next(r for r in rows if r["seed"]==seed and r["split"]==split and r["method"]==baseline)
                diffs.append(np.array(left["NLL_per_episode"])-right["NLL_per_episode"])
            per_world=np.mean(diffs,axis=0);draws=per_world[rng.integers(0,64,size=(5000,64))].mean(-1)
            bootstrap.append(dict(split=split,method=method,baseline=baseline,mean_difference=float(per_world.mean()),seed_mean_differences=[float(d.mean()) for d in diffs],
                conditional_world_bootstrap_95_interval=np.quantile(draws,[.025,.975]).tolist(),bootstrap_draws=5000,
                scope="World-clustered paired interval conditional on these3fitted models; does not include population uncertainty over training initializations. The separate3seed differences must also be reported."))
    train=data.load(out/"data","train");x,y=episode_batch(train)
    for seed in [23213,23221,23239]:
        theta=torch.load(out/"checkpoints"/f"{seed}-dense_exact.pt",weights_only=True)["theta"]
        flat=theta.reshape(3,4,2);eta=(flat[:,:3]-flat[:,3:]).detach().requires_grad_()
        def objective(value):
            full=torch.cat([value,torch.zeros((3,1,2),dtype=torch.float64)],dim=1).reshape(3,2,2,2)
            return -batched_log_likelihood(full,x,y).mean()/32
        value=objective(eta);gradient=torch.autograd.grad(value,eta)[0]
        hessian=torch.autograd.functional.hessian(objective,eta).reshape(18,18)
        eigen=torch.linalg.eigvalsh((hessian+hessian.T)*.5)
        table=probabilities(theta)
        curvature.append(dict(seed=seed,training_NLL=float(value.detach()),gauge_fixed_gradient_norm=float(gradient.norm()),
            minimum_Hessian_eigenvalue=float(eigen.min()),maximum_Hessian_eigenvalue=float(eigen.max()),Hessian_eigenvalues=eigen.tolist(),
            role_table_asymmetry_L2=float((table[1]-table[2]).norm()),
            scope="18free logit contrasts remove6softmax shift directions. At a selected development checkpoint, not a certified stationary point; negative curvature is not itself a proof of a saddle/local minimum."))
        for split,episodes in held.items():
            shuffled=copy.deepcopy(episodes);local=np.random.default_rng(data.SPLITS[split]["seed"]+4000)
            for e in shuffled:local.shuffle(e["ids"])
            scores=exact_scores("dense_exact",theta,shuffled)
            original=next(r for r in rows if r["seed"]==seed and r["split"]==split and r["method"]=="dense_exact")
            perturbed.append(dict(seed=seed,split=split,mean_query_shuffled_NLL=float(np.mean(scores)),mean_original_NLL=original["mean_NLL"]))
    result=dict(label="POST-HOC descriptive diagnostics after held-out evaluation; no new training or checkpoint selection",initial_held_likelihoods=initial,paired_world_bootstrap=bootstrap,
        gauge_fixed_curvature=curvature,fitted_query_shuffle=perturbed,
        limits=["WIDE changes sweep fraction from8/32to24/32 as well as capacity/length; not a pureVablation","The sticky initialization shares qualitative structure/polarity with the generating class; not architecture-neutral","Three initializations cannot characterize basin frequency reliably","No pointer/attention neural baseline or training-set-size curve was run","Future confirmatory experiments require fresh held-out worlds"])
    save(out/"posthoc-diagnostics.json",result)
    print(json.dumps(dict(curvature=curvature,initial_held_means={s:float(np.mean([r['mean_initial_latent_NLL'] for r in initial if r['split']==s])) for s in held},bootstrap_comparisons=len(bootstrap))),flush=True)
if __name__=="__main__":main()
