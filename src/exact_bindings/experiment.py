"""Reproducible laptop learning gate. Named author: Ravi. Local files only."""
import argparse
import copy
import hashlib
import json
import pathlib
import platform
import resource
import time
import numpy as np
import torch
from . import data
from .learning import (initial_logits, teacher_tables, ObservationGRU, episode_batch,
                       batched_log_likelihood, owner_log_likelihood)


def save(path, value):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def likelihood(method, model, episodes, generator):
    if method == "gru32":
        return model.log_likelihood(episodes)
    if method == "owner_exact":
        return torch.stack([owner_log_likelihood(model, e) for e in episodes])
    x, y = episode_batch(episodes)
    n = int(method.rsplit("_", 1)[-1]) if method.startswith("rb_") else None
    return batched_log_likelihood(model, x, y, particles=n, generator=generator)


@torch.no_grad()
def exact_scores(method, model, episodes, batch_size=8):
    values = []
    for start in range(0, len(episodes), batch_size):
        batch = episodes[start:start + batch_size]
        if method == "gru32":
            lp = model.log_likelihood(batch)
        else:
            x, y = episode_batch(batch)
            lp = batched_log_likelihood(model, x, y)
        values.extend((-lp / len(batch[0]["y"])).tolist())
    return values


def make_model(method, seed, protocol):
    torch.manual_seed(seed)
    if method == "gru32":
        return ObservationGRU(protocol["gru_hidden"])
    return torch.nn.Parameter(initial_logits(seed))


def snapshot(method, model):
    return copy.deepcopy(model.state_dict()) if method == "gru32" else {"theta": model.detach().clone()}


def restore(method, checkpoint, seed, protocol):
    model = make_model(method, seed, protocol)
    if method == "gru32":
        model.load_state_dict(checkpoint)
    else:
        with torch.no_grad():
            model.copy_(checkpoint["theta"])
    return model


def train_one(method, seed, protocol, train, development, output):
    start = time.perf_counter()
    model = make_model(method, seed, protocol)
    params = list(model.parameters()) if method == "gru32" else [model]
    lr = protocol["gru_learning_rate"] if method == "gru32" else protocol["latent_learning_rate"]
    optimizer = torch.optim.Adam(params, lr=lr)
    chooser = np.random.default_rng(seed + 1000)
    generator = torch.Generator().manual_seed(seed + 2000)
    active = time.perf_counter() - start
    wall_start = start
    trace, best, best_checkpoint, best_step = [], float("inf"), None, 0
    steps, next_checkpoint, failure = 0, 0, None
    budget = protocol["active_training_seconds_per_method_seed"]
    def checkpoint():
        nonlocal best, best_checkpoint, best_step
        score = float(np.mean(exact_scores(method, model, development)))
        if not np.isfinite(score):
            raise ArithmeticError("nonfinite development likelihood")
        if score < best:
            best, best_checkpoint, best_step = score, snapshot(method, model), steps
        row = dict(steps=steps, active_seconds=active, development_NLL=score)
        trace.append(row)
        print(json.dumps(dict(event="checkpoint", method=method, seed=seed, **row)), flush=True)
    checkpoint()
    thresholds = protocol["checkpoint_seconds"][1:]
    try:
        while active < budget:
            tick = time.perf_counter()
            indices = chooser.integers(0, len(train), protocol["batch_size"])
            batch = [train[int(i)] for i in indices]
            optimizer.zero_grad(set_to_none=True)
            loss = -likelihood(method, model, batch, generator).mean() / len(batch[0]["y"])
            if not bool(torch.isfinite(loss)):
                raise ArithmeticError("nonfinite training loss")
            loss.backward()
            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in params):
                raise ArithmeticError("missing/nonfinite training gradient")
            optimizer.step()
            active += time.perf_counter() - tick
            steps += 1
            if next_checkpoint < len(thresholds) and active >= thresholds[next_checkpoint]:
                checkpoint()
                while next_checkpoint < len(thresholds) and active >= thresholds[next_checkpoint]:
                    next_checkpoint += 1
        if trace[-1]["steps"] != steps:
            checkpoint()
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
    assert best_checkpoint is not None
    path = output / "checkpoints" / f"{seed}-{method}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(best_checkpoint, path)
    row = dict(method=method, seed=seed, status="failed" if failure else "completed", failure=failure,
               optimizer_steps=steps, active_training_seconds=active, wall_seconds=time.perf_counter()-wall_start,
               budget_overshoot_seconds=max(0., active-budget), best_step=best_step,
               best_development_NLL=best, parameter_count=sum(p.numel() for p in params),
               trace=trace, checkpoint=str(path), learning_rate=lr, batch_size=protocol["batch_size"])
    save(output / "training" / f"{seed}-{method}.json", row)
    return row


def bigram_fit(episodes):
    counts = np.ones((3, 2), dtype=float)  # Laplace; state2 means start of episode
    for e in episodes:
        previous = 2
        for y in e["y"]:
            counts[previous, y] += 1
            previous = y
    return counts / counts.sum(-1, keepdims=True)


def bigram_scores(table, episodes):
    scores = []
    for e in episodes:
        previous, loss = 2, 0.
        for y in e["y"]:
            loss -= np.log(table[previous, y])
            previous = y
        scores.append(loss / len(e["y"]))
    return scores


def evaluate(protocol, training_rows, destination):
    # This is the first routine that reads held-out episode input files.
    timestamp = time.time()
    save(destination / "held-evaluation-start.json", dict(unix_time=timestamp,
        all_training_jobs_completed=len(training_rows), expected_jobs=len(protocol["methods"])*len(protocol["training_seeds"])))
    assert len(training_rows) == len(protocol["methods"])*len(protocol["training_seeds"])
    held = {s:data.load(destination/"data",s) for s in data.SPLITS if s.startswith("held_")}
    train = data.load(destination/"data", "train")
    bigram = bigram_fit(train)
    teacher = torch.tensor(np.log(teacher_tables()), dtype=torch.float64)
    references, fits = {}, []
    for split, episodes in held.items():
        shuffled = copy.deepcopy(episodes)
        rng = np.random.default_rng(data.SPLITS[split]["seed"] + 4000)
        for e in shuffled:
            rng.shuffle(e["ids"])
        references[split] = dict(teacher_NLL=exact_scores("dense_exact",teacher,episodes),
            teacher_query_shuffled_NLL=exact_scores("dense_exact",teacher,shuffled),
            bigram_NLL=bigram_scores(bigram,episodes),episodes=len(episodes),observations_per_episode=len(episodes[0]["y"]))
    for row in training_rows:
        method, seed = row["method"], row["seed"]
        checkpoint = torch.load(row["checkpoint"], weights_only=True)
        model = restore(method, checkpoint, seed, protocol)
        for split, episodes in held.items():
            scores = exact_scores(method, model, episodes)
            fits.append(dict(method=method,seed=seed,split=split,NLL_per_episode=scores,mean_NLL=float(np.mean(scores)),
                training_status=row["status"],score_basis="native autoregressive" if method=="gru32" else "common exact likelihood of fitted model; not sampled estimate"))
    result = dict(references=references,fitted_models=fits,selection="Development only; no held-out checkpoint selection",unix_evaluation_start=timestamp)
    save(destination/"evaluation.json", result)
    return result


def diagnostics(protocol, destination, evaluation):
    development = data.load(destination/"data", "development")
    batch = development[:8]
    x,y = episode_batch(batch)
    theta = initial_logits(protocol["development_seed"]).requires_grad_()
    exact = batched_log_likelihood(theta,x,y).mean()/len(batch[0]["y"])
    exact_grad = torch.autograd.grad(exact, theta)[0]
    rows = []
    for count in [4,16]:
        gradients, losses = [], []
        for i in range(40):
            sample = batched_log_likelihood(theta,x,y,particles=count,generator=torch.Generator().manual_seed(24000+i)).mean()/len(batch[0]["y"])
            gradients.append(torch.autograd.grad(sample,theta)[0]);losses.append(float(sample.detach()))
        gs = torch.stack(gradients)
        rows.append(dict(particles=count,draws=40,mean_squared_gradient_variation=float(((gs-gs.mean(0))**2).mean()),
            mean_gradient_L2_error=float((gs.mean(0)-exact_grad).norm()),mean_sampled_NLL=-float(np.mean(losses)),exact_NLL=-float(exact.detach())))
    # Native sampled inference on wider held-out worlds; repetitions are not
    # independent training runs and are reported separately.
    wider=data.load(destination/"data","held_wide")[:16]
    theta=torch.tensor(np.log(teacher_tables()),dtype=torch.float64)
    xw,yw=episode_batch(wider)
    exact_wide=batched_log_likelihood(theta,xw,yw).detach()
    inference=[]
    for count in [4,16]:
        for rep in range(20):
            tick=time.perf_counter()
            with torch.no_grad():sample=batched_log_likelihood(theta,xw,yw,particles=count,generator=torch.Generator().manual_seed(24100+rep))
            inference.append(dict(particles=count,repetition=rep,seconds=time.perf_counter()-tick,
                NLL_per_episode=(-sample/96).tolist(),exact_NLL_per_episode=(-exact_wide/96).tolist()))
    native=[]
    for method in protocol["methods"]:
        seed=protocol["training_seeds"][0]
        checkpoint=torch.load(destination/"checkpoints"/f"{seed}-{method}.pt",weights_only=True)
        model=restore(method,checkpoint,seed,protocol)
        episodes=data.load(destination/"data","held_same")[:8]
        generator=torch.Generator().manual_seed(24201)
        with torch.no_grad():
            tick=time.perf_counter();lp=likelihood(method,model,episodes,generator);elapsed=time.perf_counter()-tick
        native.append(dict(method=method,seed=seed,episodes=8,observations=256,seconds=elapsed,mean_native_NLL=float((-lp/32).mean())))
    result=dict(fixed_checkpoint_gradient_diagnostics=rows,teacher_wide_sampled_inference=inference,native_inference_latency=native,
        limits="Fixed-prior stratified IS, no resampling; log-loss gradients are generally biased for exact NLL. Native latency is one8-episode CPU run, no throughput claim.")
    save(destination/"diagnostics.json",result)
    return result


def develop(protocol, destination):
    manifest=data.generate(destination/"data")
    train=data.load(destination/"data","train")
    development=data.load(destination/"data","development")
    rows=[]
    for method in protocol["methods"]:
        model=make_model(method,protocol["development_seed"],protocol)
        params=list(model.parameters()) if method=="gru32" else [model]
        times=[]
        for repeat in range(3):
            for p in params:p.grad=None
            tick=time.perf_counter()
            loss=-likelihood(method,model,train[:8],torch.Generator().manual_seed(24300+repeat)).mean()/32
            loss.backward();times.append(time.perf_counter()-tick)
        rows.append(dict(method=method,median_forward_backward_seconds=float(np.median(times)),initial_development_NLL=float(np.mean(exact_scores(method,model,development))),parameters=sum(p.numel() for p in params)))
    teacher=torch.tensor(np.log(teacher_tables()),dtype=torch.float64)
    report=dict(dataset_manifest=manifest,methods=rows,teacher_development_NLL=float(np.mean(exact_scores("dense_exact",teacher,development))),
        bigram_development_NLL=float(np.mean(bigram_scores(bigram_fit(train),development))),scope="Development only; no held-out episodes loaded")
    save(destination/"development.json",report);print(json.dumps(report),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["develop","train","evaluate"])
    parser.add_argument("--protocol",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    protocol=json.loads(pathlib.Path(args.protocol).read_text())
    torch.set_num_threads(protocol["cpu_threads"])
    torch.set_num_interop_threads(1)
    output=pathlib.Path(args.output);output.mkdir(parents=True,exist_ok=True)
    if args.mode=="develop":
        develop(protocol,output);return
    if args.mode=="train":
        # One sealed copy: subsequent source/config changes cannot silently
        # alter the run. Held-out files are generated but never loaded here.
        save(output/"registered-protocol.json",protocol)
        source_files = sorted(pathlib.Path(__file__).parent.glob("*.py"))
        save(output/"source-manifest.json",dict(registration_unix_time=time.time(),files=[
            dict(name=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in source_files]))
        if not (output/"data/manifest.json").exists():data.generate(output/"data")
        train=data.load(output/"data","train");dev=data.load(output/"data","development")
        jobs=[]
        for seed in protocol["training_seeds"]:
            order=protocol["methods"].copy()
            np.random.default_rng(seed).shuffle(order)
            for method in order:
                row=train_one(method,seed,protocol,train,dev,output);jobs.append(row)
                save(output/"training-summary.json",jobs)
        save(output/"environment.json",dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
            cpu_threads=torch.get_num_threads(),peak_process_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            locality="WSL CPU only",source_protocol_sha256=hashlib.sha256(pathlib.Path(args.protocol).read_bytes()).hexdigest()))
        print(json.dumps(dict(training_complete=True,jobs=len(jobs),failures=[r for r in jobs if r["status"]!="completed"])),flush=True)
        return
    registered=json.loads((output/"registered-protocol.json").read_text())
    if registered!=protocol:raise ValueError("protocol changed after registration")
    jobs=json.loads((output/"training-summary.json").read_text())
    result=evaluate(protocol,jobs,output)
    diagnostics(protocol,output,result)
    print(json.dumps(dict(evaluation_complete=True,trained_models=len(jobs),held_out_regimes=3)),flush=True)


if __name__=="__main__":main()
