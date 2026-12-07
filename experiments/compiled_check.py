"""Ravi: all-prefix compiled conformance and preregistered CPU comparisons.

Existing fixture provenance is in the December7 evidence bundle. Raw JODIE
identifier streams are not redistributed. No compilation occurs in this driver.
"""
import argparse,json,pathlib,struct,subprocess,time,importlib.util,hashlib
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--binary",required=True);ap.add_argument("--fixtures",required=True);ap.add_argument("--output",required=True);args=ap.parse_args()
    source=pathlib.Path(__file__).parents[1]
    sp=importlib.util.spec_from_file_location("oracle",source/"tests/test_inference.py");ref=importlib.util.module_from_spec(sp);sp.loader.exec_module(ref)
    out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=True);fixtures=pathlib.Path(args.fixtures)
    P=dict(author="Ravi",seeds=[21901,21913,21921,21939],worlds_per_seed=4,trace_methods=["stream_owner","stream_explicit","time_owner","flat_lazy"],
        timing_methods=["stream_owner","time_owner","flat_lazy"],repeats=3,timeout_seconds=180,
        cases=["future-live-22013-256-16384","future-live-22013-1024-65536","time-21913-128-2048-128"]+[f"{d}-held-window-{i}" for d in ["wikipedia","mooc"] for i in range(3)],
        scope="Fixed previously used cases, including high-rank loss control and all6short public windows. Synthetic weights, real identifier order only. No trained-model throughput or joint-reset encoding.",
        timing="Single C++20 binary, one thread, allocation/forward/every-prefix readout/destruction included. Parsing excluded equally; RSS includes input fixtures.",
        correctness="Compare EVERY prefix to independent configuration DP, including rare2^-60 case. No aggregate-fingerprint-only correctness gate.")
    (out/"protocol.json").write_text(json.dumps(P,indent=2));start=time.perf_counter();checks=[];runs=[]
    def invoke(method,path,trace=False):
        cmd=[args.binary,method,str(path)]+(["--trace"] if trace else [])
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=P["timeout_seconds"])
        if p.returncode:raise RuntimeError(p.stderr)
        return [json.loads(line) for line in p.stdout.splitlines()]
    for seed in P["seeds"]:
        for world in range(4):
            path=fixtures/f"check-{seed}-{world}.bin";raw=path.read_bytes();magic,m,V,T=struct.unpack_from("<4sIII",raw);assert magic==b"BND1" and m==2
            ids=np.frombuffer(raw,dtype="<u4",count=T,offset=16)
            arrays=np.frombuffer(raw,dtype="<f8",offset=16+4*T).reshape(T,17,m,m)
            op=ref.NumpyAlgebra();state={(None,None):np.array([1.,0.])};expected=[]
            for x,a in zip(ids,arrays):state=ref.reference_step(state,int(x),dict(zip(ref.KEYS,a)),op,m);expected.append(np.concatenate(ref.phase_totals(state,op,m)))
            for method in P["trace_methods"]:
                records=invoke(method,path,True);trace=records[:-1];assert len(trace)==T
                actual=np.array([r["totals"] for r in trace]);np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=1e-300)
                checks.append(dict(seed=seed,world=world,method=method,prefixes=T,all_prefixes_match=True))
        print(json.dumps(dict(oracle_seed=seed,passed=True)),flush=True)
    for label in P["cases"]:
        rng=np.random.default_rng(24413);local=[];path=fixtures/(label+".bin")
        for repetition in range(P["repeats"]):
            order=P["timing_methods"].copy();rng.shuffle(order)
            for method in order:
                row=invoke(method,path)[-1];row.update(label=label,repetition=repetition);runs.append(row);local.append(row)
                (out/"results.json").write_text(json.dumps(dict(protocol=P,checks=checks,runs=runs,elapsed_seconds=time.perf_counter()-start),indent=2))
                print(json.dumps({k:row[k] for k in ["label","method","repetition","seconds","post_exec_peak_RSS_KiB"]}),flush=True)
        for row in local:
            for key in ["totals","prefix_fingerprint"]:np.testing.assert_allclose(row[key],local[0][key],rtol=2e-10,atol=1e-300)
    print(json.dumps(dict(done=True,oracle_checks=len(checks),timing_runs=len(runs),wall_seconds=time.perf_counter()-start)),flush=True)
if __name__=="__main__":main()
