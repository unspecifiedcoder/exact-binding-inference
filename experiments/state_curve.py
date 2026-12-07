"""Ravi: fixedV inference memory curve, with no retained input-event buffer."""
import argparse,json,pathlib,subprocess,time
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--binary",required=True);ap.add_argument("--output",required=True);args=ap.parse_args();out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=True)
    P=dict(author="Ravi",names=8,lengths=[1024,16384,262144],methods=["stream_owner","time_owner"],runs_per_cell=1,
        input="Generate only current token and one of3fixed positive noncommutative program tables inside C++; no sequence/fixture buffer. Cyclic all8names.",
        gate="All final phase totals and weighted prefix fingerprints agree across methods. Report whole-process VmHWM and live inner nodes.",
        limitation="Inference storage at fixedV only, synthetic unnormalized count program; not AD tape, exact-arithmetic bits, varyingV, or a speed benchmark. One run per cell.")
    (out/"protocol.json").write_text(json.dumps(P,indent=2));rows=[];start=time.perf_counter()
    for T in P["lengths"]:
        local=[]
        for method in P["methods"]:
            r=subprocess.run([args.binary,method,str(P["names"]),str(T)],capture_output=True,text=True,timeout=180)
            assert r.returncode==0,r.stderr;row=json.loads(r.stdout);rows.append(row);local.append(row)
            print(json.dumps({k:row[k] for k in ["method","tokens","peak_RSS_KiB","peak_live_inner_nodes","seconds"]}),flush=True)
        for key in ["totals","prefix_fingerprint"]:np.testing.assert_allclose(local[0][key],local[1][key],rtol=2e-9,atol=1e-200)
        (out/"results.json").write_text(json.dumps(dict(protocol=P,runs=rows,wall_seconds=time.perf_counter()-start),indent=2))
    print(json.dumps(dict(done=True,runs=len(rows))),flush=True)
if __name__=="__main__":main()
