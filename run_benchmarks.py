"""Run CPU or CUDA functional probes and optional modeled structural escalation."""
import argparse
import json
import os
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset",choices=["quick","standard","thorough"],default="quick")
    p.add_argument("--devices",default="cpu")
    p.add_argument("--ops",default="all")
    p.add_argument("--list-ops",action="store_true")
    p.add_argument("--iterations",type=int)
    p.add_argument("--size",type=int)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--duration-limit",type=float,default=0,help="soft limit between probes")
    p.add_argument("--backend",choices=["none","mock"],default="none")
    p.add_argument("--inject",help="device,operator; synthetic output corruption")
    p.add_argument("--output",default="results/functional.json")
    a=p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from istbench.runner import run, PRESETS
    from istbench.workloads import OPS
    from istbench.backend import MockBackend
    if a.list_ops:
        print("\n".join(OPS))
        return 0
    it,size=PRESETS[a.preset]
    devices=a.devices.split(",")
    if a.devices=="all-cuda":
        devices=[f"cuda:{i}" for i in range(torch.cuda.device_count())]
    result=run(devices,list(OPS) if a.ops=="all" else a.ops.split(","),
               it if a.iterations is None else a.iterations,
               size if a.size is None else a.size,a.seed,
               tuple(a.inject.split(",")) if a.inject else None,
               MockBackend() if a.backend=="mock" else None,a.duration_limit)
    result["configuration"]=vars(a)
    result["torch_version"]=torch.__version__
    result["resolved_devices"]=devices
    path=Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({"checks":len(result["results"]),
        "failed":sum(r["status"]!="pass" for r in result["results"]),
        "complete":result["complete"],"report":str(path)}))
    return int(not result["complete"] or any(r["status"]!="pass" for r in result["results"]))

if __name__=="__main__":
    raise SystemExit(main())
