"""Functional checks, fault injection and IST escalation; JSON-compatible results."""
import time
import torch
from .workloads import OPS, DOMAINS, inputs
from .backend import requests_for, MockBackend

PRESETS = {"quick":(1,64),"standard":(3,256),"thorough":(10,512)}

def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)

def run(devices, ops, iterations, size, seed=1, inject=None,
        backend=None, deadline=0, rtol=1e-3, atol=1e-4):
    if iterations < 1 or size < 1 or deadline < 0:
        raise ValueError("invalid run configuration")
    if not devices or not ops:
        raise ValueError("empty device or operator list")
    if inject is not None and inject not in [(d,o) for d in devices for o in ops]:
        raise ValueError("injection target not selected")
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    rows, diagnostics = [], []
    start = time.monotonic()
    for i in range(iterations):
        for name in ops:
            data = inputs(name,size,seed+i)
            # CPU float64 is a higher precision numerical reference, not a certified golden chip.
            reference = OPS[name](*(x.double() for x in data))
            for device in devices:
                if deadline and time.monotonic()-start >= deadline:
                    return {"results":rows,"diagnostics":diagnostics,"complete":False}
                row = {"device":device,"operator":name,"iteration":i,
                       "domain_hypothesis":DOMAINS[name],"injected":inject==(device,name)}
                try:
                    args = [x.to(device) for x in data]
                    sync(device)
                    t = time.perf_counter()
                    result = OPS[name](*args)
                    sync(device)
                    row["runtime_ms"] = (time.perf_counter()-t)*1000
                    if row["injected"]:
                        result = result.clone()
                        result.reshape(-1)[0] += 1000
                    actual = result.detach().cpu().double()
                    valid = torch.isfinite(actual).all().item()
                    row["status"] = "pass" if valid and torch.allclose(actual,reference,rtol=rtol,atol=atol) else "mismatch"
                    error = (actual-reference).abs().max().item()
                    row["max_abs_error"] = error if valid else None
                except Exception as e:
                    row.update(status="execution_error",error=str(e))
                rows.append(row)
                if row["status"] != "pass" and backend is not None:
                    for req in requests_for(device,DOMAINS[name],row["status"]):
                        diagnostics.append(backend.execute(req))
    return {"results":rows,"diagnostics":diagnostics,"complete":True}
