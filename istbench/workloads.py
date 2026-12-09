"""Deterministic functional probes with independent CPU reference outputs."""
import torch
import torch.nn.functional as F

def inputs(name, size, seed):
    # Generate on CPU so every target receives identical input.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(size, size, generator=gen)
    b = torch.randn(size, size, generator=gen)
    return (a,b)

def matmul(a,b):
    return a @ b

def attention(a,b):
    return torch.softmax((a @ b.T) / a.shape[-1]**0.5, dim=-1) @ b

def normalization(a,b):
    return F.layer_norm(a, (a.shape[-1],))

def memory(a,b):
    # Exercise allocated buffers; not an exhaustive physical HBM scan.
    x = a.clone()
    return x.contiguous().clone()

def elementwise(a,b):
    return torch.relu(a+b) * b

def pipeline(a,b):
    return normalization(attention(a,b),b)

OPS = {"matmul":matmul,"attention":attention,"normalization":normalization,
       "memory_copy":memory,"elementwise":elementwise,"pipeline":pipeline}
# Diagnostic hypotheses, not verified physical localization.
DOMAINS = {"matmul":"compute","attention":"compute","normalization":"vector",
           "memory_copy":"memory","elementwise":"vector","pipeline":"compute"}
