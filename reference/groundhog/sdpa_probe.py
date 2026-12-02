"""Diagnostic (G0, not a gate): which SDPA kernel the R1 reference runs, and with what numerics.

Captures the arguments and output of torch's scaled_dot_product_attention for chosen calls of one corpus request
(served batched path: calls 0..29 are the prefix forward's layers, 30.. the suffix forward's), then replays each call
on every SDPA backend and on emulations of the online-softmax kernels (key blocks of B, P rounded to bf16 before P·V).

    scripts/gpu.sh <sysone-ref>/venv-groundhog/bin/python -I reference/groundhog/sdpa_probe.py <repo> <out dir> \
        mixed-021 0,5,30,35

Finding (docs/G0.md): a sliding layer's prefix forward (no mask, is_causal, GQA) runs FlashAttention (bit-equal
replay; best emulation: key blocks of 64); every masked call (full layers, every suffix forward, prefixes longer
than the window) runs the memory-efficient kernel (bit-equal replay; emulation with key blocks of 128 reproduces it
to ~1e-5 relative). The math backend (fp32 softmax) is ~1e-3 away.
"""
from pathlib import Path
REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2]); RID = sys.argv[3]; CALLS = [int(x) for x in sys.argv[4].split(",")]
sys.path.insert(0, str(REPO / "reference" / "groundhog")); sys.path.insert(0, str(REPO / "reference" / "eval"))
import ghref
from run import load_set
import torch
from safetensors.torch import save_file
from fastapi.testclient import TestClient
from qev.server import create_app
items = {i["id"]: i for i in load_set("corpus")[0]}
engine = ghref.load_engine("batched"); ghref.set_path(engine, "batched")
orig = torch.nn.functional.scaled_dot_product_attention
state = {"n": 0, "on": False}; cap = {}; meta = {}
def wrap(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    o = orig(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    if state["on"]:
        i = state["n"]; state["n"] += 1
        if i in CALLS:
            cap[f"q{i}"] = q.detach().cpu().contiguous(); cap[f"k{i}"] = k.detach().cpu().contiguous(); cap[f"v{i}"] = v.detach().cpu().contiguous()
            cap[f"o{i}"] = o.detach().cpu().contiguous()
            if attn_mask is not None:
                cap[f"mask{i}"] = attn_mask.detach().cpu().contiguous()
            meta[str(i)] = repr(dict(mask=None if attn_mask is None else (str(attn_mask.dtype), tuple(attn_mask.shape)), is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, q=tuple(q.shape), k=tuple(k.shape), dtype=str(q.dtype), qstride=q.stride(), kstride=k.stride()))
    return o
torch.nn.functional.scaled_dot_product_attention = wrap
client = TestClient(create_app(engine, model_name=ghref.SERVED_NAME))
it = items[RID]
state["on"] = True
r = client.post(f"/v1/systemone?debug=1&debias={it['debias']}", json=it["request"])
state["on"] = False
print(r.status_code, meta)
OUT.mkdir(parents=True, exist_ok=True)
save_file(cap, str(OUT / f"{RID}.attn.safetensors"), metadata=meta)

# ---- replay and emulation ----
import itertools
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


def rel(a, b):
    a, b = a.float(), b.float()
    e = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-30)
    return f"mean {e.mean():.3e} max {e.max():.3e} exact {(e == 0).sum().item()}/{e.numel()}"


def emulate(q, k, v, valid, B):
    """Online softmax over key blocks of B (aligned to kv index 0), P -> bf16 before P·V, fp32 row sums."""
    N, H, M, D = q.shape
    K = k.shape[2]
    L2E = 1.4426950408889634
    m = torch.full((N, H, M, 1), -float("inf"), device=q.device)
    l = torch.zeros((N, H, M, 1), device=q.device)
    acc = torch.zeros((N, H, M, v.shape[-1]), device=q.device)
    for j in range(0, K, B):
        s = (q.double() @ k[:, :, j:j + B].double().transpose(-1, -2)).float()
        val = valid[..., j:j + B].expand(N, H, M, -1)
        s = s.masked_fill(~val, -float("inf"))
        mn = torch.maximum(m, s.amax(-1, keepdim=True) * L2E)
        mn0 = torch.where(torch.isinf(mn), torch.zeros_like(mn), mn)
        p = torch.exp2((s.double() * L2E - mn0.double()).float()).masked_fill(~val, 0.0)
        alpha = torch.exp2(m - mn0).nan_to_num(0.0)
        l = l * alpha + p.sum(-1, keepdim=True)
        acc = acc * alpha + (p.to(torch.bfloat16).double() @ v[:, :, j:j + B].double()).float()
        m = mn
    return (acc / l).to(torch.bfloat16)


for i in CALLS:
    q, k, v, o = (cap[f"{n}{i}"].cuda() for n in "qkvo")
    msk = cap.get(f"mask{i}")
    kw = dict(is_causal=True, enable_gqa=True) if msk is None else dict(attn_mask=msk.cuda())
    print(f"call {i}: {meta[str(i)]}")
    for be in [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]:
        try:
            with sdpa_kernel([be]):
                r = F.scaled_dot_product_attention(q, k, v, scale=1.0, **kw)
            print(f"   {be.name:22s} {rel(r, o)}")
        except RuntimeError as e:
            print(f"   {be.name:22s} unavailable")
    G = q.shape[1] // k.shape[1]
    kr, vr = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
    valid = (torch.ones(q.shape[2], k.shape[2], dtype=torch.bool, device="cuda").tril()[None, None] if msk is None
             else msk.cuda())
    for B in (32, 64, 128):
        print(f"   emulation B={B:3d}         {rel(emulate(q, kr, vr, valid, B), o)}")
