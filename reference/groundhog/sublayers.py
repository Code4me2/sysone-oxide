"""Diagnostic (G0, not a gate): the R1 reference's decoder-layer sublayer outputs for the PREFIX forward of a few
corpus requests, for `tests/groundhog_gates.rs groundhog_layer_diag` (sysone vs reference, sublayer by sublayer, and
the CPU reference teacher-forced on the reference's own stage inputs).

    scripts/gpu.sh <sysone-ref>/venv-groundhog/bin/python -I reference/groundhog/sublayers.py <repo> <out dir> \
        noul-001,medium-012,mixed-021 0,4,5
    SYSONE_G4_REF_SUB=<out dir> scripts/gpu.sh cargo test --release --test groundhog_gates groundhog_layer_diag -- \
        --ignored --nocapture

Per request `<out>/<id>.safetensors` (rows = prefix tokens, bf16 unless noted): `in{i}` layer input, `attn{i}`
o_proj output, `mid{i}` residual after attention, `gate{i}`/`up{i}` dense projections, `mlp{i}` dense MLP output,
`moe{i}` experts output, `ridx{i}` (int32) / `rw{i}` (f32) routing, `layer{i}` layer output. Outputs live outside
the repo.
"""
import json, sys
from pathlib import Path
REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2]); IDS = sys.argv[3].split(","); LAYERS = [int(x) for x in sys.argv[4].split(",")]
sys.path.insert(0, str(REPO / "reference" / "groundhog")); sys.path.insert(0, str(REPO / "reference" / "eval"))
import ghref
from run import load_set
import torch
from safetensors.torch import save_file
from fastapi.testclient import TestClient
from qev.server import create_app

items = {i["id"]: i for i in load_set("corpus")[0]}
engine = ghref.load_engine("batched")
ghref.set_path(engine, "batched")
lm = engine.model.model.language_model
cap = {}
armed = [False]
def keep(name, t):
    if armed[0] and name not in cap:
        cap[name] = t.detach().to("cpu").contiguous()
hs = []
for i in LAYERS:
    L = lm.layers[i]
    hs.append(L.register_forward_pre_hook(lambda m, a, kw, i=i: keep(f"in{i}", (a[0] if a else kw["hidden_states"])[0]), with_kwargs=True))
    hs.append(L.self_attn.register_forward_hook(lambda m, a, o, i=i: keep(f"attn{i}", o[0][0])))
    hs.append(L.pre_feedforward_layernorm.register_forward_pre_hook(lambda m, a, i=i: keep(f"mid{i}", a[0][0])))
    hs.append(L.mlp.gate_proj.register_forward_hook(lambda m, a, o, i=i: keep(f"gate{i}", o[0])))
    hs.append(L.mlp.up_proj.register_forward_hook(lambda m, a, o, i=i: keep(f"up{i}", o[0])))
    hs.append(L.mlp.register_forward_hook(lambda m, a, o, i=i: keep(f"mlp{i}", o[0])))
    def eh(m, a, o, i=i):
        keep(f"moe{i}", o); keep(f"ridx{i}", a[1].to(torch.int32)); keep(f"rw{i}", a[2])
    hs.append(L.experts.register_forward_hook(eh))
    hs.append(L.register_forward_hook(lambda m, a, o, i=i: keep(f"layer{i}", (o[0] if isinstance(o, tuple) else o)[0])))
client = TestClient(create_app(engine, model_name=ghref.SERVED_NAME))
OUT.mkdir(parents=True, exist_ok=True)
for rid in IDS:
    it = items[rid]
    cap.clear(); armed[0] = True
    r = client.post(f"/v1/systemone?debug=1&debias={it['debias']}", json=it["request"])
    armed[0] = False
    assert r.status_code == 200, r.text[:300]
    t = {k: v for k, v in cap.items()}
    save_file(t, str(OUT / f"{rid}.safetensors"))
    print(rid, {k: tuple(v.shape) for k, v in t.items()}, flush=True)
