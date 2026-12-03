"""CPU check for the WaterSIC quantizer: python test_watersic.py"""
import torch
from train_gpt import (_entropy_bytes, _lzma_blob, dequantize_mixed_int6, watersic_quantize_matrix,
                       watersic_quantize_state_dict)

torch.manual_seed(0)
n, d_in, d_out = 4096, 256, 128
X = torch.randn(n, d_in) @ torch.randn(d_in, d_in) * torch.linspace(0.1, 3.0, d_in)
H = X.T @ X / n
W = torch.randn(d_out, d_in) * 0.02


def out_err(W_hat):
    return float(((W - W_hat) @ H * (W - W_hat)).sum())


prev_bits, prev_err = None, None
for c in (0.002, 0.004, 0.008):
    Z, s = watersic_quantize_matrix(W, H, c)
    sic = Z.float() * s[None, :]
    rtn = torch.round(W / s[None, :]) * s[None, :]
    bits = 8 * _entropy_bytes(Z) / Z.numel()
    print(f"c={c}: {bits:.2f} bits/weight, output error sic={out_err(sic):.3e} rtn={out_err(rtn):.3e}")
    assert out_err(sic) < out_err(rtn)
    if prev_bits is not None:
        assert bits < prev_bits and out_err(sic) > prev_err
    prev_bits, prev_err = bits, out_err(sic)

sd = {f"blocks.{i}.mlp.fc.weight": torch.randn(256, 128) * 0.02 for i in range(3)}
hess = {f"blocks.{i}.mlp.fc": H[:128, :128] for i in range(3)}
budget = 40_000
q, meta = watersic_quantize_state_dict(sd, hess, budget, 0.01, torch.device("cpu"))
size = len(_lzma_blob(q, meta))
print("rate control:", size, "bytes for budget", budget)
assert size <= budget
sens = {k: torch.rand(256) + 0.5 for k in sd}
q, meta = watersic_quantize_state_dict(sd, hess, budget, 0.01, torch.device("cpu"), sensitivity=sens)
deq = dequantize_mixed_int6(q, meta, sd)
rel = max(float((deq[k] - sd[k]).norm() / sd[k].norm()) for k in sd)
print("fisher rows: size", len(_lzma_blob(q, meta)), "max relative weight error", round(rel, 3))
assert len(_lzma_blob(q, meta)) <= budget and rel < 0.5
# Full-scale Fisher weights span many decades; a near-dead row must not decode to inf/NaN.
sens = {k: torch.ones(256) for k in sd}
sens["blocks.0.mlp.fc.weight"][:8] = 1e-14
q, meta = watersic_quantize_state_dict(sd, hess, budget, 0.01, torch.device("cpu"), sensitivity=sens)
deq = dequantize_mixed_int6(q, meta, sd)
assert all(torch.isfinite(v).all() for v in deq.values()), "non-finite weights after roundtrip"
print("PASS")
