"""Assumed (illustrative) energy model, Eq. (2): E = E_op (c_phi + 2P + 20) + Pr(forward) (E_fix + b E_bit)."""
RADIOS = {
    "BLE": dict(e_bit=2.5e-8, e_fix=6.0e-5),
    "NB-IoT": dict(e_bit=1.0e-5, e_fix=3.0e-2),
}
E_OP = 1e-9


def energy_per_sample(offload, bits, feat_ops, n_params, radio="BLE"):
    r = RADIOS[radio]
    return E_OP * (feat_ops + 2 * n_params + 20) + offload * (r["e_fix"] + bits * r["e_bit"])
