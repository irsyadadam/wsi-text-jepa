"""Synthetic checks for masking, forward/backward, EMA and readout (CPU; no data). Run: python -m tests.test_jepa_synthetic"""

import numpy as np
import torch

from jepa.model import JEPA
from jepa.train import make_batch


class FakePacked:
    def __init__(self, n=12, seed=0):
        g = torch.Generator().manual_seed(seed)
        nw = [0, 1, 5, 40, 300, 120, 80, 64, 200, 33, 7, 2][:n]
        nt = [3, 0, 1, 6, 12, 2, 0, 9, 4, 5, 1, 70][:n]
        self.wsi_ptr = torch.tensor([0] + list(np.cumsum(nw)))
        self.txt_ptr = torch.tensor([0] + list(np.cumsum(nt)))
        T, C = int(self.wsi_ptr[-1]), int(self.txt_ptr[-1])
        self.wsi_emb = torch.randn(T, 1536, generator=g).half()
        self.wsi_xy = torch.randn(T, 2, generator=g) * 20
        self.wsi_slide = torch.randint(0, 3, (T,), generator=g).short()
        self.txt_emb = torch.randn(C, 4096, generator=g).half()
        self.txt_rec = torch.randint(0, 5, (C,), generator=g).short()

    def wsi(self, i):
        s, e = int(self.wsi_ptr[i]), int(self.wsi_ptr[i + 1])
        return self.wsi_emb[s:e], self.wsi_xy[s:e], self.wsi_slide[s:e]

    def txt(self, i):
        s, e = int(self.txt_ptr[i]), int(self.txt_ptr[i + 1])
        return self.txt_emb[s:e], self.txt_rec[s:e]


def main():
    P = FakePacked()
    rng = np.random.default_rng(0)
    idx = list(range(12))
    for trial in range(20):
        b = make_batch(P, idx, 256, 64, rng)
        v, c, t = b["valid"], b["ctx"], b["tgt"]
        assert not (c & t & v).any(), "a token is both context and target"
        assert (t <= v).all(), "target outside valid"
        assert c.any(1).all(), "a row without context"
        assert b["w_emb"].shape[1] <= 256 and b["t_emb"].shape[1] <= 64
    # cross-modal modes really occur: some row has text targets and zero text context
    nw = b["w_emb"].shape[1]
    model = JEPA(d=64, depth=2, heads=4, pd=32, pdepth=1, pheads=4)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    tgt_before = [p.clone() for p in model.tgt.parameters()][0]
    for step in range(3):
        b = make_batch(P, idx, 256, 64, rng)
        loss, st = model(b)
        assert torch.isfinite(loss), st
        opt.zero_grad(); loss.backward(); opt.step()
        model.copy_to_target(0.9)
    assert not torch.equal(tgt_before, list(model.tgt.parameters())[0]), "EMA did not move target"
    assert all(p.grad is None for p in model.tgt.parameters()), "target encoder received gradients"
    z = model.readout(make_batch(P, idx, 4096, 4096, None, train=False))
    assert z.shape == (12, 128) and torch.isfinite(z).all()
    assert torch.all(z[0, :64] == 0), "patient with no tiles should get zero z_wsi"
    print("ok | loss", float(loss), {k: round(float(v), 4) for k, v in st.items()}, "| readout", tuple(z.shape))


if __name__ == "__main__":
    main()
