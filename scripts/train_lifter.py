"""Train the 2D -> 3D lifter on synthetic projections of CMU mocap (needs the ML venv: torch + CUDA).

    PYTHONPATH=src formcheck-ml-venv/Scripts/python scripts/train_lifter.py \
        --data C:/Users/Tristan/projects/datasets/cmu-mocap/lifter/cmu_25fps.npz \
        --out C:/Users/Tristan/projects/datasets/lifter --steps 30000

Held-out subjects (never trained on) give the validation numbers. Nothing here touches the AndyData
held-out participants; the benchmark is scored separately with `python -m ergocheck.bench`.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ergocheck.lift import model as LM
from ergocheck.lift import synth
from ergocheck.lift.features import build_features
from ergocheck.lift.mocap import J

VAL_SUBJECTS = (7, 14, 49, 86, 143)
T_IN = 100 + 2 * LM.PAD


class Stream(IterableDataset):
    def __init__(self, ms, seed, batch):
        self.ms, self.seed, self.batch = ms, seed, batch

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])
        noise = synth.NoiseModel()
        while True:
            b = synth.make_batch(self.ms, rng, self.batch, T_IN, noise)
            feats, _ = build_features(b["uv"], b["vis"])
            yield torch.from_numpy(feats), torch.from_numpy(b["target"][:, LM.PAD:-LM.PAD])


def arm_err_deg(pred, target):
    out = {}
    for name, (a, c) in {"upper_arm": ("l_shoulder", "l_elbow"), "thigh": ("l_hip", "l_knee")}.items():
        for side in ("l", "r"):
            pa, pc = J[f"{side}{a[1:]}"], J[f"{side}{c[1:]}"]
            dp = pred[:, :, pc] - pred[:, :, pa]
            dt = target[:, :, pc] - target[:, :, pa]
            cos = torch.nn.functional.cosine_similarity(dp, dt, dim=-1).clamp(-1, 1)
            out.setdefault(name, []).append(torch.rad2deg(torch.acos(cos)).mean().item())
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--channels", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default="lifter_v1")
    ap.add_argument("--init", default=None, help="checkpoint (.pt) to continue from (short re-annealed schedule)")
    ap.add_argument("--pct-start", type=float, default=0.05)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ms = synth.MocapSet.load(a.data)
    is_val = np.isin(ms.subject, VAL_SUBJECTS)
    tr, va = ms.subset(~is_val), ms.subset(is_val)
    print(f"train seqs {len(tr.lens)} frames {tr.lens.sum()}; val seqs {len(va.lens)} frames {va.lens.sum()}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = LM.Lifter(a.channels).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    print("params", sum(p.numel() for p in model.parameters()), "device", dev, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=a.pct_start)
    dl = DataLoader(Stream(tr, 1234, a.batch), batch_size=None, num_workers=a.workers, prefetch_factor=4,
                    persistent_workers=True)

    vrng = np.random.default_rng(999)
    vb = []
    for _ in range(6):
        b = synth.make_batch(va, vrng, 128, T_IN)
        f, _ = build_features(b["uv"], b["vis"])
        vb.append((torch.from_numpy(f), torch.from_numpy(b["target"][:, LM.PAD:-LM.PAD])))

    def validate():
        model.eval()
        m, e = [], []
        with torch.no_grad():
            for f, t in vb:
                p = model(f.to(dev))
                m.append(torch.linalg.norm(p - t.to(dev), dim=-1).mean().item())
                e.append(arm_err_deg(p, t.to(dev)))
        model.train()
        return float(np.mean(m)), {k: float(np.mean([x[k] for x in e])) for k in e[0]}

    t0 = time.time()
    it = iter(dl)
    ema = None
    for step in range(1, a.steps + 1):
        f, t = next(it)
        f, t = f.to(dev, non_blocking=True), t.to(dev, non_blocking=True)
        try:
            pred = model(f)
            loss, parts = LM.lifter_loss(pred, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
        except torch.cuda.OutOfMemoryError:  # another job shares the GPU: skip this step
            torch.cuda.empty_cache()
            time.sleep(2)
            continue
        ema = parts["mpjpe"] if ema is None else 0.98 * ema + 0.02 * parts["mpjpe"]
        if step % 200 == 0:
            print(f"step {step} train mpjpe(ema) {ema:.4f} dir {parts['dir']:.3f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % 2000 == 0 or step == a.steps:
            vm, ve = validate()
            print(f"  VAL step {step}: mpjpe {vm:.4f} torso-units, arm/thigh direction err deg {ve}", flush=True)
            torch.save(model.state_dict(), out / f"{a.name}.pt")
    LM.export_npz(model, str(out / f"{a.name}.npz"), {"steps": a.steps, "channels": a.channels})
    print("exported", out / f"{a.name}.npz", flush=True)


if __name__ == "__main__":
    main()
