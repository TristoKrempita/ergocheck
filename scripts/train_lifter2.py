"""Train lifter v2 (structured bone output + uncertainty) on synthetic projections of CMU + AndyData Xsens mocap.
Needs the ML venv (torch + CUDA).

    PYTHONPATH=src formcheck-ml-venv/Scripts/python scripts/train_lifter2.py \
        --data cmu_25fps.npz --andy andy_25fps.npz --out datasets/lifter --name lifter_v2_s1 --steps 24000 --seed 1

Validation (never trained on): CMU subjects 7, 14, 49, 86, 143 and AndyData participant 8524. Benchmark participants
(tuning 909, 5124; held-out 2193, 541, 8410, 3327) are not in the data at all. No checkpoint selection: the last
checkpoint is exported.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ergocheck.lift import model as LM
from ergocheck.lift import model2 as M2
from ergocheck.lift import synth
from ergocheck.lift.features import build_features
from ergocheck.lift.skeleton import BI

VAL_CMU = (7, 14, 49, 86, 143)
VAL_ANDY = (8524,)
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


def bone_err_deg(out, target):
    """Mean direction error (deg) of the upper arm, forearm and thigh, and calibration of sigma (mean err / mean sigma)."""
    tv = M2._bv(target)
    tdir = tv / torch.linalg.norm(tv, dim=-1, keepdim=True).clamp_min(1e-6)
    ang = torch.rad2deg(torch.acos((out["dirs"] * tdir).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6)))
    res = {}
    for name, idx in {"upper_arm": ("l_upper_arm", "r_upper_arm"), "forearm": ("l_forearm", "r_forearm"),
                      "thigh": ("l_thigh", "r_thigh"), "trunk": ("trunk",)}.items():
        ii = [BI[i] for i in idx]
        res[name] = ang[..., ii].mean().item()
    res["sigma_deg"] = torch.rad2deg(out["sigma"]).mean().item()
    res["err_deg"] = ang.mean().item()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CMU npz")
    ap.add_argument("--andy", default=None, help="AndyData Xsens npz (build_lifter_andy.py)")
    ap.add_argument("--andy-weight", type=float, default=2.0, help="sampling multiplier for AndyData sequences")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--channels", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="lifter_v2")
    ap.add_argument("--w-nll", type=float, default=0.1)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cmu = synth.MocapSet.load(a.data)
    cmu_tr, cmu_va = cmu.subset(~np.isin(cmu.subject, VAL_CMU)), cmu.subset(np.isin(cmu.subject, VAL_CMU))
    parts = [(cmu_tr, 1.0)]
    vals = {"cmu": cmu_va}
    if a.andy:
        andy = synth.MocapSet.load(a.andy)
        an_va = andy.subset(np.isin(andy.subject, VAL_ANDY))
        an_tr = andy.subset(~np.isin(andy.subject, VAL_ANDY))
        parts.append((an_tr, a.andy_weight))
        vals["andy"] = an_va
        print(f"andy train seqs {len(an_tr.lens)} frames {an_tr.lens.sum()} participants {sorted(set(an_tr.subject))}; "
              f"val frames {an_va.lens.sum()}", flush=True)
    tr = synth.MocapSet.concat(parts)
    print(f"train seqs {len(tr.lens)} frames {tr.lens.sum()}; val " +
          ", ".join(f"{k} {v.lens.sum()}" for k, v in vals.items()), flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = M2.Lifter2(a.channels).to(dev)
    print("params", sum(p.numel() for p in model.parameters()), "device", dev, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    dl = DataLoader(Stream(tr, 1000 + a.seed, a.batch), batch_size=None, num_workers=a.workers, prefetch_factor=4,
                    persistent_workers=True)

    vrng = np.random.default_rng(999)
    vb = {}
    for k, v in vals.items():
        vb[k] = []
        for _ in range(6):
            b = synth.make_batch(v, vrng, 128, T_IN)
            f, _ = build_features(b["uv"], b["vis"])
            vb[k].append((torch.from_numpy(f), torch.from_numpy(b["target"][:, LM.PAD:-LM.PAD])))

    def validate():
        model.eval()
        res = {}
        with torch.no_grad():
            for k, batches in vb.items():
                m, e = [], []
                for f, t in batches:
                    o = model(f.to(dev))
                    t = t.to(dev)
                    m.append(torch.linalg.norm(o["joints"] - t, dim=-1).mean().item())
                    e.append(bone_err_deg(o, t))
                res[k] = {"mpjpe": round(float(np.mean(m)), 4), **{kk: round(float(np.mean([x[kk] for x in e])), 2) for kk in e[0]}}
        model.train()
        return res

    t0 = time.time()
    it = iter(dl)
    ema = None
    skipped = 0
    for step in range(1, a.steps + 1):
        f, t = next(it)
        f, t = f.to(dev, non_blocking=True), t.to(dev, non_blocking=True)
        try:
            o = model(f)
            loss, parts_ = M2.lifter2_loss(o, t, w_nll=a.w_nll)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not (torch.isfinite(loss) and torch.isfinite(gn)):  # never let one bad batch poison the weights
                opt.zero_grad(set_to_none=True)
                sched.step()
                skipped += 1
                continue
            opt.step()
            sched.step()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            time.sleep(2)
            continue
        ema = parts_["mpjpe"] if ema is None else 0.98 * ema + 0.02 * parts_["mpjpe"]
        if step % 200 == 0:
            print(f"step {step} mpjpe(ema) {ema:.4f} dir {parts_['dir']:.3f} len {parts_['len']:.3f} nll {parts_['nll']:.2f} "
                  f"sig {parts_['sig_med']:.2f} skip {skipped} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % 4000 == 0 or step == a.steps:
            print(f"  VAL step {step}: {validate()}", flush=True)
            torch.save(model.state_dict(), out / f"{a.name}.pt")
    M2.export_npz2(model, str(out / f"{a.name}.npz"), {"steps": a.steps, "channels": a.channels, "seed": a.seed,
                                                       "andy": int(bool(a.andy))})
    print("exported", out / f"{a.name}.npz", flush=True)


if __name__ == "__main__":
    main()
