"""Train lifter v3: v2's structured model on a mix of synthetic windows (CMU + AndyData Xsens, analytic noise model) and
REAL windows (MediaPipe 2D after the plausibility layer -> Xsens 3D in the camera frame, scripts/build_lifter_real.py).
Needs the ML venv (torch + CUDA).

    PYTHONPATH=src formcheck-ml-venv/Scripts/python scripts/train_lifter3.py --data cmu_25fps.npz --andy andy_25fps.npz \
        --pairs datasets/andy-train/pairs --out datasets/lifter3 --name v3a_s1 --steps 24000 --real-frac 0.3 --seed 1

Real validation = participant 8524 (never trained on, neither synthetic nor real); synthetic validation as in v2
(CMU 7, 14, 49, 86, 143; AndyData 8524). Benchmark participants are in no training data. No checkpoint selection:
the last checkpoint is exported (the selection between recipes is made on 8524 / the tuning bench, never held-out).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ergocheck.lift import model as LM
from ergocheck.lift import model2 as M2
from ergocheck.lift import realpairs as RP
from ergocheck.lift import synth
from ergocheck.lift.features import build_features
from ergocheck.lift.skeleton import BI

VAL_CMU = (7, 14, 49, 86, 143)
VAL_ANDY = (8524,)
VAL_REAL = ("8524",)
T_IN = 100 + 2 * LM.PAD


class Stream(IterableDataset):
    def __init__(self, ms, real, frac, seed, batch, noise_stats=None):
        self.ms, self.real, self.frac, self.seed, self.batch, self.noise_stats = ms, real, frac, seed, batch, noise_stats

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])
        noise = synth.NoiseModel.from_real(self.noise_stats) if self.noise_stats else synth.NoiseModel()
        while True:
            nr = int(round(self.frac * self.batch)) if self.real is not None and len(self.real) else 0
            b = synth.make_batch(self.ms, rng, self.batch - nr, T_IN, noise)
            uv, vis, tgt = b["uv"], b["vis"], b["target"]
            if nr:
                ru, rv, rt = RP.sample_real_windows(self.real, rng, nr, T_IN, aug=True)
                uv, vis, tgt = np.concatenate([uv, ru]), np.concatenate([vis, rv]), np.concatenate([tgt, rt])
            feats, _ = build_features(uv, vis)
            yield torch.from_numpy(feats), torch.from_numpy(tgt[:, LM.PAD:-LM.PAD])


def bone_err_deg(out, target):
    tv = M2._bv(target)
    tdir = tv / torch.linalg.norm(tv, dim=-1, keepdim=True).clamp_min(1e-6)
    ang = torch.rad2deg(torch.acos((out["dirs"] * tdir).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6)))
    res = {}
    for name, idx in {"upper_arm": ("l_upper_arm", "r_upper_arm"), "forearm": ("l_forearm", "r_forearm"),
                      "thigh": ("l_thigh", "r_thigh"), "trunk": ("trunk",)}.items():
        res[name] = ang[..., [BI[i] for i in idx]].mean().item()
    res["sigma_deg"] = torch.rad2deg(out["sigma"]).mean().item()
    res["err_deg"] = ang.mean().item()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CMU npz")
    ap.add_argument("--andy", required=True, help="AndyData Xsens npz (build_lifter_andy.py)")
    ap.add_argument("--pairs", required=True, help="real pairs dir (build_lifter_real.py)")
    ap.add_argument("--real-frac", type=float, default=0.3, help="share of real windows per batch")
    ap.add_argument("--max-err", type=float, default=0.5, help="drop real pairs whose camera fit median error (torso lengths) exceeds this")
    ap.add_argument("--noise-stats", default=None, help="noise_stats json measured on the real input (lifter_noise_stats_pairs.py)")
    ap.add_argument("--real-participants", default=None, help="comma list: use only these participants' real pairs (set-up generalisation test)")
    ap.add_argument("--init", default=None, help=".pt state dict to fine-tune from")
    ap.add_argument("--andy-weight", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--channels", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pct-start", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="lifter_v3")
    ap.add_argument("--w-nll", type=float, default=0.1)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cmu = synth.MocapSet.load(a.data)
    cmu_tr, cmu_va = cmu.subset(~np.isin(cmu.subject, VAL_CMU)), cmu.subset(np.isin(cmu.subject, VAL_CMU))
    andy = synth.MocapSet.load(a.andy)
    an_va, an_tr = andy.subset(np.isin(andy.subject, VAL_ANDY)), andy.subset(~np.isin(andy.subject, VAL_ANDY))
    tr = synth.MocapSet.concat([(cmu_tr, 1.0), (an_tr, a.andy_weight)])
    vals = {"cmu": cmu_va, "andy": an_va}
    real_all = RP.load_realset(a.pairs, max_err=a.max_err)
    real_tr = real_all.subset(~np.isin(real_all.participant, VAL_REAL))
    real_va = real_all.subset(np.isin(real_all.participant, VAL_REAL))
    if a.real_participants:
        real_tr = real_tr.subset(np.isin(real_tr.participant, a.real_participants.split(",")))
    print(f"synthetic train seqs {len(tr.lens)} frames {tr.lens.sum()}; real train pairs {len(real_tr)} frames {real_tr.frames} "
          f"participants {sorted(set(real_tr.participant))}; real val pairs {len(real_va)} frames {real_va.frames}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = M2.Lifter2(a.channels).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
        print("init from", a.init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=a.pct_start)
    dl = DataLoader(Stream(tr, real_tr if a.real_frac > 0 else None, a.real_frac, 1000 + a.seed, a.batch, a.noise_stats), batch_size=None, num_workers=a.workers,
                    prefetch_factor=4, persistent_workers=True)

    vrng = np.random.default_rng(999)
    vb = {}
    for k, v in vals.items():
        vb[k] = []
        for _ in range(6):
            b = synth.make_batch(v, vrng, 128, T_IN)
            f, _ = build_features(b["uv"], b["vis"])
            vb[k].append((torch.from_numpy(f), torch.from_numpy(b["target"][:, LM.PAD:-LM.PAD])))
    if len(real_va):
        vb["real8524"] = []
        rr = np.random.default_rng(998)
        for _ in range(6):
            u, vv, t = RP.sample_real_windows(real_va, rr, 128, T_IN, mirror_p=0.0)
            f, _ = build_features(u, vv)
            vb["real8524"].append((torch.from_numpy(f), torch.from_numpy(t[:, LM.PAD:-LM.PAD])))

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

    if a.init:
        print("  VAL init:", validate(), flush=True)
    t0 = time.time()
    it = iter(dl)
    ema, skipped = None, 0
    for step in range(1, a.steps + 1):
        f, t = next(it)
        f, t = f.to(dev, non_blocking=True), t.to(dev, non_blocking=True)
        try:
            o = model(f)
            loss, parts_ = M2.lifter2_loss(o, t, w_nll=a.w_nll)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not (torch.isfinite(loss) and torch.isfinite(gn)):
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
                                                       "andy": 1, "real_frac": a.real_frac})
    print("exported", out / f"{a.name}.npz", flush=True)


if __name__ == "__main__":
    main()
