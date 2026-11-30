"""Markdown rendering of benchmark results and run-to-run comparison."""

from __future__ import annotations

import math

from ergocheck.bench.metrics import JOINT_FLAG_TEXT

JOINT_ORDER = ["trunk", "neck", "upper_arm", "lower_arm", "wrist", "knee"]
JOINT_LABEL = {
    "trunk": "Trunk flexion", "neck": "Neck flexion", "upper_arm": "Upper-arm elevation",
    "lower_arm": "Elbow (interior angle)", "wrist": "Wrist deflection", "knee": "Knee flexion",
}


def _f(v, d=1, pct=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v * 100:.0f}%" if pct else f"{v:.{d}f}"


def _sgn(v, d=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:+.{d}f}"


def render_run(key: str, r: dict) -> list[str]:
    out = [f"## {key}", ""]
    cov = r.get("coverage", {})
    if cov:
        out.append(f"Clips: {cov['clips']}, frames: {cov['frames']}, frames scored: "
                   f"{_f(cov['scored_frac'], pct=True)}. GT type: {r.get('gt_type', '?')}.")
        out.append("")
    j = r["joints"]
    out += ["### Per-joint angle error (pipeline - ground truth, degrees)", "",
            "| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | "
            "peak err (p95) | time above thr. GT / pred | MAE incl. defaults |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    peaks = r.get("peaks", {})
    for name in JOINT_ORDER:
        if name not in j:
            continue
        s = j[name]
        out.append(
            f"| {JOINT_LABEL[name]} | {s['n']} | {_f(s['coverage'], pct=True)} | {_f(s['mae'])} | "
            f"{_f(s['rmse'])} | {_sgn(s['bias'])} | {_f(s['loa_lo'])} | {_f(s['loa_hi'])} | "
            f"{_f(s['w5'], pct=True)} | {_f(s['w10'], pct=True)} | {_f(s['w15'], pct=True)} | "
            f"{_sgn(peaks.get(name, {}).get('peak_q_err_mean', float('nan')))} | "
            f"{_f(s['frac_gt'], pct=True)} / {_f(s['frac_pred'], pct=True)} | {_f(s['mae_with_defaults'])} |")
    out += ["", "Time-above thresholds: " + ", ".join(
        f"{JOINT_LABEL[k]} {JOINT_FLAG_TEXT[k]}" for k in JOINT_ORDER if k in j) + ".", ""]
    rb = r.get("reba")
    if rb and rb.get("n"):
        out += ["### REBA agreement (frame level, pipeline vs engine applied to GT angles)", "",
                "| frames | score exact | within +-1 | score MAE | score bias | risk level exact | "
                "weighted kappa (linear) | weighted kappa (quadratic) |", "|---|---|---|---|---|---|---|---|",
                f"| {rb['n']} | {_f(rb['score_exact'], pct=True)} | {_f(rb['score_within1'], pct=True)} | "
                f"{_f(rb['score_mae'], 2)} | {_sgn(rb['score_bias'], 2)} | {_f(rb['level_exact'], pct=True)} | "
                f"{_f(rb['kappa_lin'], 2)} | {_f(rb['kappa_quad'], 2)} |", ""]
    rf = r.get("reba_full")
    if rf and rf.get("n"):
        out += ["### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / "
                "arm-abduction adjustments the ground truth supplies)", "",
                "| frames | score exact | within +-1 | score MAE | score bias | risk level exact | "
                "weighted kappa (linear) | weighted kappa (quadratic) |", "|---|---|---|---|---|---|---|---|",
                f"| {rf['n']} | {_f(rf['score_exact'], pct=True)} | {_f(rf['score_within1'], pct=True)} | "
                f"{_f(rf['score_mae'], 2)} | {_sgn(rf['score_bias'], 2)} | {_f(rf['level_exact'], pct=True)} | "
                f"{_f(rf['kappa_lin'], 2)} | {_f(rf['kappa_quad'], 2)} |", ""]
    st = r.get("strata", {})
    for dim, title in (("view", "view angle (0 = frontal, 90 = side)"), ("visibility", "landmark visibility"),
                       ("resolution", "resolution")):
        d = st.get(dim) or {}
        if not d:
            continue
        bins = sorted({b for jn in d.values() for b in jn})
        out += [f"### MAE (n) by {title}", "", "| Joint | " + " | ".join(bins) + " |",
                "|---|" + "---|" * len(bins)]
        for name in JOINT_ORDER:
            if name in d:
                out.append(f"| {JOINT_LABEL[name]} | " + " | ".join(
                    f"{_f(d[name][b]['mae'])} ({d[name][b]['n']})" if b in d[name] else "-" for b in bins) + " |")
        out.append("")
    g = r.get("glitch")
    if g:
        out += ["### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)", "",
                "| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | "
                "trunk jumps | elbow jumps |", "|---|---|---|---|---|---|---|---|---|---|---|",
                f"| {g['n_frames']} | {g.get('raw_glitch_frames', '-')} | {g['glitch_frames']} | {_f(g['glitch_rate'], pct=True)} | {g['events']} | "
                f"{g['kin_frames']} | {g['bone_frames']} | {_f(g.get('trunk_jerk'), 2)} | "
                f"{_f(g.get('lower_arm_jerk'), 2)} | {_f(g.get('trunk_jump_rate'), pct=True)} | "
                f"{_f(g.get('lower_arm_jump_rate'), pct=True)} |", ""]
    pc = r.get("per_clip")
    if pc:
        out += ["### Per clip", "", "| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |",
                "|---|---|---|---|---|---|---|"]
        for cid, c in pc.items():
            out.append(f"| {cid} | {c['frames']} | {_f(c['scored_frac'], pct=True)} | " + " | ".join(
                _f(c.get("mae", {}).get(k)) for k in ("trunk", "upper_arm", "lower_arm", "knee")) + " |")
        out.append("")
    return out


def render_report(res: dict) -> str:
    m = res["meta"]
    out = [f"# Accuracy benchmark: {m.get('name', '')}", "",
           f"- code: `{m.get('git', '?')}`; subset `{m.get('subset')}`; pose `{m.get('pose')}`; "
           f"pipelines {', '.join(m.get('pipelines', []))}",
           f"- datasets: {', '.join(m.get('datasets', []))}",
           f"- pose seconds (cold, excluded when cached): {m.get('pose_s', 0):.0f}; total wall {m.get('wall_s', 0):.0f} s",
           "", "Errors are `pipeline - ground truth` in degrees; MAE/RMSE are over frames where both exist; "
           "`coverage` is the share of GT frames the pipeline gave a measured value for. Hand-annotated "
           "2D sets measure image-plane angles only and are labelled as such.", ""]
    for key, r in res["runs"].items():
        out += render_run(key, r)
    return "\n".join(out) + "\n"


def _delta(a, b, lower_better=True, d=1, pct=False):
    if a is None or b is None or any(isinstance(x, float) and math.isnan(x) for x in (a, b)):
        return "-"
    dv = b - a
    if pct:
        return f"{dv * 100:+.0f}pp"
    arrow = ""
    if abs(dv) >= 10 ** -d:
        better = (dv < 0) if lower_better else (dv > 0)
        arrow = " (better)" if better else " (worse)"
    return f"{dv:+.{d}f}{arrow}"


def render_compare(a: dict, b: dict, a_pipeline: str | None = None, b_pipeline: str | None = None) -> str:
    """Per-joint deltas B vs A. Run keys are `<dataset[:pose]>/<pipeline>`; pass a_pipeline /
    b_pipeline to compare two different pipelines (e.g. savgol vs plausibility) across runs."""
    out = [f"# Benchmark comparison: {a['meta'].get('name')} -> {b['meta'].get('name')}", "",
           f"A: `{a['meta'].get('git')}`, B: `{b['meta'].get('git')}`. Negative MAE/RMSE deltas are better. "
           "`MAE all` includes neutral-default frames, so it is comparable across code versions that "
           "differ in what they call measured.", ""]
    for key in b["runs"]:
        ds, _, pl = key.rpartition("/")
        if b_pipeline and pl != b_pipeline:
            continue
        akey = f"{ds}/{a_pipeline}" if a_pipeline else key
        if akey not in a["runs"]:
            continue
        ra, rb = a["runs"][akey], b["runs"][key]
        out += [f"## {key}" + (f" vs A {akey}" if akey != key else ""), "",
                "| Joint | MAE A | MAE B | delta MAE | MAE all A | MAE all B | delta MAE all | delta bias | delta <=10 | delta coverage |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for name in JOINT_ORDER:
            if name in ra["joints"] and name in rb["joints"]:
                sa, sb = ra["joints"][name], rb["joints"][name]
                out.append(f"| {JOINT_LABEL[name]} | {_f(sa['mae'])} | {_f(sb['mae'])} | "
                           f"{_delta(sa['mae'], sb['mae'])} | {_f(sa.get('mae_with_defaults'))} | {_f(sb.get('mae_with_defaults'))} | "
                           f"{_delta(sa.get('mae_with_defaults'), sb.get('mae_with_defaults'))} | "
                           f"{_sgn(sb['bias'] - sa['bias']) if sa['n'] and sb['n'] else '-'} | "
                           f"{_delta(sa['w10'], sb['w10'], pct=True)} | {_delta(sa['coverage'], sb['coverage'], pct=True)} |")
        qa, qb = ra.get("reba"), rb.get("reba")
        if qa and qb and qa.get("n") and qb.get("n"):
            out += ["", f"REBA kappa (linear): {_f(qa['kappa_lin'], 2)} -> {_f(qb['kappa_lin'], 2)} "
                    f"({_delta(qa['kappa_lin'], qb['kappa_lin'], lower_better=False, d=2)}); score exact "
                    f"{_f(qa['score_exact'], pct=True)} -> {_f(qb['score_exact'], pct=True)}; "
                    f"score MAE {_f(qa['score_mae'], 2)} -> {_f(qb['score_mae'], 2)}"]
        ga, gb = ra.get("glitch"), rb.get("glitch")
        if ga and gb:
            out += ["", f"Glitch frames (after cleaning): {ga['glitch_frames']} -> {gb['glitch_frames']}; "
                    f"trunk jerk {_f(ga.get('trunk_jerk'), 2)} -> {_f(gb.get('trunk_jerk'), 2)}; "
                    f"elbow jerk {_f(ga.get('lower_arm_jerk'), 2)} -> {_f(gb.get('lower_arm_jerk'), 2)}"]
        out.append("")
    return "\n".join(out) + "\n"
