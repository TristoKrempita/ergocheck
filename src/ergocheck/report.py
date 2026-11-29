"""HTML report generation -- Jinja2 template with inline plots."""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jinja2 import Template

from ergocheck.segment import Rep

logger = logging.getLogger(__name__)

HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>FormCheck Report - {{ lift }} {{ date }}</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a;
         background: #fafafa; }
  h1 { font-size: 1.5rem; margin-bottom: 0.5rem; }
  h2 { font-size: 1.15rem; margin: 1.5rem 0 0.5rem; border-bottom: 2px solid #e0e0e0;
       padding-bottom: 0.25rem; }
  .meta { color: #666; font-size: 0.9rem; margin-bottom: 1rem; }
  .camera-note { background: #fff3cd; border-left: 4px solid #ffc107;
                 padding: 0.5rem 0.75rem; font-size: 0.85rem; margin: 1rem 0; }
  .disclaimer { background: #f0f0f0; padding: 0.5rem 0.75rem; font-size: 0.8rem;
                color: #666; margin-top: 1.5rem; border-radius: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin: 0.5rem 0; }
  th, td { padding: 0.4rem 0.6rem; border: 1px solid #ddd; text-align: right; }
  th { background: #f5f5f5; text-align: center; }
  td:first-child, th:first-child { text-align: center; }
  .flag { background: #fff0f0; }
  .flag-list { margin: 0.5rem 0; }
  .flag-list li { color: #c0392b; margin: 0.2rem 0; font-size: 0.9rem; }
  .good { color: #27ae60; }
  .warn { color: #e67e22; }
  .bad { color: #c0392b; }
  .plot { max-width: 100%; margin: 0.5rem 0; border: 1px solid #eee; border-radius: 4px; }
  .summary-row { background: #e8f5e9; font-size: 0.85rem; padding: 0.5rem;
                 border-radius: 4px; margin: 0.5rem 0; font-family: monospace;
                 overflow-x: auto; }
</style>
</head>
<body>
<h1>FormCheck: {{ lift | title }} Analysis</h1>
<p class="meta">{{ date }} | {{ reps_count }} reps | {{ duration }}s
{% if load_kg %} | {{ load_kg }}kg{% endif %}
{% if rpe %} | RPE {{ rpe }}{% endif %}
 | {{ resolution }} @ {{ fps }}fps</p>
{% if subject_note %}<p class="meta">{{ subject_note }}</p>{% endif %}

<div class="camera-note">
  <strong>Camera protocol:</strong> phone on tripod, landscape, side view perpendicular to movement,
  hip height, 3-5m away, whole body in frame, 30-60fps, good lighting, fitted clothing.
</div>

{% if flags %}
<h2>Form Flags</h2>
<ul class="flag-list">
{% for f in flags %}
  <li>{{ f }}</li>
{% endfor %}
</ul>
{% endif %}

<h2>Per-Rep Metrics</h2>
<table>
<tr>
  <th>Rep</th>
  <th>Depth</th>
  <th>Knee Angle</th>
  <th>Hip Angle</th>
  <th>Trunk Lean</th>
  <th>Ecc (s)</th>
  <th>Conc (s)</th>
  <th>Conc Vel</th>
</tr>
{% for r in per_rep %}
<tr{% if r.flags %} class="flag"{% endif %}>
  <td>{{ r.rep_number }}</td>
  <td class="{{ 'bad' if r.depth == 'above_parallel' else 'good' if r.depth == 'below_parallel' else '' }}">
    {{ r.depth | replace('_', ' ') }}</td>
  <td>{{ r.min_knee_angle_deg }}deg</td>
  <td>{{ r.min_hip_angle_deg }}deg</td>
  <td>{{ r.trunk_lean_at_bottom_deg }}deg
    {% if r.trunk_lean_change_deg > 5 %}<span class="warn">(+{{ r.trunk_lean_change_deg }})</span>{% endif %}
  </td>
  <td>{{ r.eccentric_time_s }}</td>
  <td>{{ r.concentric_time_s }}</td>
  <td>{{ "%.3f" | format(r.mean_concentric_velocity) }}</td>
</tr>
{% endfor %}
</table>

<h2>Set Summary</h2>
<table>
<tr><td style="text-align:left">Rep count</td><td>{{ set_feats.rep_count }}</td></tr>
<tr><td style="text-align:left">Depth consistent</td>
    <td class="{{ 'good' if set_feats.depth_consistency else 'warn' }}">
    {{ 'Yes' if set_feats.depth_consistency else 'No' }}</td></tr>
<tr><td style="text-align:left">Avg concentric time</td><td>{{ set_feats.avg_concentric_time_s }}s</td></tr>
<tr><td style="text-align:left">Velocity loss (fastest to slowest)</td>
    <td class="{{ 'bad' if set_feats.velocity_loss_pct > 30 else 'warn' if set_feats.velocity_loss_pct > 20 else 'good' }}">
    {{ set_feats.velocity_loss_pct }}%</td></tr>
<tr><td style="text-align:left">Trunk lean drift (rep 1 to last)</td>
    <td class="{{ 'warn' if set_feats.trunk_lean_drift_deg|abs > 8 else '' }}">
    {{ set_feats.trunk_lean_drift_deg }}deg</td></tr>
</table>

{% if driver_plot %}
<h2>Driver Signal (Hip Height)</h2>
<img class="plot" src="data:image/png;base64,{{ driver_plot }}" alt="Driver signal plot">
{% endif %}

{% if angle_plot %}
<h2>Joint Angles Over Time</h2>
<img class="plot" src="data:image/png;base64,{{ angle_plot }}" alt="Joint angles plot">
{% endif %}

<h2>Sheet Row (copy to training log)</h2>
<div class="summary-row">{{ sheet_row }}</div>

<div class="disclaimer">
  This is automated training feedback based on 2D pose estimation (proxy measurements).
  Not medical or injury-diagnosis advice. Landmark accuracy depends on camera angle,
  lighting, and clothing. When quality is low, numbers may be unreliable.
</div>
</body>
</html>
"""


def _fig_to_base64(fig: plt.Figure) -> str:
    """Convert a matplotlib figure to base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _plot_driver_signal(
    signal: np.ndarray,
    timestamps: np.ndarray,
    reps: list[Rep],
) -> str:
    """Plot the driver signal with rep boundaries marked."""
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.plot(timestamps[:len(signal)], signal, color="#2196F3", linewidth=1)

    for rep in reps:
        ax.axvline(rep.start_ts, color="#4CAF50", linewidth=0.7, alpha=0.5, linestyle="--")
        ax.axvline(rep.bottom_ts, color="#F44336", linewidth=0.7, alpha=0.7, linestyle="-")
        ax.axvline(rep.end_ts, color="#4CAF50", linewidth=0.7, alpha=0.5, linestyle="--")
        ax.annotate(
            str(rep.rep_number), xy=(rep.bottom_ts, signal[rep.bottom_idx]),
            fontsize=8, ha="center", va="bottom", color="#F44336", fontweight="bold",
        )

    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Hip Height (image, inverted)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3)
    return _fig_to_base64(fig)


def _plot_angles(
    per_rep: list[dict],
) -> str:
    """Bar chart of knee and hip angles per rep."""
    if not per_rep:
        return ""
    rep_nums = [r["rep_number"] for r in per_rep]
    knee_angles = [r.get("min_knee_angle_deg", 0) for r in per_rep]
    hip_angles = [r.get("min_hip_angle_deg", 0) for r in per_rep]

    fig, ax = plt.subplots(figsize=(8, 2.5))
    x = np.arange(len(rep_nums))
    w = 0.35
    ax.bar(x - w / 2, knee_angles, w, label="Knee angle", color="#2196F3", alpha=0.8)
    ax.bar(x + w / 2, hip_angles, w, label="Hip angle", color="#FF9800", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"R{n}" for n in rep_nums], fontsize=8)
    ax.set_ylabel("Angle (deg)", fontsize=9)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    return _fig_to_base64(fig)


def generate_report(
    per_rep: list[dict],
    set_feats: dict,
    all_flags: list[str],
    driver_signal: np.ndarray,
    timestamps: np.ndarray,
    reps: list[Rep],
    meta: dict,
    output_path: Path,
) -> Path:
    """Generate a self-contained HTML report."""
    # Build plots
    driver_plot = _plot_driver_signal(driver_signal, timestamps, reps) if len(reps) > 0 else ""
    angle_plot = _plot_angles(per_rep) if per_rep else ""

    # Sheet row for Google Sheets
    sheet_parts = [
        meta.get("date", ""),
        meta.get("lift", ""),
        str(meta.get("load_kg", "")),
        str(set_feats.get("rep_count", "")),
        str(set_feats.get("avg_depth_diff_m", "")),
        str(set_feats.get("avg_concentric_time_s", "")),
        "; ".join(all_flags) if all_flags else "clean",
    ]
    sheet_row = "\t".join(sheet_parts)

    template = Template(HTML_TEMPLATE, autoescape=True)
    html = template.render(
        lift=meta.get("lift", "unknown"),
        date=meta.get("date", ""),
        reps_count=set_feats.get("rep_count", 0),
        duration=meta.get("duration_s", 0),
        load_kg=meta.get("load_kg"),
        rpe=meta.get("rpe"),
        resolution=meta.get("resolution", ""),
        fps=meta.get("fps", 30),
        subject_note=meta.get("subject_note", ""),
        flags=all_flags,
        per_rep=per_rep,
        set_feats=set_feats,
        driver_plot=driver_plot,
        angle_plot=angle_plot,
        sheet_row=sheet_row,
    )

    output_path.write_text(html, encoding="utf-8")
    logger.info("Report -> %s (%.1f KB)", output_path, output_path.stat().st_size / 1e3)
    return output_path


ERGO_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ErgoCheck {{ assessment }} Report - {{ date }}</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a;
         background: #fafafa; }
  h1 { font-size: 1.5rem; margin-bottom: 0.5rem; }
  h2 { font-size: 1.15rem; margin: 1.5rem 0 0.5rem; border-bottom: 2px solid #e0e0e0;
       padding-bottom: 0.25rem; }
  .meta { color: #666; font-size: 0.9rem; margin-bottom: 1rem; }
  .risk-banner { padding: 0.75rem 1rem; border-radius: 6px; font-size: 1rem;
                 font-weight: 600; margin: 1rem 0; }
  .risk-negligible { background: #e8f5e9; color: #2e7d32; border-left: 4px solid #4caf50; }
  .risk-low { background: #e8f5e9; color: #2e7d32; border-left: 4px solid #4caf50; }
  .risk-medium { background: #fff3e0; color: #e65100; border-left: 4px solid #ff9800; }
  .risk-high { background: #fbe9e7; color: #bf360c; border-left: 4px solid #f44336; }
  .risk-very-high { background: #f3e5f5; color: #6a1b9a; border-left: 4px solid #9c27b0; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin: 0.5rem 0; }
  th, td { padding: 0.4rem 0.6rem; border: 1px solid #ddd; text-align: right; }
  th { background: #f5f5f5; text-align: center; }
  td:first-child, th:first-child { text-align: left; }
  .plot { max-width: 100%; margin: 0.5rem 0; border: 1px solid #eee; border-radius: 4px; }
  .disclaimer { background: #f0f0f0; padding: 0.5rem 0.75rem; font-size: 0.8rem;
                color: #666; margin-top: 1.5rem; border-radius: 4px; }
  .segment-bar { display: inline-block; height: 14px; border-radius: 2px; margin-right: 2px; }
</style>
</head>
<body>
<h1>ErgoCheck: {{ assessment }} Assessment</h1>
<p class="meta">{{ date }} | {{ duration_s }}s | {{ resolution }} @ {{ fps }}fps
{% if load_kg > 0 %} | Load: {{ load_kg }}kg{% endif %}
 | Grip: {{ grip }} | Scored {{ frames_scored }}/{{ frames_total }} frames</p>
{% if subject_note %}<p class="meta">{{ subject_note }}</p>{% endif %}

<div class="risk-banner risk-{{ risk_class }}">
  {{ assessment }} Score (p95): {{ reba_p95 }} -- {{ risk_label }}
  <br><small>Action: {{ action }}</small>
</div>

<h2>Score Summary</h2>
<table>
<tr><td>Mean score</td><td>{{ reba_mean }}</td></tr>
<tr><td>Median score</td><td>{{ reba_median }}</td></tr>
<tr><td>95th percentile</td><td>{{ reba_p95 }}</td></tr>
<tr><td>Max score</td><td>{{ reba_max }}</td></tr>
</table>

<h2>Risk Distribution</h2>
<table>
<tr><th>Risk Level</th><th>Frames</th><th>Percentage</th></tr>
{% for row in risk_dist %}
<tr><td>{{ row.level }}</td><td>{{ row.count }}</td><td>{{ row.pct }}%</td></tr>
{% endfor %}
</table>

<h2>Segment Score Breakdown (at p95 frame)</h2>
<table>
<tr><th>Segment</th><th>Score</th><th>Angle</th></tr>
{% for s in segments %}
<tr><td>{{ s.name }}</td><td>{{ s.score }}</td><td>{{ s.angle }}</td></tr>
{% endfor %}
</table>

{% if score_plot %}
<h2>REBA Score Over Time</h2>
<img class="plot" src="data:image/png;base64,{{ score_plot }}" alt="REBA score timeline">
{% endif %}

{% if segment_plot %}
<h2>Segment Scores Over Time</h2>
<img class="plot" src="data:image/png;base64,{{ segment_plot }}" alt="Segment scores">
{% endif %}

<div class="disclaimer">
  Automated ergonomic screening based on 2D pose estimation. Not a substitute for
  a qualified ergonomist's assessment. Scores from side-view video only; twist,
  side-bend, shoulder raise, and wrist deviation require manual observation.
  Load weight and grip quality are user-supplied estimates.
</div>
</body>
</html>
"""


def _plot_reba_timeline(scores_df: pd.DataFrame, fps: float) -> str:
    """Plot REBA scores over time with risk-level color bands."""
    fig, ax = plt.subplots(figsize=(8, 3))
    frames = scores_df["frame_idx"].values
    times = frames / fps
    scores = scores_df["reba_final"].values

    ax.fill_between(times, 0, 1, alpha=0.1, color="#4caf50")
    ax.fill_between(times, 1, 3, alpha=0.1, color="#8bc34a")
    ax.fill_between(times, 3, 7, alpha=0.1, color="#ff9800")
    ax.fill_between(times, 7, 10, alpha=0.1, color="#f44336")
    ax.fill_between(times, 10, 15, alpha=0.1, color="#9c27b0")

    ax.plot(times, scores, color="#1565c0", linewidth=1, alpha=0.8)
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("REBA Score", fontsize=9)
    ax.set_ylim(0, max(scores.max() + 1, 8))
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3)

    risk_labels = [(0.5, "Negligible"), (2, "Low"), (5, "Medium"), (8.5, "High"), (11, "Very High")]
    for y, label in risk_labels:
        if y < ax.get_ylim()[1]:
            ax.text(times[-1] * 1.01, y, label, fontsize=6, va="center", color="#999")

    return _fig_to_base64(fig)


def _plot_segment_scores(scores_df: pd.DataFrame, fps: float) -> str:
    """Stacked area of segment scores over time."""
    fig, ax = plt.subplots(figsize=(8, 3))
    times = scores_df["frame_idx"].values / fps
    segments = ["trunk_score", "neck_score", "legs_score",
                "upper_arm_score", "lower_arm_score", "wrist_score"]
    colors = ["#e53935", "#fb8c00", "#fdd835", "#43a047", "#1e88e5", "#8e24aa"]
    labels = ["Trunk", "Neck", "Legs", "Upper Arm", "Lower Arm", "Wrist"]

    for seg, color, label in zip(segments, colors, labels):
        if seg in scores_df.columns:
            ax.plot(times, scores_df[seg].values, linewidth=1, color=color, label=label, alpha=0.8)

    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Segment Score", fontsize=9)
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3)
    return _fig_to_base64(fig)


def generate_ergo_report(
    scores_df: pd.DataFrame,
    meta: dict,
    output_path: Path,
) -> Path:
    """Generate an ergonomic assessment HTML report."""
    from ergocheck.reba import RiskLevel, compute_reba

    reba_vals = scores_df["reba_final"]
    p95 = int(np.percentile(reba_vals, 95))
    reba_mean = round(float(reba_vals.mean()), 1)
    reba_median = int(np.median(reba_vals))
    reba_max = int(reba_vals.max())

    # Risk level at p95
    if p95 <= 1:
        risk_label, action, risk_class = "Negligible", "None necessary", "negligible"
    elif p95 <= 3:
        risk_label, action, risk_class = "Low", "Change may be needed", "low"
    elif p95 <= 7:
        risk_label, action, risk_class = "Medium", "Further investigate, change soon", "medium"
    elif p95 <= 10:
        risk_label, action, risk_class = "High", "Investigate and implement change", "high"
    else:
        risk_label, action, risk_class = "Very High", "Implement change immediately", "very-high"

    # Risk distribution
    risk_bins = [
        ("Negligible (1)", (reba_vals <= 1).sum()),
        ("Low (2-3)", ((reba_vals >= 2) & (reba_vals <= 3)).sum()),
        ("Medium (4-7)", ((reba_vals >= 4) & (reba_vals <= 7)).sum()),
        ("High (8-10)", ((reba_vals >= 8) & (reba_vals <= 10)).sum()),
        ("Very High (11+)", (reba_vals >= 11).sum()),
    ]
    total = len(reba_vals)
    risk_dist = [
        {"level": level, "count": count, "pct": round(100 * count / total, 1)}
        for level, count in risk_bins
    ]

    # Segment breakdown at p95 frame
    p95_frame = scores_df.iloc[(reba_vals - p95).abs().argmin()]
    segments = [
        {"name": "Trunk", "score": int(p95_frame["trunk_score"]),
         "angle": f"{p95_frame.get('angle_trunk_deg', 0):.0f} deg"},
        {"name": "Neck", "score": int(p95_frame["neck_score"]),
         "angle": f"{p95_frame.get('angle_neck_deg', 0):.0f} deg"},
        {"name": "Legs", "score": int(p95_frame["legs_score"]),
         "angle": f"{p95_frame.get('angle_knee_deg', 0):.0f} deg (knee)"},
        {"name": "Upper Arm", "score": int(p95_frame["upper_arm_score"]),
         "angle": f"{p95_frame.get('angle_upper_arm_deg', 0):.0f} deg"},
        {"name": "Lower Arm", "score": int(p95_frame["lower_arm_score"]),
         "angle": f"{p95_frame.get('angle_lower_arm_deg', 0):.0f} deg"},
        {"name": "Wrist", "score": int(p95_frame["wrist_score"]),
         "angle": f"{p95_frame.get('angle_wrist_deg', 0):.0f} deg"},
    ]

    fps = meta.get("fps", 30)
    score_plot = _plot_reba_timeline(scores_df, fps) if len(scores_df) > 1 else ""
    segment_plot = _plot_segment_scores(scores_df, fps) if len(scores_df) > 1 else ""

    template = Template(ERGO_HTML_TEMPLATE, autoescape=True)
    html = template.render(
        assessment=meta.get("assessment", "REBA"),
        date=meta.get("date", ""),
        duration_s=meta.get("duration_s", 0),
        resolution=meta.get("resolution", ""),
        fps=fps,
        load_kg=meta.get("load_kg", 0),
        grip=meta.get("grip", "good"),
        frames_total=meta.get("frames_total", 0),
        frames_scored=meta.get("frames_scored", 0),
        subject_note=meta.get("subject_note", ""),
        reba_mean=reba_mean,
        reba_median=reba_median,
        reba_p95=p95,
        reba_max=reba_max,
        risk_label=risk_label,
        action=action,
        risk_class=risk_class,
        risk_dist=risk_dist,
        segments=segments,
        score_plot=score_plot,
        segment_plot=segment_plot,
    )

    output_path.write_text(html, encoding="utf-8")
    logger.info("Ergo report -> %s (%.1f KB)", output_path, output_path.stat().st_size / 1e3)
    return output_path


def save_reps_csv(per_rep: list[dict], output_path: Path) -> Path:
    """Save per-rep features to CSV."""
    if not per_rep:
        # Write empty file with headers
        pd.DataFrame().to_csv(output_path, index=False)
        return output_path

    # Flatten flags list to string
    rows = []
    for r in per_rep:
        row = {k: v for k, v in r.items() if k != "flags"}
        row["flags"] = "; ".join(r.get("flags", []))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    logger.info("Reps CSV -> %s", output_path)
    return output_path
