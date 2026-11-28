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

from formcheck.segment import Rep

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

    template = Template(HTML_TEMPLATE)
    html = template.render(
        lift=meta.get("lift", "unknown"),
        date=meta.get("date", ""),
        reps_count=set_feats.get("rep_count", 0),
        duration=meta.get("duration_s", 0),
        load_kg=meta.get("load_kg"),
        rpe=meta.get("rpe"),
        resolution=meta.get("resolution", ""),
        fps=meta.get("fps", 30),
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
