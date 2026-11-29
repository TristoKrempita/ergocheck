import json, glob, os
rows = []
for p in sorted(glob.glob("research_out/base/*/metrics.json") + glob.glob("research_out/runs/*/*/metrics.json")):
    rows.append(json.load(open(p)))
print("| clip | frames | metric | raw | savgol | proposed |")
for m in rows:
    g = m["glitch"]
    for k in ("kin_frames", "glitch_frames", "glitch_events", "bone3d_frames", "speed_frames", "angvel_frames", "swap_frames", "vis_gaps_gt5"):
        print(f"| {m['name']} | {m['frames']} | {k} | {g['raw'][k]} | {g['savgol'][k]} | {g['plaus'][k]} |")
print()
for m in rows:
    r = m["reba"]
    print(m["name"], "base", r["base"], "plaus", r["plaus"], "diff", r["frames_diff"], ">=2:", r["frames_diff_ge2"], "risk chg", r["risk_level_changed_frames"],
          "maeAbs", r["mean_abs_diff"], "unflagged", r["unflagged_diff"], "/", r["unflagged_frames"], "aspect", r["aspect_variant"]["frames_diff_vs_plaus"], r["aspect_variant"]["risk_changed"],
          r["aspect_variant"]["stats"], "events", m["events"], m["events_by_kind"], "scoredside", m["events_on_scored_side"], "side", r["side_base"], r["side_plaus"])
