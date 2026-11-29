import json, glob
for p in sorted(glob.glob("research_out/base/*/metrics.json") + glob.glob("research_out/runs/*/*/metrics.json")):
    m = json.load(open(p)); r = m["reba"]
    print(m["name"], "frames", m["frames"], "angle_mae_unflagged", r["unflagged_angle_mae"], "flag_frames", m["flag_frames"],
          "unflagged_diff", r["unflagged_diff"], "/", r["unflagged_frames"], "diff_in_raw_glitch", r["diff_in_raw_glitch_frames"],
          "aspect", r["aspect_variant"]["frames_diff_vs_plaus"], "risk", r["aspect_variant"]["risk_changed"])
