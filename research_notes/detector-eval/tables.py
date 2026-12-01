import json

mp = json.load(open("mp_analysis.json"))
rt = json.load(open("rtm_analysis.json"))
J = ["trunk", "neck", "upper_arm", "lower_arm", "wrist", "knee"]
for g in ("tuning-all", "heldout-camera1", "heldout-camera2"):
    for pl in ("plausibility", "plaus_hybrid_fit"):
        a, b = mp[f"{g}|default|{pl}"], rt[f"{g}|rtm|{pl}"]
        print(f"\n## {g} {pl}  (MP | RTM)  scored {a['scored_frac']:.0%} | {b['scored_frac']:.0%}  post s/frame {a['post_s_per_frame']:.3f} | {b['post_s_per_frame']:.3f}")
        print("joint | MAE mp | MAE rtm | bias mp | bias rtm | cov mp | cov rtm | gross45 mp | gross45 rtm")
        for j in J:
            x, y = a["joints"][j], b["joints"][j]
            print(f"{j} | {x['mae']:.1f} | {y['mae']:.1f} | {x['bias']:+.1f} | {y['bias']:+.1f} | {x['coverage']:.0%} | {y['coverage']:.0%} | {x['gross45']:.1%} | {y['gross45']:.1%}")
        for k in ("reba", "reba_full"):
            x, y = a[k], b[k]
            print(f"{k}: n {x['n']}|{y['n']} bias {x['score_bias']:+.2f}|{y['score_bias']:+.2f} kappa_lin {x['kappa_lin']:.2f}|{y['kappa_lin']:.2f} kappa_quad {x['kappa_quad']:.2f}|{y['kappa_quad']:.2f} exact {x['score_exact']:.0%}|{y['score_exact']:.0%} within1 {x['score_within1']:.0%}|{y['score_within1']:.0%}")
