"""J12: fill the candidate cache (detector calls on every rotation of every gap frame) for the benchmark suites.

    python scripts/j12_collect.py tuning:camera1 heldout:camera1 heldout:camera2 ext2:cam0 ext2:cam4 val:camera1 val:camera2
"""
import sys
import time

from ergocheck.bench import runner
from ergocheck.bench import suite as S


def clips_of(spec):
    suite, cam = spec.split(":")
    sub = S.resolve_subset(suite, "full" if suite == "tuning" else suite)
    ds = "comfi" if suite == "ext2" else "andy"
    return S.load_clips(ds, sub, "default", lambda *_: None, cam)


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        t0 = time.time()
        clips = clips_of(spec)
        for c in clips:
            t1 = time.time()
            df, meta = runner.landmarks_for(c, "seeded")
            print(spec, c.id, meta.get("retry"), f"{time.time() - t1:.0f}s", flush=True)
        print(spec, "done", len(clips), f"{time.time() - t0:.0f}s", flush=True)
