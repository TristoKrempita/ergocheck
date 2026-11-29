import sys, pandas as pd
ev = pd.read_json(sys.argv[1] + "/events.json")
kinds = sys.argv[2].split(",")
print(ev[ev.kind.isin(kinds)][["start_frame", "end_frame", "part", "kind"]].head(int(sys.argv[3])).to_string())
