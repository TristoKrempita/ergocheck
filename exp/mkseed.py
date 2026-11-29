import json, shutil, glob, os
from common import *
ref = load_lm(TD)
json.dump({str(i): [round(float(ref[322][i, 0]), 4), round(float(ref[322][i, 1]), 4)] for i in range(33)}, open("seed322.json", "w"))
src = os.path.dirname(MP)
if os.path.exists("merge_test"):
    shutil.rmtree("merge_test")
shutil.copytree(src, "merge_test")
print("ok")
