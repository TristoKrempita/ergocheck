"""Export a trained checkpoint (.pt) to the numpy runtime format (.npz): needs the ML venv.

    PYTHONPATH=src formcheck-ml-venv/Scripts/python scripts/export_lifter.py ckpt.pt out.npz [channels]
"""
import sys

import torch

from ergocheck.lift import model as LM

if __name__ == "__main__":
    ch = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    m = LM.Lifter(ch)
    m.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
    LM.export_npz(m, sys.argv[2], {"channels": ch})
    print("wrote", sys.argv[2])
