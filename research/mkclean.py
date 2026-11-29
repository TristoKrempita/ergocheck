import sys, pandas as pd
from ergocheck.clean import clean_landmarks
pd_ = pd.read_parquet(sys.argv[1])
clean_landmarks(pd_).to_parquet(sys.argv[2])
