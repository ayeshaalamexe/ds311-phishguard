import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C
from src.url_features import FEATURE_NAMES

parts = []
for n in ("train", "val", "test"):
    d = pd.read_parquet(C.DATA_SPLITS / f"{n}.parquet")
    parts.append(d[["URL"] + FEATURE_NAMES])
full = pd.concat(parts, ignore_index=True)
idx = pd.read_csv(C.SPLIT_INDICES)
m = full.merge(idx[["row_id", "URL"]], on="URL", how="left", validate="one_to_one")
assert m["row_id"].notna().all(), m["row_id"].isna().sum()
m = m.sort_values("row_id")[["URL"] + FEATURE_NAMES].reset_index(drop=True)
assert len(m) == 235_370
m.to_parquet(C.STRING_FEATURES_PARQUET, index=False, compression="zstd")
print(m.shape, m["URL"].nunique(), m.isna().sum().sum())
