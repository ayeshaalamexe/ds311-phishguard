"""PhishGuard command-line pipeline.

Examples
--------
python run.py all          # clean -> EDA -> RQ1 -> models -> finalize -> RQ3 -> clusters -> report
python run.py app          # launch the Streamlit app
python run.py test         # run the automated tests
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from src import config as C


def clean(force=True):
    from src.data_loader import prepare
    prepare(force=force)


def features(force=False):
    import pandas as pd
    from src.preprocessing import add_string_features
    df = pd.read_parquet(C.CLEAN_PARQUET)
    add_string_features(df, force=force)


def split(force=True):
    import pandas as pd
    from src.preprocessing import add_string_features, make_group_split, make_splits
    df = add_string_features(pd.read_parquet(C.CLEAN_PARQUET), force=False)
    make_splits(df, force=force)
    make_group_split(df, force=force)


def eda():
    from src.eda import run
    run()


def rq1():
    from src.feature_selection import run
    run()


def train():
    from src.train import run
    run()


def finalize():
    from src.finalize import run
    run()


def rq3():
    from src.adversarial import run
    run()


def cluster():
    from src.clustering import run
    run()


def report():
    from src.report import generate
    generate()


def app():
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
                    "--server.port", "8501"], check=False)


def tests():
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False)


def all_phases():
    clean(force=False)
    features()
    split(force=False)
    eda()
    rq1()
    train()
    finalize()
    rq3()
    cluster()
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PhishGuard pipeline")
    parser.add_argument("command", choices=[
        "clean", "features", "split", "eda", "rq1", "train", "finalize",
        "rq3", "cluster", "report", "app", "test", "all",
    ])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    fn = globals().get(args.command)
    if args.command in ("clean", "features", "split"):
        fn(force=True if args.force else False)
    else:
        fn()
