"""Land cover and climate zone tables shared by heatmaps and reports."""

import json
from io import StringIO

import pandas as pd


def read_groupby_table(path) -> pd.DataFrame:
    """Read class values indexed by statistic and keep sample counts separate."""
    metadata = {}
    with open(path, encoding="utf-8-sig") as source:
        lines = source.readlines()
    while lines and lines[0].startswith("#"):
        key, separator, value = lines.pop(0)[1:].partition(":")
        if separator:
            metadata[key.strip()] = value.strip()

    sep = "\t" if lines and "\t" in lines[0] else ","
    content = "".join(line.rstrip("\t \n\r") + "\n" for line in lines)
    df = pd.read_csv(StringIO(content), sep=sep, index_col=0)
    if len(df.index) and df.index[0] == "FullName":
        # Older tables give class IDs before the full names.
        df = pd.read_csv(StringIO(content), sep=sep, skiprows=1, index_col=0)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    counts = {}
    by_statistic = metadata.pop("n_valid_by_statistic", None)
    if "n_valid" in df.index:
        if df.index[-1] != "n_valid" or list(df.index).count("n_valid") != 1:
            raise ValueError(f"{path}: n_valid must appear once as the final row")
        counts = pd.to_numeric(df.loc["n_valid"], errors="raise").to_dict()
        df = df.drop(index="n_valid")
    df.attrs["metadata"] = metadata
    df.attrs["n_valid"] = counts
    if by_statistic:
        df.attrs["n_valid_by_statistic"] = json.loads(by_statistic)
    return df
