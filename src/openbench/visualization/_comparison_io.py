"""Shared table inputs for comparison figures."""

import logging
import os

import pandas as pd


def comparison_path(file):
    """Prefer the requested table and fall back to the other CSV/TXT extension."""
    if os.path.exists(file):
        return file
    stem, ext = os.path.splitext(file)
    if ext in (".csv", ".txt"):
        alternate = stem + (".txt" if ext == ".csv" else ".csv")
        if os.path.exists(alternate):
            logging.info("File %s not found, using %s", file, alternate)
            return alternate
    raise FileNotFoundError(f"Neither {file} nor alternative extension found")


def _read_comparison_file(file):
    path = comparison_path(file)
    with open(path, encoding="utf-8-sig") as source:
        separator = "\t" if "\t" in source.readline() else ","
    frame = pd.read_csv(path, sep=separator, header=0)
    frame.index.name = None
    return frame
