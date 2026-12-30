"""Station IDs are labels: read them as text and match them regardless of zero padding.

Lists written by different tools spell the same station differently
("0000000009463" vs "9463", or an integer NetCDF coordinate). Keeping the
written text preserves leading zeros for output and file names, while
``station_id_key`` lets the two spellings still match.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

_ID_COLUMN_NAMES = frozenset({"id", "site_id", "site", "station_id", "ref_station_id"})
_KEY_COLUMN = "_station_id_key"


def station_id_key(value: Any) -> str:
    """Comparison key: the stripped text, with leading zeros dropped from all-digit IDs."""
    text = str(value).strip()
    if text.isascii() and text.isdigit():
        return text.lstrip("0") or "0"
    return text


def _default_na_values() -> set[str]:
    try:
        from pandas._libs.parsers import STR_NA_VALUES

        return set(STR_NA_VALUES) | {""}
    except Exception:
        return {
            "",
            "#N/A",
            "#N/A N/A",
            "#NA",
            "-1.#IND",
            "-1.#QNAN",
            "-NaN",
            "-nan",
            "1.#IND",
            "1.#QNAN",
            "<NA>",
            "N/A",
            "NA",
            "NULL",
            "NaN",
            "None",
            "n/a",
            "nan",
            "null",
        }


def _as_na_set(value: Any) -> set[Any]:
    if value is None:
        return set()
    if isinstance(value, (str, bytes)):
        return {value}
    if isinstance(value, Iterable):
        return set(value)
    return {value}


def read_station_csv(path, *, extra_id_columns: tuple[str, ...] = (), **kwargs) -> pd.DataFrame:
    """Read a station list or metadata CSV, keeping every ID-like column as literal text.

    Works identically under pandas 2.x and 3.x: literal labels such as ``NA``,
    ``NULL``, and ``NaN`` are preserved in ID columns, while truly empty ID cells
    become ``NaN`` and numeric/other columns keep standard NA parsing.
    """
    extra = {str(col).strip().lower() for col in extra_id_columns}
    id_names = _ID_COLUMN_NAMES | extra
    header_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key not in {"dtype", "na_values", "keep_default_na", "converters", "nrows"}
    }
    columns = pd.read_csv(path, nrows=0, **header_kwargs).columns
    typed = kwargs.get("dtype")
    typed_dict = dict(typed) if isinstance(typed, dict) else {}
    converters = dict(kwargs.pop("converters", None) or {})
    keep_default_na = kwargs.pop("keep_default_na", True)
    id_columns = [
        col
        for col in columns
        if str(col).strip().lower() in id_names and col not in typed_dict and col not in converters
    ]
    if id_columns and bool(keep_default_na):
        default_nas = _default_na_values()
        user_na = kwargs.pop("na_values", None)
        if isinstance(user_na, dict):
            na_values = {
                col: [""]
                if col in id_columns
                else (default_nas | _as_na_set(user_na[col]))
                if col in user_na
                else default_nas
                for col in columns
            }
        else:
            extra_nas = _as_na_set(user_na)
            na_values = {col: [""] if col in id_columns else (default_nas | extra_nas) for col in columns}
        if isinstance(typed, dict):
            kwargs["dtype"] = {**typed_dict, **{col: object for col in id_columns}}
        elif typed is None:
            kwargs["dtype"] = {col: object for col in id_columns}
        return pd.read_csv(path, keep_default_na=False, na_values=na_values, converters=converters, **kwargs)
    return pd.read_csv(path, keep_default_na=keep_default_na, converters=converters, **kwargs)


def merge_on_station_id(left: pd.DataFrame, right: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Inner-join two station tables on ID, matching zero-padded and unpadded IDs.

    The result keeps the left table's ID text, like a plain merge on "ID".
    """
    left = left.assign(**{_KEY_COLUMN: left["ID"].map(station_id_key)})
    right = right.drop(columns="ID").assign(**{_KEY_COLUMN: right["ID"].map(station_id_key)})
    kwargs.setdefault("how", "inner")
    return pd.merge(left, right, on=_KEY_COLUMN, **kwargs).drop(columns=_KEY_COLUMN)
