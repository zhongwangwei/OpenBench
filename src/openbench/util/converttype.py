from collections.abc import Hashable
from typing import overload

import pandas as pd
import xarray as xr


def time_metadata_fields(data):
    """Numeric interval boundaries must retain their precision until time decoding."""
    fields = {"time_bnds", "time_bounds", "history_window_seconds", "history_window_end_minutes"}
    time = data.coords.get("time")
    if time is not None:
        bounds = time.attrs.get("bounds") or time.encoding.get("bounds")
        if bounds:
            fields.add(bounds)
    return fields


class Convert_Type:
    def __init__(self):
        self.name = "DatasetPreprocessing"
        self.version = "0.1"
        self.release = "0.1"
        self.date = "Apr 2025"
        self.author = "Qingchen Xu / xuqingchen0@gmail.com"

    @staticmethod
    @overload
    def convert_nc(ds: xr.DataArray, *, preserve_coords: bool = False) -> xr.DataArray: ...

    @staticmethod
    @overload
    def convert_nc(ds: xr.Dataset, *, preserve_coords: bool = False) -> xr.Dataset: ...

    @staticmethod
    def convert_nc(ds: xr.DataArray | xr.Dataset, *, preserve_coords: bool = False) -> xr.DataArray | xr.Dataset:
        """Use the evaluation data precision, optionally keeping original grid and time labels."""

        clock_fields = time_metadata_fields(ds)

        def _can_downcast_coord(name: Hashable, coord: xr.DataArray) -> bool:
            # Time coordinates often arrive as numeric float64 before decode;
            # downcasting them to float32 loses sub-daily precision.
            return (
                name not in clock_fields
                and str(name).lower() != "time"
                and coord.dtype.kind == "f"
                and coord.dtype.itemsize == 8
            )

        if isinstance(ds, xr.Dataset):
            ds = ds.copy(deep=False)
            for var in ds.data_vars:
                if var not in clock_fields and ds[var].dtype.kind == "f" and ds[var].dtype.itemsize == 8:
                    ds[var] = ds[var].astype(dtype="float32", casting="same_kind", copy=False)
        elif ds.name not in clock_fields and ds.dtype == "float64":
            ds = ds.astype(dtype="float32", casting="same_kind", copy=False)
        if preserve_coords:
            return ds
        ds = ds.assign_coords(
            {
                coord: ds.coords[coord].astype("float32")
                for coord in ds.coords
                if _can_downcast_coord(coord, ds.coords[coord])
            }
        )
        return ds

    @staticmethod
    def convert_Frame(df: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        if isinstance(df, pd.DataFrame):
            float64_cols = df.select_dtypes(include="float64").columns
            df[float64_cols] = df[float64_cols].astype("float32")
        else:
            if df.dtype == "float64":
                df = df.astype("float32")
        return df
