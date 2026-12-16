"""Tiny in-memory NetCDF files for the public-record and transfer fixtures."""

from datetime import datetime


def netcdf_bytes(*years: int, label: str = "example") -> bytes:
    from netCDF4 import Dataset, date2num

    ds = Dataset("reference.nc", "w", memory=2048, format="NETCDF3_CLASSIC")
    ds.title = label
    ds.createDimension("time", len(years))
    time = ds.createVariable("time", "i4", ("time",))
    time.units = "days since 1900-01-01"
    if years:
        time[:] = date2num([datetime(year, 1, 1) for year in years], time.units)
    return bytes(ds.close())
