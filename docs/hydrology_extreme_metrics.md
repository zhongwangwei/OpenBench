# High flows, peak timing and inundation overlap

Select the flow metrics for **Streamflow** and **Inundation_CSI** for
**Inundation_Fraction**. In mixed evaluations OpenBench skips each metric
for unrelated variables. The CLI preflight reports incompatible selections,
including peak timing at monthly or annual resolution.

## High-flow quantile bias

**Q95_Bias** and **Q99_Bias** compare the 95th and 99th percentiles of
simulated and observed discharge. These are high-flow **non-exceedance**
percentiles. In a flow-duration curve, Q95 can instead denote the low flow
exceeded 95% of the time.

At each location, keep only timestamps with finite values in both series.
Compute the percentile separately for each series on these common dates.
The percentage bias is

    100 × (simulated percentile − observed percentile) / observed percentile

Positive values indicate overestimation. The result is undefined (NaN) for
fewer than two pairs or a non-positive observed percentile. A single annual
climatology value cannot support this calculation. For the bias in the
sum of flows on observed high-flow dates, use **PBIAS_HF**.

Difference maps for Q95_Bias and Q99_Bias use percentage points (pp).
Default color limits use a robust data range, with colorbar extensions
marking outliers. Explicit limits take precedence.

## Flood-peak timing

Read **PeakTimingError** and **PeakTimingMatchRate** together. The first
reports the mean absolute time difference in days over matched peaks only.
The second is the fraction of independent observed peaks that found a match.
An error of zero with a match rate of 0.25 means only one quarter of observed
events were matched, all at the correct time.

OpenBench applies the following defaults after time alignment.

1. Use at least 30 finite pairs on an increasing, Gregorian-compatible daily
   or subdaily time axis, including 3Hour and 6Hour. Detect local maxima
   within contiguous runs. Missing pairs and gaps longer than 1.5 times the
   median sampling interval break a run. A peak needs neighbours on both sides.
2. Keep positive observed peaks at or above the observed 95th percentile
   of the paired samples. Process the strongest first, keeping observed
   events at least 15 days apart.
3. Match each event to the largest unused simulated local maximum within
   seven days on either side, including the endpoints. For equal heights,
   prefer the closest time, then the earlier peak. Each simulated peak may
   match at most one event.

**There is no minimum simulated peak height.** Even a small local rise can
count as a match. These metrics assess timing only. Check flow magnitude
separately with the quantile biases. The programmatic peak_timing_stats
helper accepts a different observed quantile, event separation and window.

If observed events exist but none match, the match rate is zero and the
timing error is NaN. Both values are NaN if no observed events qualify,
the series is too short or the sampling interval is coarser than daily.

## Inundation critical success index

Supply fractions from 0 to 1. Convert percentages or flooded areas to
fractions first. A cell is wet when the fraction is **strictly greater
than 0.05**. Apply this threshold to both series. OpenBench clips rounding
errors up to 0.000001 beyond the bounds. It excludes missing pairs.

**Temporal CSI** is the NetCDF map. For each pixel, divide the number of
timestamps when both series are wet by the number when either is wet.
A finite pair outside the allowed range invalidates the entire pixel's
temporal score. Pixels with no wet timestamps have undefined CSI (NaN).

**Spatial CSI** is a time series. At each timestamp, divide the area wet
in both fields by the area wet in either field. Exclude out-of-range pairs
only at the affected timestamp. A timestamp with no valid wet area has
undefined CSI. Both inputs must share a regular rectilinear latitude and
longitude grid. Cell areas are weighted by the cosine of latitude. Regrid
projected data and check that footprints, land and water definitions and
time labels agree before comparing the fields.

For gridded Inundation_Fraction evaluations the two additional files are

    metrics/<item>_ref_<ref>_sim_<sim>_Inundation_CSI<vkey>_spatial_timeseries.csv
    metrics/<item>_ref_<ref>_sim_<sim>_Inundation_CSI<vkey>_spatial_summary.csv

The optional vkey suffix matches the NetCDF output. The first CSV gives
spatial CSI and the weights for hits, false alarms, misses and valid cells.
In the summary, **CSI_spatial_mean** gives each defined timestamp equal
weight. **CSI_spatial_pooled** divides total hit weight by total union
weight across time, giving more influence to dates with larger wet areas.

## Comparing simulations

Use the same stations or grid cells and common valid timestamps. A larger
absolute quantile bias or larger peak timing error indicates worse agreement.
Check whether the match rate changed before interpreting a timing improvement.
