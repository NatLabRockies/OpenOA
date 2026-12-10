# Energy-Based Availability Overview

## Calculation

(PBA) Availability = Actual Production / (Actual Production + Lost Production)

Lost production can be broken down to the following categories:

- downtime (turbine issues)
- repair time
- maintenance time

Excluded from lost production, but important to consider:

- line out time (utility issues)
- operator intervention
- external curtailment
- customer stoppage
- wind direction curtailment

(TUH) Turbine Unavailable Hours = sum of all turbine lost production time during time period (h)
(EOH) Equivalent Operating Hours = Total Survey Time (h) - TUH
(EPR) Equivalent Production = Total Production (kWh) / EOH
(LP_T) Lost Production per Turbine = TUH_T * EPR
(LP_OP) Operating Period Lost Production = sum of all LP_T

Other considerations:

- skip timesteps where data quality in bad
  - turbine not reporting wind speed or power
  - turbine reporting power but not WS
  - no site reporting


## Reference Energy

Options:

- neighboring turbine based one of the following:
  - likely borrow methodologies from the wake loss to determine similar turbines in terms of wake/elevation/site conditions
  - nearest neighbors model for energy production under normal operating conditions to determine best proxies
- TIE output based on current conditions
  - might require some reconfiguring of the TIE model to make usable for generation
  - likely requires integration of status codes
- historical power curve from nacelle wind speed and direction
  - simplest approach
- average of neighboring turbines
  - lacking specificity of current and site conditions
