"""Evaluation variable categories shared by the CLI and GUI."""

from openbench.util.names import canonical_variable_name, normalize_name

WATER_SURFACE_ELEVATION = "Water_Surface_Elevation"
LEGACY_CORRECTED_WSE = "Water_Surface_Elevation_Corrected"


def selection_variable_name(name: str) -> str:
    if normalize_name(name) in (normalize_name(WATER_SURFACE_ELEVATION), normalize_name(LEGACY_CORRECTED_WSE)):
        return WATER_SURFACE_ELEVATION
    return canonical_variable_name(name)


def corrected_wse_source_name(source_name: str) -> str:
    return f"{source_name}_Corrected"


EVALUATION_ITEMS = {
    "Biogeochemical Cycles": [
        "Gross_Primary_Productivity",
        "Net_Primary_Production",
        "Ecosystem_Respiration",
        "Net_Ecosystem_Exchange",
        "Biomass",
        "Leaf_Area_Index",
        "Soil_Carbon",
        "Nitrogen_Fixation",
        "Burned_Area",
        "Methane",
        "Lake_Methane_Emission",
        "Rice_Methane_Emission",
        "Wetland_Methane_Emission",
    ],
    "Water Cycle": [
        "Evapotranspiration",
        "Canopy_Evaporation",
        "Canopy_Transpiration",
        "Soil_Evaporation",
        "Open_Water_Evaporation",
        "Surface_Soil_Moisture",
        "Soil_Moisture_Lev2",
        "Root_Zone_Soil_Moisture",
        "Water_Table_Depth",
        "Terrestrial_Water_Storage_Change",
        "Total_Runoff",
        "Baseflow",
        "Streamflow",
        "River_Water_Level",
        "Inundation_Area",
        "Inundation_Fraction",
        "Inundated_and_Saturated_Wetland_Fraction",
        "Permanent_Water_Fraction",
        "Discharge_For_Sediment",
        "Suspended_Sediment_Concentration",
        "Suspended_Sediment_Load",
        "Snow_Depth",
        "Snow_Cover_Extent",
        "Surface_Snow_Cover_In_Fraction",
        "Snow_Water_Equivalent",
        "Permafrost",
    ],
    "Energy Cycle": [
        "Surface_Downward_SW_Radiation",
        "Surface_Upward_SW_Radiation",
        "Surface_Net_SW_Radiation",
        "Surface_Albedo",
        "Surface_Downward_LW_Radiation",
        "Surface_Upward_LW_Radiation",
        "Surface_Net_LW_Radiation",
        "Net_Radiation",
        "Sensible_Heat",
        "Latent_Heat",
        "Ground_Heat",
        "Surface_Soil_Temperature",
        "Soil_Temperature_5cm",
        "Soil_Temperature_10cm",
        "Soil_Temperature_15cm",
        "Soil_Temperature_20cm",
        "Soil_Temperature_40cm",
        "Root_Zone_Soil_Temperature",
    ],
    "Meteorological Fields": [
        "Surface_Air_Temperature",
        "Diurnal_Min_Temperature",
        "Diurnal_Max_Temperature",
        "Diurnal_Temperature_Range",
        "Surface_Dew_Point_Temperature",
        "Surface_Relative_Humidity",
        "Surface_Specific_Humidity",
        "Vapor_Pressure_Deficit",
        "Surface_Pressure",
        "Sea_Level_Pressure",
        "Surface_Wind_Speed",
        "Surface_Wind_Speed_U10",
        "Surface_Wind_Speed_V10",
        "Surface_Friction_Velocity",
        "Cloud_Cover",
        "Precipitation",
        "Snowfall",
        "Ground_Frost_Frequency",
    ],
    "Human Activities": [
        "Crop_Yield_Corn",
        "Crop_Yield_Rice",
        "Crop_Yield_Soybean",
        "Crop_Yield_Wheat",
        "Rice_Area_Fraction",
        "Total_Irrigation_Amount",
        "Irrigation_Water_Withdrawal",
        "Domestic_Water_Withdrawal",
        "Manufacturing_Water_Withdrawal",
        "Thermoelectric_Water_Withdrawal",
        "Dam_Inflow",
        "Dam_Outflow",
        "Dam_Water_Elevation",
        "Dam_Water_Storage",
        "Urban_Air_Temperature_Min",
        "Urban_Air_Temperature_Max",
        "Urban_Surface_Temperature",
        "Urban_Albedo",
        "Urban_Anthropogenic_Heat_Flux",
        "Urban_Latent_Heat_Flux",
    ],
    "Other": [
        "Lake_Surface_Water_Temperature",
        "Lake_Temperature",
        "Lake_Ice_Fraction_Cover",
        "Lake_Water_Level",
        "Lake_Water_Area",
        "Lake_Water_Volume",
        "Lake_Fraction",
        "Wetland_Fraction",
        "Water_Surface_Elevation",
    ],
}


EVALUATION_CATEGORIES = {
    normalize_name(variable): category for category, variables in EVALUATION_ITEMS.items() for variable in variables
}
