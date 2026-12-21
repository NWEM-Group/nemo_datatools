"""
This script contains functions used in calculating a pH proxy for ocean acidification
along the Washington Olympic Coast. The pH proxy is calculated using a combination of 
temperature, salinity, and dissolved inorganic carbon (DIC) data. 
The functions in this script are designed to process the input data, 
perform necessary calculations, and output the resulting pH values for further analysis.
"""

# Location used for absolute salinity when none is given (Olympic Coast, Washington)
DEFAULT_LONGITUDE = -125.0
DEFAULT_LATITUDE = 48.0


def load_oa_proxies(equation_name: str):

    """
    Load ocean acidification proxy equations from a JSON file.

    Parameters:
    equation_name (str): The name of the equation to load.

    Returns:
    dict: A dictionary containing the equation and its coefficients.
    """

    import json
    import os

    script_dir = os.path.dirname(os.path.abspath(__file__))
    oaproxy_path = os.path.join(script_dir, 'info_jsons', 'oa_proxies.json')

    # Load the JSON file containing the OA proxy equations
    with open(oaproxy_path, 'r') as f:
        oa_proxies = json.load(f)

    # Check if the requested equation exists in the JSON data
    if equation_name not in oa_proxies:
        raise ValueError(f"Equation '{equation_name}' not found in oa_proxies.json")

    return oa_proxies[equation_name]

def calculate_dic_ta_chu2020(T, S, P, DO, lon=DEFAULT_LONGITUDE, lat=DEFAULT_LATITUDE):
    """
    Calculate dissolved inorganic carbon (DIC) based on oxygen (DO), salinity (S), and pressure (P).

    Parameters:
    T (float): Temperature (degrees Celsius)
    S (float): Salinity (psu)
    P (float): Pressure (dbar)
    DO (float): Dissolved oxygen concentration (mg/L)

    This function uses WA shelf OA proxies from Chu et al. 2020 
    to estimate TA and DIC, then using CO2sys to calculate pH.
    (Eqs. 1, 2) use oxygen (μmol kg-1), temperature (degrees C), 
    salinity (psu), and the potential density anomaly (kg m-3-1000)

    Returns:
    DIC (float): Calculated DIC value (umol/kg)
    TA (float): Calculated total alkalinity value (umol/kg)
    """

    import gsw

    # First, calculate the potential density anomaly (sigma0) using the Gibbs SeaWater (GSW) Oceanographic Toolbox
    # Location of the measurements (defaults to the Olympic Coast, Washington)
    SA = gsw.SA_from_SP(S, P, lon, lat)  # Convert practical salinity to absolute salinity
    CT = gsw.CT_from_t(SA, T, P)  # Convert in-situ temperature to conservative temperature
    sigma0 = gsw.sigma0(SA, CT)  # Calculate potential density anomaly

    # Next, convert dissolved oxygen from mg/L to μmol/kg
    DO_mL_L = DO / 1.42903  # Conversion factor from mg/L to mL/L
    DO_umol_L = DO_mL_L * 44.661  # Conversion factor from mL/L to μmol/L
    DO_umol_kg = DO_umol_L * 1000 / (1000+sigma0)

    # Load in the OA proxy equations from the JSON file
    oa_proxy = load_oa_proxies('chu2020')

    # Next use equations 1 and 2 from Chu et al. (2020) to calculate DIC and TA
    TA = (oa_proxy['TA']['coefficients']['a0'] 
          + (oa_proxy['TA']['coefficients']['b1'] * S) 
          + (oa_proxy['TA']['coefficients']['c1'] * T) + (oa_proxy['TA']['coefficients']['d1'] / T))
    DIC = (oa_proxy['DIC']['coefficients']['a0'] 
           + (oa_proxy['DIC']['coefficients']['b1'] * DO_umol_kg) 
           + (oa_proxy['DIC']['coefficients']['c1'] * sigma0))

    return DIC, TA

def calculate_dic_ta_alin2012(T, S, P, DO, lon=DEFAULT_LONGITUDE, lat=DEFAULT_LATITUDE):
    """
    Calculate dissolved inorganic carbon (DIC) and total alkalinity (TA) based on oxygen (DO), salinity (S), and pressure (P) using Alin et al. (2012) equations.

    Calculations follow Alin et. al. 2012 (https://doi.org/10.1029/2011JC007511), noting that these equations are
    developed for the specific conditions of the study region, i.e., Southern California.

    Parameters:
    T (float): Temperature (degrees Celsius)
    S (float): Salinity (psu)
    P (float): Pressure (dbar)
    DO (float): Dissolved oxygen concentration (mg/L)

    Returns:
    DIC (float): Calculated DIC value (umol/kg)
    TA (float): Calculated total alkalinity value (umol/kg)
    """

    import gsw

    # First, calculate the potential density anomaly (sigma0) using the Gibbs SeaWater (GSW) Oceanographic Toolbox
    # Location of the measurements (defaults to the Olympic Coast, Washington)
    SA = gsw.SA_from_SP(S, P, lon, lat)  # Convert practical salinity to absolute salinity
    CT = gsw.CT_from_t(SA, T, P)  # Convert in-situ temperature to conservative temperature
    sigma0 = gsw.sigma0(SA, CT)  # Calculate potential density anomaly

    DO_umol_kg = (44659.6*DO) / ((1000+sigma0)*1.42903)

    # Equations IV and V from Alin et al. (2012) are used to calculate DIC and TA 
    # from oxygen, temperature, salinity, and potential density anomaly.

    DO_ref = 138.46 # umol/kg
    T_ref = 10.28 # degrees C
    S_ref = 33.889 # psu
    sigma0_ref = 26.01 # kg/m3
    
    # TA (Equation IV)
    TA_alpha0 = 2246.67
    TA_alpha1 = -3.70
    TA_alpha2 = 67.69
    TA_alpha3 = -13.28

    TA_est = (TA_alpha0 + TA_alpha1*(T - T_ref) + TA_alpha2*(S - S_ref) + 
              TA_alpha3*((T - T_ref) * (S - S_ref)))

    # DIC (Equation V)
    DIC_alpha0 = 2165.76
    DIC_alpha1 = 80.75
    DIC_alpha2 = -0.45
    DIC_alpha3 = -0.052

    DIC_est = (DIC_alpha0 + DIC_alpha1*(sigma0 - sigma0_ref) + DIC_alpha2*(DO_umol_kg - DO_ref) +
               DIC_alpha3*((sigma0 - sigma0_ref) * (DO_umol_kg - DO_ref)))

    return DIC_est, TA_est

def calculate_dic_ta_alin2026(T, S, P, DO, lon=DEFAULT_LONGITUDE, lat=DEFAULT_LATITUDE):
    """
    Calculate dissolved inorganic carbon (DIC) and total alkalinity (TA) based on oxygen (DO), salinity (S), and pressure (P) using Alin et al. (2012) equations.

    Calculations follow Alin et. al. 2023 (https://doi.org/10.5670/oceanog.2023.216), with updated coefficients, shared
    via email personal communication with the authors.

    Additional information can be found here:
    https://www.ncei.noaa.gov/access/ocean-carbon-acidification-data-system/oceans/SalishCruises_DataProduct.html

    Parameters:
    T (float): Temperature (degrees Celsius)
    S (float): Salinity (psu)
    P (float): Pressure (dbar)
    DO (float): Dissolved oxygen concentration (mg/L)

    Returns:
    DIC (float): Calculated DIC value (umol/kg)
    TA (float): Calculated total alkalinity value (umol/kg)


    """

    import gsw

    # First, calculate the potential density anomaly (sigma0) using the Gibbs SeaWater (GSW) Oceanographic Toolbox
    # Location of the measurements (defaults to the Olympic Coast, Washington)
    SA = gsw.SA_from_SP(S, P, lon, lat)  # Convert practical salinity to absolute salinity
    CT = gsw.CT_from_t(SA, T, P)  # Convert in-situ temperature to conservative temperature
    sigma0 = gsw.sigma0(SA, CT)  # Calculate potential density anomaly

    DO_umol_kg = (44659.6*DO) / ((1000+sigma0)*1.42903)

    # Calculate the inverse of temperature and temperature squared for use in the equations
    invT = 1 / T
    T2 = T * T

    # Load in the OA proxy equations from the JSON file
    oa_proxy = load_oa_proxies('alin2026')

    # Using the coefficients from the JSON file, calculate TA and DIC based on the provided equations
    TA = (oa_proxy['TA']['coefficients']['a0'] 
          + (oa_proxy['TA']['coefficients']['b1'] * S) + (oa_proxy['TA']['coefficients']['c1'] * T))
    DIC = (oa_proxy['DIC']['coefficients']['a0'] 
           + (oa_proxy['DIC']['coefficients']['b1'] * DO_umol_kg) + (oa_proxy['DIC']['coefficients']['c1'] * sigma0)) 

    arag_sat = (oa_proxy['aragonite']['coefficients']['a0'] 
                + (oa_proxy['aragonite']['coefficients']['b1'] * T) 
                + (oa_proxy['aragonite']['coefficients']['c1'] * DO_umol_kg) 
                + (oa_proxy['aragonite']['coefficients']['b2'] * invT) 
                + (oa_proxy['aragonite']['coefficients']['c2'] * T2))
    pCO2 = (oa_proxy['pCO2']['coefficients']['a0'] 
            + (oa_proxy['pCO2']['coefficients']['b1'] * DO_umol_kg) 
            + (oa_proxy['pCO2']['coefficients']['c1'] * S))
    pH_total = (oa_proxy['pH_total']['coefficients']['a0'] 
                + (oa_proxy['pH_total']['coefficients']['b1'] * DO_umol_kg) 
                + (oa_proxy['pH_total']['coefficients']['c1'] * T))

    return DIC, TA, arag_sat, pCO2, pH_total

def calculate_OA_proxies(DIC, TA, T, S, P):

    """
    Inputs:
        DIC (float): Dissolved Inorganic Carbon (μmol/kg)
        TA (float): Total Alkalinity (μmol/kg)
        T (float): Temperature (degrees Celsius)
        S (float): Salinity (psu)
        P (float): Pressure (dbar)

    Calculate ocean acidification proxies (pH, Omega-calcite, Omega-aragonite, pCO2)
    using the PyCO2SYS library.
    
    This uses data taken from the Olympic Peninsula, Washington,
    and used DIC and TA proxies calculated as following Chu et al (2020).

    Returns:
        pH (float): Calculated pH value (total scale)
        saturation_calcite (float): Calcite saturation state
        saturation_aragonite (float): Aragonite saturation state
        pCO2 (float): Partial pressure of CO2 (μatm)
    """

    import PyCO2SYS as pyco2

    # Build the keyword arguments for the PyCO2SYS function
    # The parameters are set according to the PyCO2SYS documentation, 
    # where par_types are: 
    # 1: Total Alkalinity (TA)
    # 2: Dissolved Inorganic Carbon (DIC)
    # 3: pH (total scale)
    # 4: pCO2 (micro-atmospheres)
    # 5: Fugacity of CO2 (micro-atmospheres)
    # 6: Carbonate Ion Concentration (micromol/kg)
    # 7: Bicarbonate Ion Concentration (micromol/kg)
    # 8: Aqueous CO2 (micromol/kg)
    # 9: Dry mole fraction of CO2 (micromol/kg)
    # 10: Calcite Saturation State (--)
    # 11: Aragonite Saturation State (--)

    # Options:
    # Carbonic acid constants (opt_k_carbonic):
    #    10: Lueker et al. 2000
    #    15: Waters et al. 2014
    # Bisulfate constants (opt_k_bisulfate):
    #    1: Dickson 1990
    # Total borate constants (opt_total_borate):
    #    1: Uppström 1974
    # Fluoride constants (opt_k_fluoride):
    #    1: Dickson and Riley 1979
    #    2: Perez and Fraga 1987

    # Assumed values for additional nutrients
    # total_silicate = 20.0  # μmol/kg
    # total_phosphate = 2.0  # μmol/kg

    import numpy as np

    co2_settings = load_oa_proxies('co2sys_settings')

    # PyCO2SYS rejects the whole calculation if any value is out of range
    # (e.g. a negative DIC from a bad oxygen or salinity sample), so only
    # physically valid samples are passed to it; the rest come back as NaN.
    DIC, TA, T, S, P = np.broadcast_arrays(*(np.atleast_1d(np.asarray(values, dtype=float))
                                             for values in (DIC, TA, T, S, P)))
    valid = (np.isfinite(DIC) & np.isfinite(TA) & np.isfinite(T) & np.isfinite(S) & np.isfinite(P)
             & (DIC > 0) & (TA > 0) & (S > 0) & (P >= -10))
    outputs = [np.full(DIC.shape, np.nan) for _ in range(4)]
    if not valid.any():
        return tuple(outputs)

    pyco2_kws = dict(
        par1=TA[valid],
        par2=DIC[valid],
        par1_type=1,
        par2_type=2,
        temperature=T[valid],
        salinity=S[valid],
        pressure=P[valid],
        total_silicate=co2_settings['total_silicate'],  # μmol/kg
        total_phosphate=co2_settings['total_phosphate'],  # μmol/kg
        total_ammonia=co2_settings['total_ammonia'],  # μmol/kg
        total_sulfide=co2_settings['total_sulfide'],  # μmol/kg
        opt_pH_scale=co2_settings['opt_pH_scale'], #Total pH scale
        opt_k_carbonic=co2_settings['opt_k_carbonic'], # Use Lueker et al. 2000 constants for carbonic acid
        opt_k_bisulfate=co2_settings['opt_k_bisulfate'], # Use Dickson 1990 constants for bisulfate
        opt_total_borate=co2_settings['opt_total_borate'], # Use Uppström 1974 constants for total borate
        opt_k_fluoride=co2_settings['opt_k_fluoride'] # Use Dickson and Riley 1979 constants for fluoride
    )

    # Call the PyCO2SYS function to calculate the ocean acidification proxies
    results = pyco2.sys(**pyco2_kws)

    # Extract the relevant results from the PyCO2SYS output
    for output, key in zip(outputs, ['pH_total', 'saturation_calcite', 'saturation_aragonite', 'pCO2']):
        output[valid] = results[key]
    pH, saturation_calcite, saturation_aragonite, pCO2 = outputs

    return pH, saturation_calcite, saturation_aragonite, pCO2


# Human-readable meanings of the PyCO2SYS option codes (PyCO2SYS v1.8)
_CO2SYS_OPTION_DESCRIPTIONS = {
    'opt_pH_scale': {
        1: 'Total scale', 2: 'Seawater scale', 3: 'Free scale', 4: 'NBS scale'},
    'opt_k_carbonic': {
        1: 'Roy et al. (1993)', 2: 'Goyet and Poisson (1989)',
        3: 'Hansson (1973) refit by Dickson and Millero (1987)',
        4: 'Mehrbach et al. (1973) refit by Dickson and Millero (1987)',
        5: 'Hansson (1973) and Mehrbach et al. (1973) refit by Dickson and Millero (1987)',
        6: 'GEOSECS (Mehrbach et al., 1973)', 7: 'Peng et al. (1987)',
        8: 'Millero (1979), pure water', 9: 'Cai and Wang (1998)',
        10: 'Lueker et al. (2000)', 11: 'Mojica Prieto and Millero (2002)',
        12: 'Millero et al. (2002)', 13: 'Millero et al. (2006)', 14: 'Millero (2010)',
        15: 'Waters, Millero and Woosley (2014)', 16: 'Sulpis et al. (2020)',
        17: 'Schockman and Byrne (2021)', 18: 'Papadimitriou et al. (2018)'},
    'opt_k_bisulfate': {
        1: 'Dickson (1990)', 2: 'Khoo et al. (1977)', 3: 'Waters and Millero (2013)'},
    'opt_total_borate': {
        1: 'Uppstrom (1974)', 2: 'Lee et al. (2010)', 3: 'Kulinski et al. (2018)'},
    'opt_k_fluoride': {
        1: 'Dickson and Riley (1979)', 2: 'Perez and Fraga (1987)'},
}


def co2sys_settings_attributes(co2_settings: dict):
    """
    Build netCDF global attributes describing the PyCO2SYS settings.

    Each setting is written as 'co2sys_<key>' with its value. Option codes
    also get a 'co2sys_<key>_description' attribute giving the method, and
    nutrient totals are flagged as assumed constants in umol/kg.

    Returns:
    dict: attribute name -> value
    """

    import PyCO2SYS as pyco2

    attrs = {'co2sys_package': 'PyCO2SYS v' + pyco2.__version__
                               + ' (https://doi.org/10.5281/zenodo.3744275)'}
    for key, value in co2_settings.items():
        attrs['co2sys_' + key] = value
        if key in _CO2SYS_OPTION_DESCRIPTIONS:
            attrs['co2sys_' + key + '_description'] = \
                _CO2SYS_OPTION_DESCRIPTIONS[key].get(value, 'unknown option code')
        elif key.startswith('total_'):
            attrs['co2sys_' + key + '_description'] = \
                'umol/kg; assumed constant value, not measured'
    return attrs


# Output column names of calculate_proxies, in the order they are written
PROXY_COLUMNS = ['DIC_proxy', 'TA_proxy', 'pH_proxy', 'saturation_calcite_proxy',
                 'saturation_aragonite_proxy', 'pCO2_proxy']


def calculate_proxies(T, S, P, DO, method='alin2026', use_co2sys=True,
                      lon=DEFAULT_LONGITUDE, lat=DEFAULT_LATITUDE):
    """
    Calculate the carbonate-system proxies from CTD-O data.

    Parameters:
    T, S, P, DO: array-likes of temperature (deg C), practical salinity,
                 pressure (dbar) and dissolved oxygen (mg/L)
    method:      'alin2026' (regressions for DIC, TA, aragonite, pCO2 and pH)
                 or 'chu2020' (regressions for DIC and TA only)
    use_co2sys:  for 'alin2026', calculate pH, the saturation states and pCO2
                 from DIC and TA with PyCO2SYS instead of the regressions.
                 'chu2020' always uses PyCO2SYS for them.
    lon, lat:    position of the measurements

    Returns:
    (proxies, proxyinfo): proxies is a dict of PROXY_COLUMNS -> numpy array;
    proxyinfo is the method's entry from oa_proxies.json, without the
    equations of any variable that was calculated with PyCO2SYS instead.
    """

    import numpy as np

    T, S, P, DO = (np.asarray(values, dtype=float) for values in (T, S, P, DO))
    proxyinfo = load_oa_proxies(method)

    if method == 'chu2020':
        DIC, TA = calculate_dic_ta_chu2020(T, S, P, DO, lon=lon, lat=lat)
        pH, saturation_calcite, saturation_aragonite, pCO2 = calculate_OA_proxies(DIC, TA, T, S, P)
    elif method == 'alin2026':
        DIC, TA, saturation_aragonite, pCO2, pH = calculate_dic_ta_alin2026(T, S, P, DO, lon=lon, lat=lat)
        if use_co2sys:
            pH, saturation_calcite, saturation_aragonite, pCO2 = calculate_OA_proxies(DIC, TA, T, S, P)
            # These were calculated with PyCO2SYS, not the Alin et al. regressions
            for key in ['aragonite', 'pCO2', 'pH_total']:
                proxyinfo.pop(key, None)
        else:
            _, saturation_calcite, _, _ = calculate_OA_proxies(DIC, TA, T, S, P)
    else:
        raise ValueError(f"Unknown OA proxy method '{method}'. Use 'alin2026' or 'chu2020'.")

    values = [DIC, TA, pH, saturation_calcite, saturation_aragonite, pCO2]
    proxies = {name: np.asarray(value, dtype=float) for name, value in zip(PROXY_COLUMNS, values)}
    return proxies, proxyinfo


# netCDF variables for the proxies:
# (column, variable name, standard name, description, units, oa_proxies.json key)
_PROXY_NETCDF_VARIABLES = [
    ('DIC_proxy', 'dissolved_inorganic_carbon_in_sea_water_proxy',
     'mole_concentration_of_dissolved_inorganic_carbon_in_sea_water',
     'Proxy of the concentration of dissolved inorganic carbon in water. ', 'umol * kg-1', 'DIC'),
    ('TA_proxy', 'total_alkalinity_proxy',
     'mole_concentration_of_total_alkalinity_in_sea_water',
     'Proxy of the total alkalinity in water. ', 'umol * kg-1', 'TA'),
    ('pH_proxy', 'sea_water_ph_reported_on_total_scale_proxy',
     'sea_water_ph_reported_on_total_scale',
     'Proxy of the sea water pH reported on the total scale. ', '1', 'pH_total'),
    ('saturation_calcite_proxy', 'saturation_state_of_calcite_proxy',
     'saturation_state_of_calcite',
     'Proxy of the saturation state of calcite. ', '1', 'calcite'),
    ('saturation_aragonite_proxy', 'saturation_state_of_aragonite_proxy',
     'saturation_state_of_aragonite',
     'Proxy of the saturation state of aragonite. ', '1', 'aragonite'),
    ('pCO2_proxy', 'partial_pressure_of_carbon_dioxide_in_sea_water_proxy',
     'partial_pressure_of_carbon_dioxide_in_sea_water',
     'Proxy of the partial pressure of carbon dioxide in sea water. ', 'uatm', 'pCO2'),
]

# Citation for values calculated with PyCO2SYS rather than a regression
_PYCO2SYS_CITATION_DOI = 'https://doi.org/10.5194/gmd-15-15-2022'


def write_proxy_netcdf_variables(dataset, info, data_df, fillVal):
    """
    Write the proxy variables and their global attributes to an open
    netCDF4 Dataset that already has a 'time' dimension.

    info needs 'oa_proxy' (proxyinfo from calculate_proxies) and may have
    'oa_proxy_method' and 'co2sys_settings'. data_df holds the
    PROXY_COLUMNS, one row per time.
    """

    proxyinfo = info['oa_proxy']

    dataset.carbonate_proxy_citations = proxyinfo['citation']
    dataset.carbonate_proxy_method = info.get('oa_proxy_method', '')
    dataset.setncatts(co2sys_settings_attributes(info.get('co2sys_settings', {})))

    def join_items(items):
        return '; '.join(f'{key}: {value}' for key, value in items.items())

    for column, name, standard_name, description, units, proxy_key in _PROXY_NETCDF_VARIABLES:
        variable = dataset.createVariable(name, 'f8', ('time',))
        variable.long_name = name
        variable.standard_name = standard_name
        variable.description = description + proxyinfo['citation']
        variable.units = units
        if proxy_key in proxyinfo:
            variable.method_citation_doi = proxyinfo[proxy_key]['citation_doi']
            variable.proxy_equation_form = proxyinfo[proxy_key]['equation']
            variable.proxy_equation_variables = join_items(proxyinfo[proxy_key]['variables'])
            variable.proxy_equation_coefficients = join_items(proxyinfo[proxy_key]['coefficients'])
        else:
            variable.method_citation_doi = _PYCO2SYS_CITATION_DOI
        variable.missing_value = fillVal
        variable[:] = data_df[column].fillna(fillVal).to_numpy().squeeze()
