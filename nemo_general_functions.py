
################################
# ERDDAP Data Access Functions #
################################
def get_erddap_data(erddap_url, dataset, data_protocol="griddap", 
                    variables=None, constraints=None, timeout_maxretries=5):

    from erddapy import ERDDAP
    import time

    """
    Function: get_erddap_data
    This function uses the erddapy python library to access data from ERDDAP servers,
    and to return it to users in convenient formats for python users.
    Data can be pulled from "tabledap" or "griddap" formats, with different
    output types, depending on the dap type.
    
    Inputs:
    erddap_url    - The url address of the erddap server to pull data from
    variables     - The selected variables within the dataset.
    data_protocol - The erddap data protocol for the chosen dataset.
                    Options include "tabledap" or "griddap"
                    The default option is given as "griddap"
    dataset       - The ID for the relevant dataset on the erddap server
                    If no variables are given, it is assumed that all variables
                    will be pulled.
    constraints   - These are set by the user to help restrict the data pull
                    to only the area and timeframe of interest.
                    If no constraints are given, all data in a dataset is pulled.
                    Constraints should be given as a dictionary, where
                    each entry is a bound and/or selection of a specific axis variable
                    Exs. {"longitude<=": "min(longitude)+10", "longitude>=": "0"}
                         {"longitude=": "140", "time>=": "max(time)-30"}
    
    Outputs:
    erddap_data   - This variable contains the pulled data from the erddap server.
                    If the data_protocol is "griddap",  then erddap_data is an xarray dataset
                    If the data_protocol is "tabledap", then erddap_data is a pandas dataframe
    """
    
    
    ############################################
    # Set-up the connection to the ERDDAP server
    ############################################
    
    # Initialize a variable to store the data from ERDDAP
    erddap_data = None
    
    # Connect to the erddap server
    e = ERDDAP(server=erddap_url, protocol=data_protocol, response='csv')
    
    # Identify the dataset of interest
    e.dataset_id = dataset
    
    
    #########################################
    # Pull the data, based upon protocol type
    #########################################
    
    download_attempt = 0
    
    # GRIDDAP Protocol
    if data_protocol == "griddap":
        
        # Initialize the connection
        e.griddap_initialize()

        # Update the constraints
        if constraints is not None:
            e_constraints = e.constraints if e.constraints is not None else {}
            for key, value in constraints.items():
                e_constraints[key] = value
            e.constraints = e_constraints
            
        # Update the selection of the variables
        if variables is not None:
            e.variables = variables

        while download_attempt < timeout_maxretries:
            try:
                erddap_data = e.to_xarray()
                download_attempt = timeout_maxretries
            except Exception as error_msg:
                print('Connection error: ')
                print(error_msg)
                errors = error_msg
                if 'message="Not Found: Your query produced no matching results.' in errors.args[0]:
                    download_attempt = timeout_maxretries
                    erddap_data = None
                elif 'message="Not Found: Currently unknown datasetID=' in errors.args[0]:
                    download_attempt = timeout_maxretries
                    erddap_data = None
                else:
                    download_attempt = download_attempt + 1
                    print('   ...Download attempt #' + str(download_attempt) + ' timed out. Wait 10 seconds and try again.')
                    erddap_data = None
                    time.sleep(10)
    
    # TABLEDAP Protocol
    elif data_protocol == "tabledap":

        # Update the constraints
        if constraints is not None:
            e_constraints = e.constraints if e.constraints is not None else {}
            for key, value in constraints.items():
                e_constraints[key] = value
            e.constraints = e_constraints
            
        # Update the selection of the variables
        if variables is not None:
            e.variables = variables

        while download_attempt < timeout_maxretries:
            try:
                erddap_data = e.to_pandas()
                download_attempt = timeout_maxretries
            except Exception as error_msg:
                print('Connection error: ')
                print(error_msg)
                errors = error_msg
                if 'message="Not Found: Your query produced no matching results.' in errors.args[0]:
                    download_attempt = timeout_maxretries
                    erddap_data = None
                elif 'message="Not Found: Currently unknown datasetID=' in errors.args[0]:
                    download_attempt = timeout_maxretries
                    erddap_data = None
                else:
                    download_attempt = download_attempt + 1
                    erddap_data = None
                    print('   ...Download attempt #' + str(download_attempt) + ' timed out. Wait 10 seconds and try again.')
                    time.sleep(10)
    
            
    # Invalid protocol given
    else:
        print('Invalid ERDDAP protocol. Given protocol is: ' + data_protocol)
        print('Valid protocols include "griddap" or "tabledap". Please restart and try again with a valid protocol')
        erddap_data = None
    
    
    #############################
    return erddap_data


#############################################
# Buoy and instrument information functions #
#############################################

def get_mpkpaths(buoy_name, status=None):

    import os
    import json
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pathdirs_path = os.path.join(script_dir, 'info_jsons', 'pathdirs.json')
    
    with open(pathdirs_path, 'r') as f:
        pathdirs_info = json.load(f)

    basedir = pathdirs_info.get('basedir')
    datadir = pathdirs_info.get('mpk_path')
    savedir = pathdirs_info.get('mpk_output')

    return basedir, datadir, savedir


def _read_cnv_with_corrected_nvalues(filepath, sb_id):
    """
    Read a .cnv whose '# nvalues' header doesn't match its data lines, via a
    temporary copy with the header corrected. Re-raises the original error
    when the count is not the problem.
    """

    import os
    import re
    import tempfile

    with open(filepath, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
    end_index = next((ii for ii, line in enumerate(lines) if line.startswith('*END*')), None)
    n_data = sum(1 for line in lines[end_index + 1:] if line.strip()) if end_index is not None else None
    header_index = next((ii for ii, line in enumerate(lines) if re.match(r'#\s*nvalues\s*=', line)), None)
    if n_data is None or header_index is None:
        raise
    n_header = int(lines[header_index].split('=')[1].split()[0])
    if n_header == n_data:
        raise

    print(f'   {os.path.basename(filepath)}: header says {n_header} values but the file has '
          f'{n_data} data lines; reading with the count corrected.')
    lines[header_index] = f'# nvalues = {n_data}\n'
    fd, tmp_path = tempfile.mkstemp(suffix='.cnv')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.writelines(lines)
        return sb_id.cnv_to_instrument_data(filepath=tmp_path)
    finally:
        os.remove(tmp_path)


def read_seabird_cnv(filepath):
    """
    Read a Sea-Bird .cnv file with seabirdscientific, on either its 2.x or
    3.x API. Returns an object with the 2.x InstrumentData interface the
    instrument readers use:

        measurements[name].description / .units   per CNV column (e.g. 'tv290C')
        _to_dataframe()                             one column per CNV column
        interval_s                                  sample interval (s)
        start_time                                  datetime of the first sample

    seabirdscientific 3.x returns an xarray Dataset instead (variable attrs
    long_name/units; global attrs sample_interval/start_time), which is
    wrapped here.
    """

    import datetime
    from types import SimpleNamespace
    import pandas as pd
    import seabirdscientific.instrument_data as sb_id

    try:
        inst_data = sb_id.cnv_to_instrument_data(filepath=filepath)
    except ValueError:
        # seabirdscientific 3.x fails when the header's nvalues doesn't match
        # the number of data lines (e.g. a file trimmed by hand); 2.x
        # tolerated it. Retry on a temporary copy with nvalues corrected.
        inst_data = _read_cnv_with_corrected_nvalues(filepath, sb_id)
    if hasattr(inst_data, 'measurements'):
        return inst_data  # seabirdscientific 2.x

    dataset = inst_data
    measurements = {
        name: SimpleNamespace(label=name,
                              description=str(dataset[name].attrs.get('long_name', '')),
                              units=str(dataset[name].attrs.get('units', '')))
        for name in dataset.data_vars
    }
    start_time = dataset.attrs.get('start_time')
    if start_time is not None and not isinstance(start_time, datetime.datetime):
        start_time = pd.Timestamp(str(start_time)).to_pydatetime()
    interval = dataset.attrs.get('sample_interval')

    def to_dataframe():
        return pd.DataFrame({name: dataset[name].values for name in dataset.data_vars})

    return SimpleNamespace(measurements=measurements,
                           _to_dataframe=to_dataframe,
                           interval_s=float(interval) if interval is not None else None,
                           start_time=start_time)


def get_datalocations(buoy_name, deployment_name, inst_type, status=None):

    import os
    import json
    
    if inst_type not in ['ctd', 'adcp']:
        print('Invalid instrument type:', inst_type)
        return None, None
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pathdirs_path = os.path.join(script_dir, 'info_jsons', 'pathdirs.json')
    
    with open(pathdirs_path, 'r') as f:
        pathdirs_info = json.load(f)
    
    datadir = pathdirs_info.get('data_basedir')
    savedir = pathdirs_info.get('data_savedir')


    if datadir is None or savedir is None:
        raise KeyError("'data_basedir' and 'data_savedir' are required in info_jsons/pathdirs.json")


    if status is not None:
        status_norm = str(status).strip().lower()
        if status_norm == 'recovered':
                if buoy_name == 'chaba':
                    datadir = os.path.join(datadir, 'chaba', deployment_name)
                    savedir = os.path.join(savedir, 'chaba', deployment_name, inst_type)
                elif buoy_name == 'nemoss':
                    datadir = os.path.join(datadir, 'nemoss', deployment_name)
                    savedir = os.path.join(savedir, 'nemoss', deployment_name, inst_type)

                if not(os.path.exists(savedir)):
                    print(f"Creating directory for saving data: {savedir}")
                    os.makedirs(savedir, exist_ok=True)
    
    return datadir, savedir

def get_deployment_info(buoy_designation, basedir):
    import os
    import json
    
    depinfo_path = os.path.join(basedir, 'info_jsons', 'deployments', 
                                buoy_designation.lower() + '_deployments.json')
    with open(depinfo_path, 'r') as file:
        depinfo = json.load(file)
    
    return depinfo

def get_info_json():

    import os
    import json
    
    curdir = os.path.dirname(__file__)
    infojson_dir = os.path.join(curdir, 'info_jsons')
    if not(os.path.exists(infojson_dir)):
        print('Unable to find the info_jsons directory,\nwhich contains the json of processing path directories.')
        print('Path of interest: ' + infojson_dir)
        print('Ensure that the info_jsons directory exists and\ncontains the "pathdirs.json",and try again.')
        return None
    
    infojson_file = 'pathdirs.json'
    if not(os.path.exists(os.path.join(infojson_dir, infojson_file))):
        print('Unable to find the "pathdirs.json" file,\nwhich contains the json of processing path directories.')
        print('Path of interest: ' + infojson_dir)
        print('Ensure that the info_jsons directory exists and\ncontains the "pathdirs.json", and try again.')
        return None
    
    with open(os.path.join(infojson_dir, infojson_file), 'r') as file:
        infodict = json.load(file)
        
    return infodict

def load_deployment_starts(buoy_designation, depdir, startDate=None, endDate=None):
    
    dep_file = buoy_designation.lower() + '_deployments.json'
    with open(os.path.join(depdir, dep_file),'r') as f:
        dep_info = json.load(f)

    if startDate is None and endDate is None:
        nemo_deps = [dep_info['deployments'][dep] for dep in dep_info['deployments'] 
                     if dep_info['deployments'][dep]['status'] == 'realtime']
    else:
        nemo_deps = [dep_info['deployments'][dep] for dep in dep_info['deployments']]
        if startDate is not None:
            nemo_deps = [nemo_dep for nemo_dep in nemo_deps 
                        if (datetime.datetime.strptime(nemo_dep['start'],'%Y-%m-%dT%H:%M:%SZ') >= startDate)]
        if endDate is not None:
            nemo_deps = [nemo_dep for nemo_dep in nemo_deps 
                        if (nemo_dep['end'] is None or 
                            datetime.datetime.strptime(nemo_dep['end'],'%Y-%m-%dT%H:%M:%SZ') <= endDate)]
                         

    dep_starts = [datetime.datetime.strptime(dep['start'],'%Y-%m-%dT%H:%M:%SZ')
                  for dep in nemo_deps]
    dep_ends = [datetime.datetime.strptime(dep['end'],'%Y-%m-%dT%H:%M:%SZ') 
                if dep['end'] is not None else datetime.datetime.now()+datetime.timedelta(days=1)
                 for dep in nemo_deps]
    
    return nemo_deps, dep_starts, dep_ends


#################################
# Time conversion functions     #
#################################
def round_seconds(dt):
    if dt.microsecond > 5e6:
        dt += dt.timedelta(seconds=1)
    return dt.replace(microsecond=0)


def datetime_toordinal_withseconds(origdate):
    
    import numpy as np
    import datetime
    
    year = origdate.year
    month = origdate.month
    day = origdate.day
    hour = origdate.hour
    minute = origdate.minute
    second = origdate.second
    microsec = origdate.microsecond
    
    return (datetime.datetime.toordinal(datetime.datetime(year,month,day)) +
            (hour + (minute + (second + (microsec/1e6))/60)/60)/24)


# %%


def datetime_fromordinal_withseconds(origdate):
    
    import datetime
    import numpy as np
    
    # Take the base integer value, and use this to create a base datetime object
    floordate = int(origdate)
    basedate = datetime.datetime.fromordinal(floordate)
    
    # Convert the remaining datevalue above the floor date to hours
    remhours = 24*(origdate - floordate)
    # Take the base integer value, and use this as the number of hours
    hours = int(remhours)
    
    # Convert the remaining datevalue above the floor hours to minutes
    remminutes = 60*(remhours - hours)
    # Take the base integer value, and use this as the number of minutes
    minutes = int(remminutes)
    
    # Convert the remaining datevalue above the floor minutes to seconds
    remseconds = 60*(remminutes - minutes)
    # Take the base integer value, and use this as the number of seconds
    seconds = int(remseconds)
    
    # Count the number of remaining microseconds
    # Note, original data precision limits this
    # to increments of 10 microseconds accuracy
    rem_parseconds = int(np.round(100000*(remseconds - seconds))*10)
    
    # Create a datetime object using the derived values
    finaltime = datetime.datetime(basedate.year, basedate.month, basedate.day,
                                  hours, minutes, seconds)
    finaltime = finaltime + datetime.timedelta(microseconds=rem_parseconds)
    
    return finaltime    

##################################
# netCDF Functions               #
##################################

# CTD Function
def make_ctd_netCDF(nemo_info, savedir, sbe_df, sbe_qcdf=None):

    from netCDF4 import Dataset
    import os
    import numpy as np
    import datetime
    import nemo_deployments

    #######
    # Extract out the lander information
    
    nemo_name = nemo_info['BuoyName']
    nemo_title = nemo_info['BuoyTitle']
    info_url = nemo_info['info_url']
    deployment_name = nemo_info['DeploymentName']
    lat = nemo_info['Latitude']
    lon = nemo_info['Longitude']
    depth = nemo_info['Depth']
    institution_info = nemo_info['institution_info']
    instrument_info = nemo_info['InstrumentInfo']
    
    fillVal = -555
    NT = len(sbe_df)
    
    ##################################################
    # Save as a netCDF
    ##################################################
    
    ctd_ncfile = nemo_name.lower() + '_' + deployment_name.lower() + '_ctd_' + instrument_info.get('model', '').lower() + '_' + instrument_info.get('sn', '').lower() + '.nc'
    dataset = Dataset(os.path.join(savedir,ctd_ncfile),
                      'w',format='NETCDF4')
    
    try:
    
        dataset.title = nemo_title + ' - CTD Data'
        dataset.description = 'Water property data from a ' + instrument_info.get('model', '') + ' on the ' + nemo_name + ' buoy during the ' + deployment_name + ' deployment. Data processed by NWEM.'
        dataset.history = "File created on " + datetime.datetime.now().strftime('%Y-%b-%d %H:%M:%S')
        dataset.conventions = 'CF-1.6, ACDD-1.3, IOOS-1.2'
        dataset.designation = nemo_name
        dataset.latitude = str(np.round(lat,6)) + 'N'
        dataset.longitude = str(np.round(lon,6)) + 'E'
        dataset.buoy_depth = str(depth) + 'm'
        inst_depth = instrument_info.get('instrument_depth', instrument_info.get('depth'))
        inst_depth = '' if inst_depth is None else str(inst_depth)
        # 'insturment_depth' (sic) is kept for existing ERDDAP configurations
        dataset.insturment_depth = inst_depth + 'm'
        dataset.instrument_depth = inst_depth + 'm'
        dataset.infoUrl = info_url
        dataset.institution = institution_info.get('institution', '')

        ## These are fields required by NCEI by ingestion to the sensor map
        dataset.creator_name = institution_info.get('name', '')
        dataset.creator_institution = institution_info.get('institution', '')
        dataset.creator_url = institution_info.get('url', '')
        dataset.creator_country = institution_info.get('country', '')
        dataset.creator_sector = institution_info.get('sector', '')
        dataset.creator_type = institution_info.get('type', '')

        dataset.contributor_name = institution_info.get('name', '') + ', John Mickett, NANOOS, NWEM'
        dataset.contributor_role_vocabulary = 'https://vocab.nerc.ac.uk/collection/G04/current/'
        dataset.contributor_role =  'owner, principalInvestigator, funder, publisher'
        dataset.contributor_role_url = institution_info.get('url', '') + ', --, https://www.nanoos.org/, https://nwem.apl.washington.edu/'

        dataset.publisher_name = 'NorthWest Environmental Moorings (NWEM) Group'
        dataset.publisher_email = 'setht1@uw.edu'
        dataset.publisher_institution = 'University of Washington - Applied Physics Laboratory'
        dataset.publisher_type = 'group'
        dataset.publisher_url = 'https://nwem.apl.washington.edu/'
        dataset.publisher_country = 'United States'

        dataset.author = 'Seth Travis'
        dataset.contact = 'setht1@uw.edu'
        dataset._FillValue = fillVal
        dataset.cdm_data_type = 'timeSeries'
        dataset.cdm_timeseries_variables = 'buoy_name,latitude,longitude'

        dataset.mooring_diagram_baseurl = nemo_info.get('mooring_diagram_base', '')
        dataset.mooring_diagram_url = nemo_info.get('mooring_diagram_base', '') + deployment_name + '_mooring_diagram_final.pdf'
        # Instrument clock times and drift, where known in the deployment info
        dataset.setncatts(nemo_deployments.instrument_time_attributes(
            instrument_info, drift_corrected=nemo_info.get('DriftCorrected', False)))


        #############################################
        # Create coordinate and identifying variables
        
        dataset.createDimension('time',NT)
        
        time = dataset.createVariable('time','f8',('time',))
        time.long_name = 'time'
        time.description = 'time of sampling'
        time.units = 'seconds since 1970-01-01 00:00:00'
        time.timezone = 'UTC'
        time.calendar = 'gregorian'

        buoy_name = dataset.createVariable('buoy_name','S9',('time',))
        buoy_name.long_name = 'buoy_name'
        buoy_name.description = 'buoy description name'
        buoy_name.cf_role = 'timeseries_id'

        deployment = dataset.createVariable('deployment_name','S32',('time',))
        deployment.long_name = 'deployment_name'
        deployment.description = 'deployment identifier name'

        latitude = dataset.createVariable('latitude','f8',('time',))
        latitude.long_name = 'latitude'
        latitude.units = 'degrees North'

        longitude = dataset.createVariable('longitude','f8',('time',))
        longitude.long_name = 'longitude'
        longitude.units = 'degrees East'

        ################################
        # Assign variables


        def make_ancvar_str(varname):
            # Define the general QC flag suffixes
            qc_vars = ['qc_aggregate', 'qc_gross_range_test', 'qc_rate_of_change_test',
                       'qc_spike_test', 'qc_flat_line_test']
            # Initialize an ancillary variable stirng
            ancvar_str = ''
            for qc_var in qc_vars:
                # Add each qc flag specific to the variable to the string
                ancvar_str = ancvar_str + varname + '_' + qc_var + ' '
            # Remove the last ", " from the string
            ancvar_str = ancvar_str[:-1]
            
            return ancvar_str

        inst_time = dataset.createVariable('instrument_time','f8',('time',))
        inst_time.long_name = 'instrument_time'
        inst_time.description = 'time of sampling, taken from the instrument'
        inst_time.units = 'seconds since 1970-01-01 00:00:00'
        inst_time.timezone = 'UTC'
        inst_time.calendar = 'gregorian'  

        recordnum = dataset.createVariable('sample_number','i4',('time',))
        recordnum.long_name = 'deployment_sample_record_number'
        recordnum.description = 'the record number of the sample taken for a given deployment'
        recordnum.units = '--'
        recordnum.missing_value = fillVal   

        pres = dataset.createVariable('sea_water_pressure','f8',('time',))
        pres.long_name = 'sea_water_pressure'
        pres.standard_name = 'sea_water_pressure'
        pres.description = 'Pressure exerted by overlying water, excluding air pressure.'
        pres.units = 'dbar'
        pres.missing_value = fillVal
        pres.ancillary_variables = make_ancvar_str('sea_water_pressure')

        depth = dataset.createVariable('depth','f8',('time',))
        depth.long_name = 'depth'
        depth.standard_name = 'depth'
        depth.description = 'Depth of the water column at the measurement location. If pressure is measured, depth is calculated from pressure using the UNESCO 1983 algorithm. If pressure is not measured, depth is calculated assuming hydrostatic pressure. If appropriate variables are not present, depth is given as the deployed instrument depth, and does not account for variation over time.'
        depth.units = 'm'
        depth.missing_value = fillVal

        temp = dataset.createVariable('sea_water_temperature','f8',('time',))
        temp.long_name = 'sea_water_temperature'
        temp.standard_name = 'sea_water_temperature'
        temp.description = 'In-situ temperature of water (T90 scale)'
        temp.units = 'degrees C'
        temp.missing_value = fillVal 
        temp.ancillary_variables = make_ancvar_str('sea_water_temperature')

        cond = dataset.createVariable('sea_water_electrical_conductivity','f8',('time',))
        cond.long_name = 'sea_water_electrical_conductivity'
        cond.standard_name = 'sea_water_electrical_conductivity'
        cond.description = 'Ability to pass electrical current. In water, it is a proxy from which to derive salinity.'
        cond.units = 'S/m'
        cond.missing_value = fillVal
        cond.ancillary_variables = make_ancvar_str('sea_water_electrical_conductivity')

        salt = dataset.createVariable('sea_water_practical_salinity','f8',('time',))
        salt.long_name = 'sea_water_practical_salinity'
        salt.standard_name = 'sea_water_practical_salinity'
        salt.description = 'Salinity is to the salt content of a water sample or body of water. The measure of salt content of a water sample follows UNESCO standards known as the Practical Salinity Scale (PSS) as the conductivity ratio of a sea water sample to a standard KCl solution. PSS is a ratio and has no units.'
        salt.units = 'psu'
        salt.missing_value = fillVal
        salt.ancillary_variables = make_ancvar_str('sea_water_practical_salinity')

        dens = dataset.createVariable('sea_water_sigma_theta','f8',('time',))
        dens.long_name = 'sea_water_sigma_theta'
        dens.standard_name = 'sea_water_sigma_theta'
        dens.description = 'Potential density, referenced to 0 dbar, offset by 1000 kg * m^-3 (sigma-0).'
        dens.units = 'kg * m-3 - 1000'
        dens.missing_value = fillVal
        dens.ancillary_variables = make_ancvar_str('sea_water_sigma_theta')

        oxyc = dataset.createVariable('mass_concentration_of_oxygen_in_sea_water','f8',('time',))
        oxyc.long_name = 'mass_concentration_of_oxygen_in_sea_water'
        oxyc.standard_name = 'mass_concentration_of_oxygen_in_sea_water'
        oxyc.description = 'Concentration of dissolved oxygen in water'
        oxyc.units = 'mg * L^-1'
        oxyc.missing_value = fillVal
        oxyc.ancillary_variables = make_ancvar_str('mass_concentration_of_oxygen_in_sea_water')

        oxyf = dataset.createVariable('fractional_saturation_of_oxygen_in_sea_water','f8',('time',))
        oxyf.long_name = 'fractional_saturation_of_oxygen_in_sea_water'
        oxyf.standard_name = 'fractional_saturation_of_oxygen_in_sea_water'
        oxyf.description = 'Concentration of dissolved oxygen in water, as a percentage of the concentration of dissolved oxygen in water at saturation. Dissolved oxygen saturation is the concentration of dissolved oxygen at saturation levels at the same temperature and salinity in a water sample.'
        oxyf.units = '%'
        oxyf.missing_value = fillVal

        svel = dataset.createVariable('speed_of_sound_in_sea_water','f8',('time',))
        svel.long_name = 'speed_of_sound_in_sea_water'
        svel.standard_name = 'speed_of_sound_in_sea_water'
        svel.description = 'Speed of sound in sea water; speed is the magnitude of velocity.'
        svel.units = 'm * s^-1'
        svel.missing_value = fillVal

        ph = dataset.createVariable('sea_water_ph_reported_on_total_scale','f8',('time',))
        ph.long_name = 'sea_water_ph_reported_on_total_scale'
        ph.standard_name = 'sea_water_ph_reported_on_total_scale'
        ph.description = 'measure of acidity of seawater, defined as the negative logarithm of the concentration of dissolved hydrogen ions'
        ph.units = '1'
        ph.missing_value = fillVal
        ph.ancillary_variables = make_ancvar_str('sea_water_ph_reported_on_total_scale')

        chl = dataset.createVariable('mass_concentration_of_chlorophyll_a_in_sea_water','f8',('time',))
        chl.long_name = 'mass_concentration_of_chlorophyll_a_in_sea_water'
        chl.standard_name = 'mass_concentration_of_chlorophyll_a_in_sea_water'
        chl.description = 'Mass concentration of chlorophyll-a in sea water. Measurement is based upon fluoroescence taken from fluorometer'
        chl.units = 'mg * m^-3'
        chl.missing_value = fillVal
        chl.ancillary_variables = make_ancvar_str('mass_concentration_of_chlorophyll_a_in_sea_water')

        turb = dataset.createVariable('sea_water_turbidity','f8',('time',))
        turb.long_name = 'sea_water_turbidity'
        turb.standard_name = 'sea_water_turbidity'
        turb.description = 'Measure of light scattering due to suspended material in water. Measure of the cloudiness of water. Higher turbidity levels are often associated with higher levels of disease-causing microorganisms such as viruses, parasites and some bacteria. Turbidity is measured in nephelometric turbidity units (NTU)'
        turb.units = 'NTU'
        turb.missing_value = fillVal
        turb.ancillary_variables = make_ancvar_str('sea_water_turbidity')
        
        
        ############################
        # Assign the data
        
        # Assign the time variables
        reftime = datetime.datetime(1970,1,1)
        nemo_time = [ii for ii in sbe_df['time']]
        nemo_timeref = np.array([(ii.to_pydatetime(warn=False) - reftime).total_seconds()
                                   for ii in nemo_time])
        time[:] = nemo_timeref
        
        nemo_insttime =  [ii for ii in sbe_df['instrument_timestamp']]
        nemo_insttimeref = np.array([(ii.to_pydatetime(warn=False) - reftime).total_seconds()
                                   for ii in nemo_insttime])
        inst_time[:] = nemo_insttimeref
        
        # Assign the identifying variables
        buoy_name[:] = np.array(sbe_df['buoyname'].fillna('').tolist(), dtype=object)
        deployment[:] = np.array([deployment_name] * NT, dtype=object)
        latitude[:] = [float(lat) for ii in range(0,NT)]
        longitude[:] = [float(lon) for ii in range(0,NT)]
        recordnum[:] = sbe_df['record_number'].fillna(fillVal).to_numpy().squeeze()
        
        # Assign the sensor variables
        pres[:] = sbe_df['sea_water_pressure'].fillna(fillVal).to_numpy().squeeze()
        depth[:] = sbe_df['depth'].fillna(fillVal).to_numpy().squeeze()
        temp[:] = sbe_df['sea_water_temperature'].fillna(fillVal).to_numpy().squeeze()
        cond[:] = sbe_df['sea_water_electrical_conductivity'].fillna(fillVal).to_numpy().squeeze()
        salt[:] = sbe_df['sea_water_practical_salinity'].fillna(fillVal).to_numpy().squeeze()
        dens[:] = sbe_df['sea_water_sigma_theta'].fillna(fillVal).to_numpy().squeeze()
        oxyc[:] = sbe_df['mass_concentration_of_oxygen_in_sea_water'].fillna(fillVal).to_numpy().squeeze()
        oxyf[:] = sbe_df['fractional_saturation_of_oxygen_in_sea_water'].fillna(fillVal).to_numpy().squeeze()
        svel[:] = sbe_df['speed_of_sound_in_sea_water'].fillna(fillVal).to_numpy().squeeze()
        ph[:] = sbe_df['sea_water_ph_reported_on_total_scale'].fillna(fillVal).to_numpy().squeeze()
        chl[:] = sbe_df['mass_concentration_of_chlorophyll_a_in_sea_water'].fillna(fillVal).to_numpy().squeeze()
        turb[:] = sbe_df['sea_water_turbidity'].fillna(fillVal).to_numpy().squeeze()

        # Carbonate-system proxies (only when the caller calculated them, e.g. SBE37)
        if nemo_info.get('oa_proxy') is not None:
            import coastal_OA_proxy_functions as oa_proxy
            oa_proxy.write_proxy_netcdf_variables(dataset, nemo_info, sbe_df, fillVal)


        ####################
        # QARTOD variables #
        ####################
        if sbe_qcdf is None:
            print('No QARTOD data frame provided. Skipping QARTOD variables.')
        else:
            varnames = ['sea_water_pressure',
                        'sea_water_temperature',
                        'sea_water_electrical_conductivity',
                        'sea_water_practical_salinity',
                        'sea_water_sigma_theta',
                        'mass_concentration_of_oxygen_in_sea_water',
                        'sea_water_ph_reported_on_total_scale',
                        'mass_concentration_of_chlorophyll_a_in_sea_water',
                        'sea_water_turbidity']
            varlabs = ['Sea Water Pressure', 'Sea Water Temperature', 
                    'Sea Water Electrical Conductivity', 'Sea Water Practical Salinity',
                    'Sea Water Sigma Theta', 'Mass Concentration of Oxygen in Sea Water',
                    'Sea Water pH Reported on Total Scale', 'Mass Concentration of Chlorophyll a in Sea Water',
                    'Sea Water Turbidity']
            
            origqc_vars = ['qartod_rollup_qc', 
                        'qartod_gross_range_test', 'qartod_rate_of_change_test',
                        'qartod_spike_test', 'qartod_flat_line_test']
            qc_vars = ['qc_aggregate', 
                    'qc_gross_range_test', 'qc_rate_of_change_test',
                    'qc_spike_test', 'qc_flat_line_test']
            qc_standards = ['aggregate_quality_flag', 
                            'gross_range_test_quality_flag', 
                            'rate_of_change_test_quality_flag', 'spike_test_quality_flag',
                            'flat_line_test_quality_flag']
            qc_labs = ['Aggregate Flag', 'Gross Range Test Flag', 
                    'Rate of Change Test Flag', 'Spike Test Flag',
                    'Flat Line Test Flag']

            for ii in range(0,len(varnames)):
                # Step through each QARTOD test for each variable, and write it to the file
                var = varnames[ii]
                varlabel = varlabs[ii]
                for jj in range(0,len(qc_vars)):
                    origqc_var = origqc_vars[jj]
                    qc_var = qc_vars[jj]
                    qc_standard = qc_standards[jj]
                    qc_lab = qc_labs[jj]

                    # Create new variable
                    temp_qcvar = dataset.createVariable(var + '_' + qc_var,'i4',('time'))
                    temp_qcvar.standard_name = qc_standard
                    temp_qcvar.long_name = var + '_' + qc_var
                    temp_qcvar.description = varlabel + ' ' + qc_lab
                    temp_qcvar.ioos_category = 'Quality Control'
                    temp_qcvar.units = '1'
                    temp_qcvar.coverage_content_type = 'qualityInformation'
                    temp_qcvar.flag_vals = '1, 2, 3, 4, 9'
                    temp_qcvar.flag_meanings = 'PASS NOT_EVALUATED SUSPECT FAIL MISSING'
                    temp_qcvar[:] = sbe_qcdf[var + '_' + origqc_var]
        
    except Exception as e:
        print('Error occurred while writing the netCDF')
        print(e)
        
    dataset.close()
    print('Finished writing ctd netCDF file: ' + ctd_ncfile + '\n\n')
    
    return





# CTD Function
def make_thermistor_netCDF(nemo_info, savedir, sbe_df, sbe_qcdf=None):

    from netCDF4 import Dataset
    import os
    import numpy as np
    import datetime
    import nemo_deployments

    #######
    # Extract out the lander information
    
    nemo_name = nemo_info['BuoyName']
    nemo_title = nemo_info['BuoyTitle']
    info_url = nemo_info['info_url']
    deployment_name = nemo_info['DeploymentName']
    lat = nemo_info['Latitude']
    lon = nemo_info['Longitude']
    depth = nemo_info['Depth']
    institution_info = nemo_info['institution_info']
    instrument_info = nemo_info['InstrumentInfo']
    
    fillVal = -555
    NT = len(sbe_df)
    
    ##################################################
    # Save as a netCDF
    ##################################################
    
    ctd_ncfile = nemo_name.lower() + '_' + deployment_name.lower() + '_thermistor_' + instrument_info.get('model', '').lower() + '_' + instrument_info.get('sn', '').lower() + '.nc'
    dataset = Dataset(os.path.join(savedir,ctd_ncfile),
                      'w',format='NETCDF4')
    
    try:
    
        dataset.title = nemo_title + ' - Thermistor Data'
        dataset.description = 'Water property data from a ' + instrument_info.get('model', '') + ' on the ' + nemo_name + ' buoy during the ' + deployment_name + ' deployment. Data processed by NWEM.'
        dataset.history = "File created on " + datetime.datetime.now().strftime('%Y-%b-%d %H:%M:%S')
        dataset.conventions = 'CF-1.6, ACDD-1.3, IOOS-1.2'
        dataset.designation = nemo_name
        dataset.latitude = str(np.round(lat,6)) + 'N'
        dataset.longitude = str(np.round(lon,6)) + 'E'
        dataset.buoy_depth = str(depth) + 'm'
        inst_depth = instrument_info.get('instrument_depth', instrument_info.get('depth'))
        inst_depth = '' if inst_depth is None else str(inst_depth)
        # 'insturment_depth' (sic) is kept for existing ERDDAP configurations
        dataset.insturment_depth = inst_depth + 'm'
        dataset.instrument_depth = inst_depth + 'm'
        dataset.infoUrl = info_url
        dataset.institution = institution_info.get('institution', '')

        ## These are fields required by NCEI by ingestion to the sensor map
        dataset.creator_name = institution_info.get('name', '')
        dataset.creator_institution = institution_info.get('institution', '')
        dataset.creator_url = institution_info.get('url', '')
        dataset.creator_country = institution_info.get('country', '')
        dataset.creator_sector = institution_info.get('sector', '')
        dataset.creator_type = institution_info.get('type', '')

        dataset.contributor_name = institution_info.get('name', '') + ', John Mickett, NANOOS, NWEM'
        dataset.contributor_role_vocabulary = 'https://vocab.nerc.ac.uk/collection/G04/current/'
        dataset.contributor_role =  'owner, principalInvestigator, funder, publisher'
        dataset.contributor_role_url = institution_info.get('url', '') + ', --, https://www.nanoos.org/, https://nwem.apl.washington.edu/'

        dataset.publisher_name = 'NorthWest Environmental Moorings (NWEM) Group'
        dataset.publisher_email = 'setht1@uw.edu'
        dataset.publisher_institution = 'University of Washington - Applied Physics Laboratory'
        dataset.publisher_type = 'group'
        dataset.publisher_url = 'https://nwem.apl.washington.edu/'
        dataset.publisher_country = 'United States'

        dataset.author = 'Seth Travis'
        dataset.contact = 'setht1@uw.edu'
        dataset._FillValue = fillVal
        dataset.cdm_data_type = 'timeSeries'
        dataset.cdm_timeseries_variables = 'buoy_name,latitude,longitude'

        dataset.mooring_diagram_baseurl = nemo_info.get('mooring_diagram_base', '')
        dataset.mooring_diagram_url = nemo_info.get('mooring_diagram_base', '') + deployment_name + '_mooring_diagram_final.pdf'
        # Instrument clock times and drift, where known in the deployment info
        dataset.setncatts(nemo_deployments.instrument_time_attributes(
            instrument_info, drift_corrected=nemo_info.get('DriftCorrected', False)))


        #############################################
        # Create coordinate and identifying variables
        
        dataset.createDimension('time',NT)
        
        time = dataset.createVariable('time','f8',('time',))
        time.long_name = 'time'
        time.description = 'time of sampling'
        time.units = 'seconds since 1970-01-01 00:00:00'
        time.timezone = 'UTC'
        time.calendar = 'gregorian'

        buoy_name = dataset.createVariable('buoy_name','S9',('time',))
        buoy_name.long_name = 'buoy_name'
        buoy_name.description = 'buoy description name'
        buoy_name.cf_role = 'timeseries_id'

        deployment = dataset.createVariable('deployment_name','S9',('time',))
        deployment.long_name = 'deployment_name'
        deployment.description = 'deployment identifier name'

        latitude = dataset.createVariable('latitude','f8',('time',))
        latitude.long_name = 'latitude'
        latitude.units = 'degrees North'

        longitude = dataset.createVariable('longitude','f8',('time',))
        longitude.long_name = 'longitude'
        longitude.units = 'degrees East'

        ################################
        # Assign variables


        def make_ancvar_str(varname):
            # Define the general QC flag suffixes
            qc_vars = ['qc_aggregate', 'qc_gross_range_test', 'qc_rate_of_change_test',
                       'qc_spike_test', 'qc_flat_line_test']
            # Initialize an ancillary variable stirng
            ancvar_str = ''
            for qc_var in qc_vars:
                # Add each qc flag specific to the variable to the string
                ancvar_str = ancvar_str + varname + '_' + qc_var + ' '
            # Remove the last ", " from the string
            ancvar_str = ancvar_str[:-1]
            
            return ancvar_str

        inst_time = dataset.createVariable('instrument_time','f8',('time',))
        inst_time.long_name = 'instrument_time'
        inst_time.description = 'time of sampling, taken from the instrument'
        inst_time.units = 'seconds since 1970-01-01 00:00:00'
        inst_time.timezone = 'UTC'
        inst_time.calendar = 'gregorian'  

        recordnum = dataset.createVariable('sample_number','i4',('time',))
        recordnum.long_name = 'deployment_sample_record_number'
        recordnum.description = 'the record number of the sample taken for a given deployment'
        recordnum.units = '--'
        recordnum.missing_value = fillVal   

        depth = dataset.createVariable('depth','f8',('time',))
        depth.long_name = 'depth'
        depth.standard_name = 'depth'
        depth.description = 'Depth of the water column at the measurement location. If pressure is measured, depth is calculated from pressure using the UNESCO 1983 algorithm. If pressure is not measured, depth is calculated assuming hydrostatic pressure. If appropriate variables are not present, depth is given as the deployed instrument depth, and does not account for variation over time.'
        depth.units = 'm'
        depth.missing_value = fillVal

        temp = dataset.createVariable('sea_water_temperature','f8',('time',))
        temp.long_name = 'sea_water_temperature'
        temp.standard_name = 'sea_water_temperature'
        temp.description = 'In-situ temperature of water (T90 scale)'
        temp.units = 'degrees C'
        temp.missing_value = fillVal 
        temp.ancillary_variables = make_ancvar_str('sea_water_temperature')
        
        
        ############################
        # Assign the data
        
        # Assign the time variables
        reftime = datetime.datetime(1970,1,1)
        nemo_time = [ii for ii in sbe_df['time']]
        nemo_timeref = np.array([(ii.to_pydatetime(warn=False) - reftime).total_seconds()
                                   for ii in nemo_time])
        time[:] = nemo_timeref
        
        nemo_insttime =  [ii for ii in sbe_df['instrument_timestamp']]
        nemo_insttimeref = np.array([(ii.to_pydatetime(warn=False) - reftime).total_seconds()
                                   for ii in nemo_insttime])
        inst_time[:] = nemo_insttimeref
        
        # Assign the identifying variables
        buoy_name[:] = np.array(sbe_df['buoyname'].fillna('').tolist(), dtype=object)
        deployment[:] = np.array([deployment_name] * NT, dtype=object)
        latitude[:] = [float(lat) for ii in range(0,NT)]
        longitude[:] = [float(lon) for ii in range(0,NT)]
        recordnum[:] = sbe_df['record_number'].fillna(fillVal).to_numpy().squeeze()
        
        # Assign the sensor variables
        depth[:] = sbe_df['depth'].fillna(fillVal).to_numpy().squeeze()
        temp[:] = sbe_df['sea_water_temperature'].fillna(fillVal).to_numpy().squeeze()


        ####################
        # QARTOD variables #
        ####################
        if sbe_qcdf is None:
            print('No QARTOD data frame provided. Skipping QARTOD variables.')
        else:
            varnames = ['sea_water_temperature']
            varlabs = ['Sea Water Temperature']
            
            origqc_vars = ['qartod_rollup_qc', 
                        'qartod_gross_range_test', 'qartod_rate_of_change_test',
                        'qartod_spike_test', 'qartod_flat_line_test']
            qc_vars = ['qc_aggregate', 
                    'qc_gross_range_test', 'qc_rate_of_change_test',
                    'qc_spike_test', 'qc_flat_line_test']
            qc_standards = ['aggregate_quality_flag', 
                            'gross_range_test_quality_flag', 
                            'rate_of_change_test_quality_flag', 'spike_test_quality_flag',
                            'flat_line_test_quality_flag']
            qc_labs = ['Aggregate Flag', 'Gross Range Test Flag', 
                    'Rate of Change Test Flag', 'Spike Test Flag',
                    'Flat Line Test Flag']

            for ii in range(0,len(varnames)):
                # Step through each QARTOD test for each variable, and write it to the file
                var = varnames[ii]
                varlabel = varlabs[ii]
                for jj in range(0,len(qc_vars)):
                    origqc_var = origqc_vars[jj]
                    qc_var = qc_vars[jj]
                    qc_standard = qc_standards[jj]
                    qc_lab = qc_labs[jj]

                    # Create new variable
                    temp_qcvar = dataset.createVariable(var + '_' + qc_var,'i4',('time'))
                    temp_qcvar.standard_name = qc_standard
                    temp_qcvar.long_name = var + '_' + qc_var
                    temp_qcvar.description = varlabel + ' ' + qc_lab
                    temp_qcvar.ioos_category = 'Quality Control'
                    temp_qcvar.units = '1'
                    temp_qcvar.coverage_content_type = 'qualityInformation'
                    temp_qcvar.flag_vals = '1, 2, 3, 4, 9'
                    temp_qcvar.flag_meanings = 'PASS NOT_EVALUATED SUSPECT FAIL MISSING'
                    temp_qcvar[:] = sbe_qcdf[var + '_' + origqc_var]
        
    except Exception as e:
        print('Error occurred while writing the netCDF')
        print(e)
        
    dataset.close()
    print('Finished writing thermistor netCDF file: ' + ctd_ncfile + '\n\n')
    
    return