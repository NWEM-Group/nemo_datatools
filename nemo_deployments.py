#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import pandas as pd
import xarray as xr
import datetime

import netCDF4
from netCDF4 import Dataset

import os
import json
import shutil
import sys
import getopt
import gc
import traceback
from importlib import reload

import gsw

import matplotlib
from matplotlib import pyplot as plt

import struct
import codecs

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

VALID_DEPLOYMENT_STATUSES = ['planned', 'realtime', 'recovered']


# # General Functions



def load_nemo_position(buoy_name, deployment_name):
    
    deployment_info = load_deployment_info(buoy_name)
    deployment_data = deployment_info.get('deployments', {}).get(deployment_name)
    
    if deployment_data is None:
        raise KeyError(f"Deployment '{deployment_name}' not found for {buoy_name}.")
    
    lat = deployment_data.get('latitude')
    lon = deployment_data.get('longitude')
    depth = deployment_data.get('depth')
    
    start_str = deployment_data.get('start')
    if start_str is not None:
        # Support ISO timestamps with trailing Z (UTC).
        start_deployment = datetime.datetime.fromisoformat(start_str.replace('Z', '+00:00'))
    else:
        start_deployment = None
        
    return lat, lon, depth, start_deployment



def load_deployment_info(buoy_name):
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_dir, 'info_jsons', 'deployments', f'{buoy_name}_deployments.json')
    
    with open(json_path, 'r') as f:
        deployment_info = json.load(f)
    
    return deployment_info



def load_nemo_info():
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_dir, 'info_jsons', 'nemo_info.json')
    
    with open(json_path, 'r') as f:
        nemo_info = json.load(f)
    
    return nemo_info



def save_nemo_info(nemo_info):
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_dir, 'info_jsons', 'nemo_info.json')
    
    with open(json_path, 'w') as f:
        json.dump(nemo_info, f, indent=2)



def _get_deployment_json_path(buoy_name):
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, 'info_jsons', 'deployments', f'{buoy_name}_deployments.json')


def _get_deployment_csv_path(buoy_name, deployment_name):
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, 'info_csvs', f'{buoy_name}_{deployment_name}_instruments.csv')



def _create_empty_deployment_info_json(buoy_name, shorthand=None):
    
    if shorthand is None or shorthand.strip() == '':
        shorthand = buoy_name
    
    new_deployment_info = {
        'buoy_name': buoy_name,
        'shorthand': shorthand,
        'deployments': {}
    }
    
    json_path = _get_deployment_json_path(buoy_name)
    with open(json_path, 'w') as f:
        json.dump(new_deployment_info, f, indent=2)



def _ensure_deployment_info_file(buoy_name, interactive=False, action='add'):
    
    json_path = _get_deployment_json_path(buoy_name)
    if os.path.exists(json_path):
        return True
    
    nemo_info = load_nemo_info()
    valid_buoy_names = nemo_info.get('valid_buoy_names', [])
    
    if buoy_name in valid_buoy_names:
        shorthand = None
        if interactive:
            print(f"No deployment info JSON exists yet for '{buoy_name}'.")
            shorthand = _prompt_optional_text('Shorthand for new deployment file (blank uses lander name): ')
        _create_empty_deployment_info_json(buoy_name, shorthand=shorthand)
        return True
    
    if not interactive:
        raise ValueError(
            f"No deployment file for '{buoy_name}', and it is not in info_jsons/nemo_info.json valid list."
        )
    
    print(f"Buoy '{buoy_name}' is not in the valid buoy list.")
    print('Current valid buoy names:')
    if len(valid_buoy_names) == 0:
        print('  - None')
    else:
        for name in valid_buoy_names:
            print(f'  - {name}')
    
    should_add = input(f"Add '{buoy_name}' to valid buoy names? (y/n): ").strip().lower()
    if should_add not in ['y', 'yes']:
        print(f"Deployment {action} canceled.")
        return False
    
    nemo_info.setdefault('valid_buoy_names', []).append(buoy_name)
    save_nemo_info(nemo_info)
    print(f"Added '{buoy_name}' to info_jsons/nemo_info.json valid list.")
    
    shorthand = _prompt_optional_text('Shorthand for new deployment file (blank uses buoy name): ')
    _create_empty_deployment_info_json(buoy_name, shorthand=shorthand)
    return True



def _ensure_deployment_info_file_for_add(buoy_name, interactive=False):
    
    return _ensure_deployment_info_file(buoy_name, interactive=interactive, action='add')



def _ensure_deployment_info_file_for_update(buoy_name, interactive=False):
    
    return _ensure_deployment_info_file(buoy_name, interactive=interactive, action='update')



def _validate_deployment_status(status_value, required=False):
    
    if status_value is None:
        if required:
            raise ValueError(
                f"Deployment status is required. Valid statuses: {', '.join(VALID_DEPLOYMENT_STATUSES)}"
            )
        return None
    
    if not isinstance(status_value, str):
        raise ValueError(
            f"Deployment status must be a string. Valid statuses: {', '.join(VALID_DEPLOYMENT_STATUSES)}"
        )
    
    normalized_status = status_value.strip().lower()
    if normalized_status not in VALID_DEPLOYMENT_STATUSES:
        raise ValueError(
            f"Invalid deployment status '{status_value}'. "
            f"Valid statuses: {', '.join(VALID_DEPLOYMENT_STATUSES)}"
        )
    
    return normalized_status


def _normalize_csv_field_name(field_name):
    
    normalized_name = field_name.strip().lower()
    normalized_name = normalized_name.replace(' (utc)', '')
    normalized_name = normalized_name.replace(' (seconds)', '_seconds')
    normalized_name = normalized_name.replace(' ', '_')
    normalized_name = normalized_name.replace('-', '_')
    normalized_name = normalized_name.replace('/', '_')
    normalized_name = normalized_name.replace('__', '_')
    return normalized_name


def _coerce_csv_value(value):
    
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        if float(value).is_integer():
            return int(value)
        return float(value)
    if isinstance(value, str):
        value = value.strip()
        if value == '':
            return None
        return value
    return value


def _parse_csv_datetime(value):

    coerced_value = _coerce_csv_value(value)
    if coerced_value is None:
        return None

    if isinstance(coerced_value, datetime.datetime):
        return coerced_value

    # Support common CSV formats first, then fall back to pandas parser.
    if isinstance(coerced_value, str):
        for dt_format in ['%m/%d/%Y %H:%M:%S', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S']:
            try:
                return datetime.datetime.strptime(coerced_value, dt_format)
            except ValueError:
                continue

    parsed_value = pd.to_datetime(coerced_value, errors='coerce')
    if pd.isna(parsed_value):
        return None
    return parsed_value.to_pydatetime()


def _datetime_to_iso_utc_z(value):

    parsed_value = _parse_csv_datetime(value)
    if parsed_value is None:
        return None
    return parsed_value.strftime('%Y-%m-%dT%H:%M:%SZ')



##############################
# Instrument clock times
##############################

def parse_utc_time(value):
    """
    A time from the deployment JSON (ISO 8601, e.g. '2022-10-11T23:09:29Z')
    or a CSV as a naive UTC datetime. None for blank values.
    """

    parsed_value = _parse_csv_datetime(value)
    if parsed_value is None:
        return None
    if parsed_value.tzinfo is not None:
        parsed_value = parsed_value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return parsed_value


def _drift_seconds(instrument_info):
    """time_drift_secs as a float, or None when missing, blank or unreadable."""

    drift = instrument_info.get('time_drift_secs') if isinstance(instrument_info, dict) else None
    if drift is None or (isinstance(drift, str) and drift.strip() == ''):
        return None
    try:
        return float(drift)
    except (TypeError, ValueError):
        return None


def apply_clock_drift(sample_time, instrument_info, start_deployment=None, end_deployment=None):
    """
    Correct instrument clock times for a linear clock drift.

    The drift (time_drift_secs; positive means the instrument clock was
    ahead of UTC) is spread linearly from the instrument start_time to its
    end_time. A missing start_time falls back to the deployment start, then
    to the first sample; a missing end_time to the deployment end, then to
    the last sample.

    sample_time is a pandas Series or a list-like of datetimes. Returns
    (corrected_times, applied): a Series with the same index for a Series,
    otherwise a list of datetimes; applied is False when no correction was
    made (no drift, or a zero-length time range), and the times are then
    returned unchanged.
    """

    drift_seconds = _drift_seconds(instrument_info)
    if not drift_seconds:
        return sample_time, False

    is_series = isinstance(sample_time, pd.Series)
    times = pd.Series(pd.to_datetime(sample_time.to_numpy() if is_series else list(sample_time)))
    if len(times) == 0:
        return sample_time, False

    inst_start_time = (parse_utc_time(instrument_info.get('start_time'))
                       or start_deployment or times.min().to_pydatetime())
    inst_end_time = (parse_utc_time(instrument_info.get('end_time'))
                     or end_deployment or times.max().to_pydatetime())
    timerange = (inst_end_time - inst_start_time).total_seconds()
    if timerange <= 0:
        print(f'   Instrument clock range {inst_start_time} to {inst_end_time} is not positive; '
              'no time drift correction applied.')
        return sample_time, False

    drift_rate = drift_seconds / timerange
    print(f'   Applying time drift correction of {drift_seconds} seconds over '
          f'{timerange} seconds ({drift_rate} seconds per second).')
    offsets = drift_rate * (times - pd.Timestamp(inst_start_time)).dt.total_seconds()
    corrected = times - pd.to_timedelta(offsets, unit='s')

    if is_series:
        corrected.index = sample_time.index
        return corrected, True
    # Python datetimes hold microseconds, so round before converting
    return [ii.to_pydatetime() for ii in corrected.dt.round('us')], True


TIME_DRIFT_CORRECTION_NOTE = ('A linear clock drift correction has been applied to the time variable; '
                              '{raw_variable} keeps the uncorrected instrument clock time.')


def instrument_time_attributes(instrument_info, drift_corrected=False, raw_time_variable='instrument_time'):
    """
    netCDF global attributes for an instrument's clock times and drift,
    from its deployment JSON record. Only values that are known are included.

    Returns a dict of attribute name -> value:
        instrument_start_time        clock start/sync time (start_time)
        instrument_end_time          true UTC time when the clock was checked (end_time)
        instrument_clock_end_time    instrument clock reading at that time (instrument_end_time)
        time_drift_seconds           time_drift_secs
        instrument_time_description  explanation of the above
        time_drift_correction        only when drift_corrected is True
    """

    if not isinstance(instrument_info, dict):
        return {}

    attr_map = [
        ('start_time', 'instrument_start_time'),
        ('end_time', 'instrument_end_time'),
        ('instrument_end_time', 'instrument_clock_end_time'),
        ('time_drift_secs', 'time_drift_seconds'),
    ]
    attrs = {}
    for json_field, attr_name in attr_map:
        value = instrument_info.get(json_field)
        if value is None or (isinstance(value, str) and value.strip() == ''):
            continue
        attrs[attr_name] = value if isinstance(value, (int, float)) else str(value).strip()

    if len(attrs) > 0:
        attrs['instrument_time_description'] = (
            'instrument_start_time: UTC time when the instrument clock was started/synchronised. '
            'instrument_end_time: true UTC time when the instrument clock was checked after recovery. '
            'instrument_clock_end_time: what the instrument clock read at instrument_end_time. '
            'time_drift_seconds: instrument clock drift over the deployment (instrument_clock_end_time minus '
            'instrument_end_time); positive values mean the instrument clock was ahead of UTC.')
    if drift_corrected:
        attrs['time_drift_correction'] = TIME_DRIFT_CORRECTION_NOTE.format(raw_variable=raw_time_variable)

    return attrs



##############################
# Deployment JSON ordering
##############################

BUOY_FIELD_ORDER = ['buoy_name', 'buoy_title', 'shorthand', 'info_url', 'target_depth',
                    'mooring_diagram_base', 'institution_info']
DEPLOYMENT_FIELD_ORDER = ['start', 'end', 'status', 'latitude', 'longitude', 'depth']
INSTRUMENT_FIELD_ORDER = ['model', 'sn', 'instrument_depth', 'start_time', 'end_time',
                          'instrument_end_time', 'time_drift_secs', 'notes']

# Instrument clock fields every instrument of a recovered deployment carries
# (null when not known), used for the clock drift correction
RECOVERED_INSTRUMENT_TIME_FIELDS = ['start_time', 'end_time', 'instrument_end_time', 'time_drift_secs']


def _order_fields(record, field_order, last_field=None):
    """Return a copy of record with keys in field_order, then the rest, then last_field."""

    ordered = {key: record[key] for key in field_order if key in record}
    for key, value in record.items():
        if key not in ordered and key != last_field:
            ordered[key] = value
    if last_field is not None and last_field in record:
        ordered[last_field] = record[last_field]
    return ordered


def _instrument_sort_key(instrument_key_name):
    """Order instruments as ctd/1, ctd/2, ..., adcp/1, ..., then anything else."""

    key = str(instrument_key_name).lower()
    type_name, _, number = key.partition('/')
    type_rank = {'ctd': 0, 'adcp': 1}.get(type_name, 2)
    return (type_rank, type_name, int(number) if number.isdigit() else float('inf'), key)


def _complete_clock_fields(instrument_record):
    """
    Fill in the missing one of end_time, instrument_end_time and
    time_drift_secs when the other two are known (in place):

        time_drift_secs     = instrument_end_time - end_time
        instrument_end_time = end_time + time_drift_secs
        end_time            = instrument_end_time - time_drift_secs

    Known values are never changed. Unreadable values are left alone.
    Returns the name of the field that was filled, or None.
    """

    try:
        end_time = parse_utc_time(instrument_record.get('end_time'))
        instrument_end_time = parse_utc_time(instrument_record.get('instrument_end_time'))
    except (TypeError, ValueError):
        return None
    drift_value = instrument_record.get('time_drift_secs')
    drift = _drift_seconds(instrument_record)
    if drift_value not in (None, '') and drift is None:
        return None

    if drift is None and end_time is not None and instrument_end_time is not None:
        drift = (instrument_end_time - end_time).total_seconds()
        instrument_record['time_drift_secs'] = int(drift) if float(drift).is_integer() else drift
        return 'time_drift_secs'
    if instrument_end_time is None and end_time is not None and drift is not None:
        instrument_record['instrument_end_time'] = _datetime_to_iso_utc_z(
            end_time + datetime.timedelta(seconds=drift))
        return 'instrument_end_time'
    if end_time is None and instrument_end_time is not None and drift is not None:
        instrument_record['end_time'] = _datetime_to_iso_utc_z(
            instrument_end_time - datetime.timedelta(seconds=drift))
        return 'end_time'
    return None


def _order_deployment_info(deployment_info):
    """
    Put a buoy's deployment info into a consistent order: deployments sorted
    by name, fields in a logical order, instruments as ctd/N then adcp/N.
    Serial numbers are stored as text. When two of end_time,
    instrument_end_time and time_drift_secs are known, the third is filled
    in. Instruments of a recovered deployment always have the clock fields
    (RECOVERED_INSTRUMENT_TIME_FIELDS), null when not known.
    """

    deployments = deployment_info.get('deployments', {})
    ordered_deployments = {}
    for deployment_name in sorted(deployments, key=lambda name: name.lower()):
        deployment_data = deployments[deployment_name]
        if not isinstance(deployment_data, dict):
            ordered_deployments[deployment_name] = deployment_data
            continue

        instruments = deployment_data.get('instruments')
        if isinstance(instruments, dict):
            ordered_instruments = {}
            for instrument_key_name in sorted(instruments, key=_instrument_sort_key):
                instrument_record = instruments[instrument_key_name]
                if isinstance(instrument_record, dict):
                    instrument_record = dict(instrument_record)
                    _complete_clock_fields(instrument_record)
                    if deployment_data.get('status') == 'recovered':
                        for time_field in RECOVERED_INSTRUMENT_TIME_FIELDS:
                            instrument_record.setdefault(time_field, None)
                    if instrument_record.get('sn') is not None:
                        instrument_record['sn'] = str(instrument_record['sn']).strip()
                    instrument_record = _order_fields(instrument_record, INSTRUMENT_FIELD_ORDER)
                ordered_instruments[instrument_key_name] = instrument_record
            deployment_data = dict(deployment_data, instruments=ordered_instruments)

        ordered_deployments[deployment_name] = _order_fields(
            deployment_data, DEPLOYMENT_FIELD_ORDER, last_field='instruments')

    ordered_info = dict(deployment_info, deployments=ordered_deployments)
    return _order_fields(ordered_info, BUOY_FIELD_ORDER, last_field='deployments')


def save_deployment_info(buoy_name, deployment_info):
    """Write a buoy's deployment JSON, in the standard order."""

    with open(_get_deployment_json_path(buoy_name), 'w') as f:
        json.dump(_order_deployment_info(deployment_info), f, indent=2)



def instrument_key(instrument_name):

    if instrument_name is None:
        raise ValueError('Instrument name cannot be empty.')

    normalized_name = str(instrument_name).strip().lower()
    valid_instruments = {
        'ctd': ['wqm', 'hcat', 'sbe37', 'sbe39', 'sbe44', 'sbe56', 'seaphox', 'seafet', 'ecov2'],
        'adcp': ['adcp']
    }

    for type_prefix, names in valid_instruments.items():
        if normalized_name in names:
            return type_prefix

    raise ValueError(
        f"Invalid instrument name '{instrument_name}'. "
        f"Valid names: {', '.join([name for names in valid_instruments.values() for name in names])}"
    )


def _instrument_model_name(instrument_name):

    normalized_name = str(instrument_name).strip().lower()
    model_lookup = {
        "wqm": "WQM",
        'hcat': 'HydroCat-EP',
        'sbe37': 'SBE37-ODO-IMP',
        'sbe39': 'SBE39',
        'sbe44': 'SBE44',
        'sbe56': 'SBE56',
        'seaphox': 'SeaPHOX',
        'adcp': 'ADCP'
    }
    return model_lookup.get(normalized_name, str(instrument_name).strip())


def _normalize_instrument_type(instrument_type):

    if instrument_type is None:
        raise ValueError('Instrument type cannot be empty.')

    normalized_type = str(instrument_type).strip().lower()
    if normalized_type in ['ctd', 'adcp']:
        return normalized_type

    return instrument_key(normalized_type)


def _normalize_serial_number(serial_number):

    coerced_serial = _coerce_csv_value(serial_number)
    if coerced_serial is None:
        return None

    return str(coerced_serial).strip().lower()


def _stringify_instrument_serial_numbers(instruments):

    if not isinstance(instruments, dict):
        return instruments

    for instrument_key_name, instrument_record in instruments.items():
        if not isinstance(instrument_record, dict):
            continue

        serial_value = instrument_record.get('sn')
        if serial_value is None:
            continue
        instrument_record['sn'] = str(serial_value).strip()

    return instruments


def _coerce_deployment_instrument_serial_numbers(deployment_data):

    if not isinstance(deployment_data, dict):
        return deployment_data

    instruments = deployment_data.get('instruments')
    if instruments is not None:
        deployment_data['instruments'] = _stringify_instrument_serial_numbers(instruments)

    return deployment_data


def _infer_instrument_type_from_key(instrument_key_name, instrument_record):

    key_name = str(instrument_key_name).strip().lower()
    if '/' in key_name:
        return key_name.split('/')[0]
    if key_name.startswith('ctd'):
        return 'ctd'
    if key_name.startswith('adcp'):
        return 'adcp'
    if key_name in ['ctd', 'adcp']:
        return key_name

    model_name = None
    if isinstance(instrument_record, dict):
        model_name = instrument_record.get('model')

    if model_name is None:
        return 'unknown'

    try:
        return instrument_key(model_name)
    except ValueError:
        return 'unknown'


def review_deployment_instruments(buoy_name, deployment_name):

    deployment_info = load_deployment_info(buoy_name)
    deployment_data = deployment_info.get('deployments', {}).get(deployment_name)
    if deployment_data is None:
        raise KeyError(f"Deployment '{deployment_name}' not found for {buoy_name}.")

    instruments = deployment_data.get('instruments', {})
    if not isinstance(instruments, dict):
        raise ValueError(
            f"Deployment '{deployment_name}' instruments must be a dictionary."
        )

    reviewed_instruments = []
    for instrument_name_key, instrument_record in instruments.items():
        if not isinstance(instrument_record, dict):
            continue

        reviewed_record = dict(instrument_record)
        reviewed_record['instrument_key'] = instrument_name_key
        reviewed_record['instrument_type'] = _infer_instrument_type_from_key(
            instrument_name_key,
            instrument_record
        )
        reviewed_record['sn_normalized'] = _normalize_serial_number(
            instrument_record.get('sn')
        )
        reviewed_instruments.append(reviewed_record)

    return reviewed_instruments


def find_matching_deployment_instrument(
    buoy_name,
    deployment_name,
    instrument_type,
    serial_number
):

    target_type = _normalize_instrument_type(instrument_type)
    target_serial = _normalize_serial_number(serial_number)
    if target_serial is None:
        raise ValueError('Serial number cannot be empty.')

    reviewed_instruments = review_deployment_instruments(buoy_name, deployment_name)
    matching_instruments = [
        instrument_record for instrument_record in reviewed_instruments
        if (
            instrument_record.get('instrument_type') == target_type
            and instrument_record.get('sn_normalized') == target_serial
        )
    ]

    if len(matching_instruments) == 0:
        return None

    if len(matching_instruments) > 1:
        instrument_keys = [record.get('instrument_key', '<unknown>') for record in matching_instruments]
        raise ValueError(
            f"Multiple instruments match type '{target_type}' and serial '{serial_number}': "
            f"{', '.join(instrument_keys)}"
        )

    return matching_instruments[0]
    



def import_deployment_csv_to_json(buoy_name, deployment_name):
    
    deployment_info = load_deployment_info(buoy_name)
    deployment_data = deployment_info.get('deployments', {}).get(deployment_name)
    if deployment_data is None:
        raise KeyError(f"Deployment '{deployment_name}' not found for {buoy_name}.")
    
    csv_path = _get_deployment_csv_path(buoy_name, deployment_name)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Deployment CSV not found: {csv_path}")
    
    csv_data = pd.read_csv(csv_path)
    required_columns = [
        'Instrument', 'SN', 'InstrumentDepth',
        'StartTime (UTC)', 'EndTime (UTC)', 'Instrument EndTime (UTC)'
    ]
    missing_columns = [column for column in required_columns if column not in csv_data.columns]
    if len(missing_columns) > 0:
        raise ValueError(
            f"Deployment CSV is missing required columns: {', '.join(missing_columns)}"
        )

    imported_instruments = {}
    instrument_counts = {}
    notes_column = 'Notes' if 'Notes' in csv_data.columns else None

    for _, row in csv_data.iterrows():
        instrument_name = _coerce_csv_value(row['Instrument'])
        if instrument_name is None:
            continue

        instrument_type = instrument_key(instrument_name)

        serial_value = _coerce_csv_value(row['SN'])
        instrument_record = {
            'model': _instrument_model_name(instrument_name),
            'sn': str(serial_value).strip() if serial_value is not None else None,
            'instrument_depth': _coerce_csv_value(row['InstrumentDepth'])
        }
        if notes_column is not None:
            notes_value = _coerce_csv_value(row[notes_column])
            if notes_value is not None:
                instrument_record['notes'] = str(notes_value).strip()

        start_time_value = row['StartTime (UTC)']
        end_time_value = row['EndTime (UTC)']
        instrument_end_time_value = row['Instrument EndTime (UTC)']

        iso_start_time = _datetime_to_iso_utc_z(start_time_value)
        iso_end_time = _datetime_to_iso_utc_z(end_time_value)
        iso_instrument_end_time = _datetime_to_iso_utc_z(instrument_end_time_value)

        if iso_start_time is not None:
            instrument_record['start_time'] = iso_start_time
        if iso_end_time is not None:
            instrument_record['end_time'] = iso_end_time
        if iso_instrument_end_time is not None:
            instrument_record['instrument_end_time'] = iso_instrument_end_time

        parsed_end_time = _parse_csv_datetime(end_time_value)
        parsed_instrument_end_time = _parse_csv_datetime(instrument_end_time_value)
        if parsed_end_time is not None and parsed_instrument_end_time is not None:
            instrument_record['time_drift_secs'] = (
                parsed_instrument_end_time - parsed_end_time
            ).total_seconds()

        instrument_counts[instrument_type] = instrument_counts.get(instrument_type, 0) + 1
        instrument_name_key = f"{instrument_type}/{instrument_counts[instrument_type]}"
        imported_instruments[instrument_name_key] = instrument_record
    
    if len(imported_instruments) == 0:
        raise ValueError(f"No instrument rows with valid names were found in {os.path.basename(csv_path)}.")
    
    deployment_info['deployments'][deployment_name]['instruments'] = imported_instruments
    save_deployment_info(buoy_name, deployment_info)

    return load_deployment_info(buoy_name)['deployments'][deployment_name]['instruments']



def add_deployment(buoy_name, deployment_key, deployment_data):
    
    _ensure_deployment_info_file_for_add(buoy_name, interactive=False)
    
    deployment_info = load_deployment_info(buoy_name)
    
    if deployment_key in deployment_info['deployments']:
        raise ValueError(f"Deployment '{deployment_key}' already exists for {buoy_name}. Use update_deployment to modify it.")
    
    deployment_data['status'] = _validate_deployment_status(
        deployment_data.get('status'),
        required=True
    )
    deployment_data = _coerce_deployment_instrument_serial_numbers(deployment_data)
    
    deployment_info['deployments'][deployment_key] = deployment_data
    save_deployment_info(buoy_name, deployment_info)



def update_deployment(buoy_name, deployment_key, updates):
    
    _ensure_deployment_info_file_for_update(buoy_name, interactive=False)
    
    deployment_info = load_deployment_info(buoy_name)
    
    if deployment_key not in deployment_info['deployments']:
        raise KeyError(f"Deployment '{deployment_key}' not found for {buoy_name}.")
    
    if 'status' in updates:
        updates['status'] = _validate_deployment_status(updates.get('status'), required=False)
    updates = _coerce_deployment_instrument_serial_numbers(updates)
    
    deployment_info['deployments'][deployment_key].update(updates)
    save_deployment_info(buoy_name, deployment_info)



def print_nemo_info(buoy_name, deployment_name=None):
    
    deployment_info = load_deployment_info(buoy_name)
    deployments = deployment_info.get('deployments', {})
    deployment_names = list(deployments.keys())
    
    if deployment_name is None:
        print(f"Buoy Name: {deployment_info.get('buoy_name', buoy_name)}")
        print(f"Total Deployments: {len(deployment_names)}")
        print("Deployment Names:")
        
        if len(deployment_names) == 0:
            print("  - None")
        else:
            for name in deployment_names:
                print(f"  - {name}")
        
        return
    
    if deployment_name not in deployments:
        raise KeyError(f"Deployment '{deployment_name}' not found for {buoy_name}.")
    
    deployment_data = deployments[deployment_name]
    print(f"Buoy Name: {deployment_info.get('buoy_name', buoy_name)}")
    print(f"Deployment Name: {deployment_name}")
    print(json.dumps(deployment_data, indent=2))



def _prompt_required_text(prompt_text):
    
    while True:
        value = input(prompt_text).strip()
        if value != '':
            return value
        print('Value is required. Please try again.')



def _prompt_float(prompt_text, required=False):
    
    while True:
        value = input(prompt_text).strip()
        if value == '':
            if required:
                print('Value is required. Please try again.')
                continue
            return None
        try:
            return float(value)
        except ValueError:
            print('Please enter a valid number.')



def _prompt_int(prompt_text, required=False):
    
    while True:
        value = input(prompt_text).strip()
        if value == '':
            if required:
                print('Value is required. Please try again.')
                continue
            return None
        try:
            return int(value)
        except ValueError:
            print('Please enter a valid integer.')



def _prompt_optional_text(prompt_text):
    
    value = input(prompt_text).strip()
    if value == '':
        return None
    return value



def _prompt_deployment_status(required=False):
    
    status_prompt = f"Deployment status ({'/'.join(VALID_DEPLOYMENT_STATUSES)})"
    if required:
        status_prompt = status_prompt + ': '
    else:
        status_prompt = status_prompt + ' (blank to keep): '
    
    while True:
        status_value = input(status_prompt).strip()
        if status_value == '':
            if required:
                print('Value is required. Please try again.')
                continue
            return None
        
        try:
            return _validate_deployment_status(status_value, required=required)
        except ValueError as e:
            print(e)



def _prompt_instruments():
    
    instruments = {}
    include_instruments = input('Add instrument info? (y/n): ').strip().lower()
    if include_instruments not in ['y', 'yes']:
        return instruments
    
    adcp_model = _prompt_optional_text('ADCP model (blank to skip): ')
    adcp_sn = _prompt_optional_text('ADCP serial number (blank to skip): ')
    adcp_notes = _prompt_optional_text('ADCP notes (blank to skip): ')
    if adcp_model is not None or adcp_sn is not None or adcp_notes is not None:
        instruments['adcp'] = {}
        if adcp_model is not None:
            instruments['adcp']['model'] = adcp_model
        if adcp_sn is not None:
            instruments['adcp']['sn'] = adcp_sn
        if adcp_notes is not None:
            instruments['adcp']['notes'] = adcp_notes
    
    ctd_model = _prompt_optional_text('CTD model (blank to skip): ')
    ctd_sn = _prompt_optional_text('CTD serial number (blank to skip): ')
    ctd_notes = _prompt_optional_text('CTD notes (blank to skip): ')
    if ctd_model is not None or ctd_sn is not None or ctd_notes is not None:
        instruments['ctd'] = {}
        if ctd_model is not None:
            instruments['ctd']['model'] = ctd_model
        if ctd_sn is not None:
            instruments['ctd']['sn'] = ctd_sn
        if ctd_notes is not None:
            instruments['ctd']['notes'] = ctd_notes
    
    return instruments



def interactive_add_deployment():
    
    print('--- Add Deployment (Interactive) ---')
    
    buoy_name = _prompt_required_text('Buoy name: ')
    
    try:
        can_continue = _ensure_deployment_info_file_for_add(buoy_name, interactive=True)
        if not can_continue:
            return
    except Exception as e:
        print(f'Failed to initialize deployment info file: {e}')
        return
    
    deployment_key = _prompt_required_text('Deployment name/key: ')
    
    deployment_data = {
    }
    deployment_data['start'] = _prompt_required_text('Start time (ISO, e.g., 2024-07-10T17:45:00Z): ')
    end_time = _prompt_optional_text('End time (ISO, blank if active): ')
    if end_time is not None:
        deployment_data['end'] = end_time
    deployment_data['status'] = _prompt_deployment_status(required=True)
    deployment_data['latitude'] = _prompt_float('Latitude: ', required=True)
    deployment_data['longitude'] = _prompt_float('Longitude: ', required=True)
    deployment_data['depth'] = _prompt_int('Depth (m): ', required=True)
    
    
    
    instruments = _prompt_instruments()
    if len(instruments) > 0:
        deployment_data['instruments'] = instruments
    
    try:
        add_deployment(buoy_name, deployment_key, deployment_data)
        print(f"Added deployment '{deployment_key}' for {buoy_name}.")
        print_nemo_info(buoy_name, deployment_key)
    except Exception as e:
        print(f'Failed to add deployment: {e}')



def interactive_update_deployment():
    
    print('--- Update Deployment (Interactive) ---')
    
    buoy_name = _prompt_required_text('Buoy name: ')
    
    try:
        can_continue = _ensure_deployment_info_file_for_update(buoy_name, interactive=True)
        if not can_continue:
            return
    except Exception as e:
        print(f'Failed to initialize deployment info file: {e}')
        return
    
    deployment_key = _prompt_required_text('Deployment name/key: ')
    
    try:
        print('Current deployment info:')
        print_nemo_info(buoy_name, deployment_key)
    except Exception as e:
        print(f'Could not print current deployment info: {e}')
    
    print('Enter update JSON (blank to use guided prompts).')
    print('Example: {"depth": 55, "end": "2024-10-31T00:20:00Z"}')
    update_json = input('Updates JSON: ').strip()
    
    try:
        if update_json != '':
            updates = json.loads(update_json)
            if not isinstance(updates, dict):
                raise ValueError('Updates JSON must be an object/dictionary.')
        else:
            updates = {}
            start_time = _prompt_optional_text('New start time (blank to keep): ')
            status = _prompt_deployment_status(required=False)
            end_time = _prompt_optional_text('New end time (blank to keep): ')
            latitude = _prompt_float('New latitude (blank to keep): ', required=False)
            longitude = _prompt_float('New longitude (blank to keep): ', required=False)
            depth = _prompt_int('New depth (blank to keep): ', required=False)
            
            if start_time is not None:
                updates['start'] = start_time
            if status is not None:
                updates['status'] = status
            if end_time is not None:
                updates['end'] = end_time
            if latitude is not None:
                updates['latitude'] = latitude
            if longitude is not None:
                updates['longitude'] = longitude
            if depth is not None:
                updates['depth'] = depth
            
            instruments = _prompt_instruments()
            if len(instruments) > 0:
                updates['instruments'] = instruments
            
            if len(updates) == 0:
                print('No updates entered. Nothing to do.')
                return
        
        update_deployment(buoy_name, deployment_key, updates)
        print(f"Updated deployment '{deployment_key}' for {buoy_name}.")
        print_nemo_info(buoy_name, deployment_key)
    except Exception as e:
        print(f'Failed to update deployment: {e}')



def interactive_print_nemo_info():
    
    print('--- Buoy Info (Interactive) ---')
    buoy_name = _prompt_required_text('Buoy name: ')
    deployment_name = _prompt_optional_text('Deployment name (blank for high-level summary): ')
    
    try:
        if deployment_name is None:
            print_nemo_info(buoy_name)
        else:
            print_nemo_info(buoy_name, deployment_name)
    except Exception as e:
        print(f'Failed to load buoy info: {e}')


def interactive_import_deployment_instruments():

    print('--- Import Deployment Instruments (Interactive) ---')
    buoy_name = _prompt_required_text('Buoy name: ')
    deployment_name = _prompt_required_text('Deployment name/key: ')

    try:
        imported_instruments = import_deployment_csv_to_json(buoy_name, deployment_name)
        print(
            f"Imported {len(imported_instruments)} instrument records into "
            f"'{buoy_name}' deployment '{deployment_name}'."
        )
    except Exception as e:
        print(f'Failed to import deployment instruments: {e}')



def run_deployments_menu():
    
    while True:
        print('=== Buoy Deployments Menu ===')
        print('1) Show buoy info')
        print('2) Add deployment')
        print('3) Update deployment')
        print('4) Import deployment instruments from CSV')
        print('5) Exit')
        
        choice = input('Choose an option [1-5]: ').strip()
        
        if choice == '1':
            interactive_print_nemo_info()
        elif choice == '2':
            interactive_add_deployment()
        elif choice == '3':
            interactive_update_deployment()
        elif choice == '4':
            interactive_import_deployment_instruments()
        elif choice == '5':
            print('Exiting menu.')
            break
        else:
            print('Invalid choice. Please select 1, 2, 3, 4, or 5.')



if __name__ == '__main__':
    run_deployments_menu()