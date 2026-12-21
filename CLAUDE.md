# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Python scripts that turn instrument data from the NWEM NEMO buoys (Cha'Ba, `chaba`, and NEMO-Subsurface, `nemoss`) into CF/ACDD netCDF files that an ERDDAP server publishes. There are two pipelines:

- **Realtime:** the buoy controllers send msgpack (`.mpk`) files. `nemo_mpk_decode.py` decodes them to per-sensor CSVs. `nemo_ctd.py` and `nemo_met.py` turn those into monthly netCDFs. `nemo_controller_diagnostics.py` and `chaba_buoy_position.py` produce engineering plots, JSON files and position alerts for the website.
- **Recovered:** after recovery, each instrument's downloaded files are processed per deployment: `nemo_adcp.py`, `nemo_sbe37.py`, `nemo_sbe56.py`, `nemo_hydrocat.py` and `nemo_seaphox.py`. `nemo_main.py` runs them in sequence.

The sibling `../landers_datatools` project (seafloor landers) was ported from this one and later gained features that were ported back: instrument time attributes, the clock-drift correction, carbonate proxies, plots and deployment-JSON ordering. When changing shared logic, check how landers does it, but don't copy it blindly. Both projects have had bugs the other didn't.

There are no tests and no linter. The repository is git; commit only when asked.

## Running

Environment: `conda env create -f environment.yml` creates the `nemodata` env (Python 3.11, pandas 3, seabirdscientific 3, PyCO2SYS). The user also runs the base Anaconda Python at `C:\ProgramData\anaconda3` (pandas 2.3, seabirdscientific 2.7). Code must work on both, so don't pin old versions to fix breakage; adapt the code instead.

**Call the env's python with `-s`** (`C:\Users\APLUser\.conda\envs\nemodata\python.exe -s ...`), or activate the env. `PYTHONNOUSERSITE=1` is set only on activation. Otherwise stale packages in `%APPDATA%\Python\Python311\site-packages` (old numpy, pandas, xarray) override the env's own. The user chose to keep that folder.

```
python nemo_main.py --process --buoy chaba --deployment chaba25a    # all recovered instruments
python nemo_main.py                                                 # interactive menu
python nemo_main.py --deployments-menu                              # add/update deployment JSONs
python nemo_sbe37.py --buoy chaba --deployment chaba24a --serial 24092
python nemo_adcp.py ...  nemo_sbe56.py ...  nemo_hydrocat.py ...  nemo_seaphox.py ...
python nemo_plots.py [--buoy --deployment --instrument {adcp,sbe37,hydrocat,seaphox,sbe56} --start --end --save --no-show]
python nemo_mpk_decode.py -b <buoy> ;  python nemo_ctd.py -b <buoy> ;  python nemo_met.py -b <buoy>   # realtime
```

**Testing cautions:**
- Outputs go to the real `data_savedir` from `info_jsons/pathdirs.json` (`C:\Users\APLUser\NEMO_Data\netCDFs`), and that folder is published. To test, monkeypatch `nemo_general_functions.get_datalocations` so `savedir` points at the scratchpad, while `datadir` stays the real raw-data folder (`data_basedir`). The wrappers call it as `nemo_funcs.get_datalocations`, so patching the module attribute works. For `nemo_plots`, patch `nemo_plots.recovered_savedir`.
- Run one processing job at a time. Recovered ADCP files are hundreds of MB, and disk space on C: is tight (a few GB free).
- Real raw data for testing is in `C:\Users\APLUser\NEMO_Data\data\<buoy>\<deployment>\`. These made good test cases:
  - chaba25a SBE56 7330/7331: drift −9 and +64 s
  - chaba26a SBE37 28009: has oxygen, good proxies, and a wrong `nvalues` header
  - chaba24a SBE37 24092: no oxygen
  - nemoss23a ADCP 6878: 194 s drift, `three_beam_used` set on a 4-beam unit
- Plot tests: set `MPLBACKEND=Agg` and save to the scratchpad.

## Architecture

- **Configuration (`info_jsons/`):**
  - `pathdirs.json`: data, save, mpk and log folders.
  - `deployments/<buoy>_deployments.json`: buoy metadata and deployments.
  - `oa_proxies.json`: proxy coefficients and PyCO2SYS settings. It must stay strict JSON (no comments).
  - `user_info.json`: email credentials. **Never print or copy its values.**
  - `pathdirs.json`, `user_info.json` and the deployment JSONs have local edits that are deliberately not committed. Leave them alone unless asked.
- **Folders for recovered data:** `get_datalocations(buoy, deployment, inst_type, status)` in `nemo_general_functions.py`:
  - raw data: `<data_basedir>/<buoy>/<deployment>/` (the ADCP adds `adcp/`)
  - output: `<data_savedir>/<buoy>/<deployment>/{adcp,ctd}/`
  - It creates the output folder as a side effect. Only `chaba` and `nemoss` get the subfolders.
- **One wrapper per recovered instrument:** `nemo_sbe37_wrapper`, `nemo_sbe56_wrapper`, `nemo_hydrocat_wrapper`, `nemo_seaphox_wrapper` and `buoy_adcp_wrapper`. Each one:
  1. Loads the deployment and skips it unless `status` is `realtime` or `recovered`.
  2. Without a serial number, loops over the deployment's instruments whose model matches.
  3. Finds files by name tokens (`<deployment>_<inst>_sn<serial>`).
  4. Parses, corrects the time, trims to the deployment window, runs QARTOD (`nemo_qartod.py`) and writes the netCDF.
- **netCDF writers:**
  - `make_ctd_netCDF` (SBE37, HydroCAT and SeapHOx) writes `<buoy>_<deployment>_ctd_<model>_<sn>.nc`.
  - `make_thermistor_netCDF` (SBE56) writes `..._thermistor_sbe56_<sn>.nc`. Both are in `nemo_general_functions.py` and write `instrument_depth` (plus the misspelled `insturment_depth`, kept for existing ERDDAP configs).
  - The ADCP writes `<buoy>_<deployment>_adcp_sn<sn>.nc`, plus `_10min`/`_60min` averages, through `adcp_write_netcdf` (temp file, then `shutil.move`, so ERDDAP never reads a half-written file).
  - The CTD and thermistor writers write in place; they do not use a temp file.
  - `nemo_plots.py` depends on all of these file names.
- **Sea-Bird `.cnv` reading:** always go through `nemo_general_functions.read_seabird_cnv`. It gives the seabirdscientific 2.x `InstrumentData` interface (`measurements[name].description/.units`, `_to_dataframe()`, `interval_s`, `start_time`) on both 2.x and 3.x; 3.x returns an xarray Dataset. It also recovers from files whose `# nvalues` header doesn't match the data lines, which 3.x rejects.
- **Carbonate proxies (SBE37 only):**
  - `coastal_OA_proxy_functions.calculate_proxies` computes TA, DIC, pH, Ω calcite, Ω aragonite and pCO₂ from T, S, P and DO, using the buoy's own lon/lat.
  - The method is set by `OA_PROXY_METHOD` (`alin2026` or `chu2020`) and `OA_PROXY_USE_CO2SYS` at the top of `nemo_sbe37.py`.
  - Only physically valid samples go to PyCO2SYS. One bad value would otherwise abort the whole array, so invalid samples become NaN.
  - The proxy variables and the `co2sys_*` and `carbonate_proxy_*` attributes are written by `write_proxy_netcdf_variables`, called from `make_ctd_netCDF` when `nemo_info['oa_proxy']` is set.
  - If the proxy step fails, the file is still written without the proxies.
- **Realtime files:** monthly netCDFs in `<data_savedir>/realtime/<buoy>/{ctd,met}/`. They are separate from the recovered pipeline and don't use the deployment instrument records for timing.
- **Realtime wind (`nemo_met.py`):**
  - Each 1 Hz Vaisala sample is rotated to true north using the buoy compass heading (`psi`) and the NOAA magnetic declination, in `rotate_vaisala_winds`.
  - `get_filelists` returns per-instrument file lists aligned by date, with `None` for missing days. Wind and compass files must be paired by date (see `process_data_wrapper`). Dropping the `None`s from each list separately once paired wind with compass data from 4 days earlier.
  - `wind_speed` is the scalar mean of each burst's speeds; the direction comes from the vector-mean components.
  - Remaining known issue: about −30° direction bias against NDBC 46041. The compass heading is noisy (median change of 37° between 1-s samples, with tilt around 19°).
  - `NWEM_DataProcessing/ORCA_20/ORCA20_Met.py` shares this code; keep the two in step.

## Deployment JSON conventions

The top level holds `buoy_name`, `buoy_title`, `shorthand`, `info_url`, `target_depth`, `mooring_diagram_base`, `institution_info` and `deployments`. Each `deployments.<name>` entry has:
- `start` and `end` (ISO 8601 with Z)
- `status`: `planned`, `realtime` or `recovered`
- `latitude`, `longitude`, `depth`
- `instruments`, keyed `ctd/N` or `adcp/N` (older entries use `adcp1`). Each instrument has `model`, `sn` (text) and optionally:
  - `instrument_depth`
  - `start_time`, `end_time`, `instrument_end_time`
  - `time_drift_secs`: `instrument_end_time − end_time`, positive when the instrument clock was ahead of UTC
  - `notes`

Write deployment JSONs only through `nemo_deployments.save_deployment_info`. It does the following:
- sorts deployments and orders fields (`BUOY_FIELD_ORDER`, `DEPLOYMENT_FIELD_ORDER`, `INSTRUMENT_FIELD_ORDER`)
- orders instruments as ctd/N then adcp/N
- stores serial numbers as text
- fills in the missing one of `end_time` / `instrument_end_time` / `time_drift_secs` when the other two are known (`_complete_clock_fields`), never changing known values
- adds null clock fields (`RECOVERED_INSTRUMENT_TIME_FIELDS`) to instruments of recovered deployments

Existing JSONs are reordered only when next saved. Instruments are matched to files by `find_matching_deployment_instrument(buoy, deployment, type, serial)`. Serial-number matching ignores case.

## Instrument clock times

- **Drift correction:** `nemo_deployments.apply_clock_drift(times, instrument_info, start_deployment, end_deployment)` spreads `time_drift_secs` linearly from the instrument `start_time` to `end_time`.
  - A missing time falls back to the deployment `start`/`end`, then to the data span.
  - It returns `(corrected, applied)`: a Series stays a Series; a list comes back as a list of datetimes.
  - Every recovered wrapper uses it. Don't reimplement it.
- **Only `time` is corrected.** The raw clock is kept in `instrument_time`, from the `instrument_timestamp` column (CTD and thermistor files), or in `controller_timestamp` (ADCP).
- **Global attributes:** `nemo_deployments.instrument_time_attributes(instrument_info, drift_corrected, raw_time_variable)` builds `instrument_start_time`, `instrument_end_time`, `instrument_clock_end_time`, `time_drift_seconds`, `instrument_time_description` and, when a correction was applied, `time_drift_correction`. Only known values are included.
  - The CTD and thermistor writers get the drift flag from `nemo_info['DriftCorrected']`.
  - The ADCP sets these attributes on the final dataset just before writing, because merging with an existing realtime file drops conflicting attributes.

## Things to know

- **pandas 3:** use lower-case offset aliases (`'1h'`, `'30min'`, `'us'`) and `sep=r'\s+'`, not `delim_whitespace`. Check the code runs on both pandas 2.3 (base) and 3.x (`nemodata`).
- **ADCP:**
  - Whether beam 4 is present comes from `fixed_data.number_of_beams`. The PD0 `three_beam_used` bit only means 3-beam solutions are allowed.
  - The RTC hundredths field converts to microseconds × 10000.
  - Beam and instrument coordinates are transformed to earth coordinates in `buoy_adcp_wrapper`; earth-coordinate data passes straight through.
  - `calculate_sound_speed_correction` computes a correction, then deliberately overrides it with 1. The correction is disabled.
  - Without `--serial`, the wrapper finds ADCPs only if the model name contains `adcp`, so `workhorse` records need an explicit serial number.
- **HydroCAT:** the file finder looks for a `hydrocat` token in `.cnv` files. The chaba24a HydroCAT file is `chaba24a_hcat_sn30737.csv`, so it isn't found. This is a known, unresolved issue.
- **`info_jsons/nemo_info.json`** holds `valid_buoy_names` (`chaba`, `nemoss`). The names must match the `<buoy>_deployments.json` file names. `nemo_deployments` reads it only when a buoy's deployment file doesn't exist yet.
- **`info_jsons/user_info.json` is tracked in git** even though `.gitignore` lists it.
- **BLAS:** on this machine the conda-forge MKL BLAS crashes numpy linear algebra with a native error, exit code 0xC06D007F. `environment.yml` therefore pins `libblas=*=*openblas`.
- **`.ipynb_checkpoints/`** holds stale notebook copies and is ignored.
