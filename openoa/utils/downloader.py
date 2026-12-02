"""This module provides functions for downloading files, including arbitrary files, files from Zenodo,
and reanalysis data.

It contains functions for downloading long-term historical atmospheric data from the MERRA2 and
ERA5 reanalysis products and returning as pandas DataFrames and saving data in csv files. The
module contains functions for downloading either monthly or hourly reanalysis data for a time
period of interest using NASA Goddard Earth Sciences Data and Information Services Center (GES
DISC) for MERRA2 and the Copernicus Climate Data Store (CDS) API for ERA5. These functions could be
modified to get other data sources available on GES DISC and CDS if desired.

To use this module to download reanalysis data users must first create user accounts and save user
credential files locally. Instructions can be found at
https://disc.gsfc.nasa.gov/information/documents?title=Data%20Access#python-requests and
https://cds.climate.copernicus.eu/how-to-api

In addition you can download reanalysis data directly from these source:

* Hourly MERRA2 data can be downloaded directly from NASA GES DISC by selecting the
  "Subset / Get Data" link on the following webpage:
  https://disc.gsfc.nasa.gov/datasets/M2T1NXSLV_5.12.4/summary. Specific dates, variables, and
  coordinates can be selected using the OPeNDAP or GES DISC Subsetter download methods.

* Hourly ERA5 data can be downloaded using either the CDS web interface or the CDS API, as
  explained here: https://confluence.ecmwf.int/display/CKB/How+to+download+ERA5. Data for specific
  dates, variables, and coordinates can be downloaded using the CDS web interface via the "Download
  data" tab here:
  https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview.
  Instructions for using the CDS Toolbox API to download ERA5 data programatically is found here:
  https://cds.climate.copernicus.eu/how-to-api (note that the "reanalysis-era5-single-levels" dataset
  should generally be used).
"""

from __future__ import annotations

import hashlib
import datetime
import tempfile
from pathlib import Path
from zipfile import ZipFile
from collections.abc import Iterable

import numpy as np
import cdsapi
import pandas as pd
import xarray as xr
import requests
import earthaccess
from tqdm import tqdm
from pydap.net import create_session
from requests.exceptions import SSLError

from openoa.utils import met_data_processing as met
from openoa.logging import logging


logger = logging.getLogger()


BYTES_MB = 1024 * 104


def download_file(url: str, outfile: str | Path) -> None:
    """Download a file from the web, based on its url, and save to the outfile.

    Args:
        url(:obj:`str`): Url of data to download.
        outfile(:obj:`str` | :obj:`Path`): File path to which the download is saved.

    Raises:
        HTTPError: If unable to access url.
        Exception: If the request failed for another reason.

    """
    outfile = Path(outfile).resolve()
    result = requests.get(url, stream=True)

    try:
        result.raise_for_status()
        try:
            with outfile.open("wb") as f:
                for chunk in tqdm(result.iter_content(chunk_size=BYTES_MB), desc="MB downloaded"):
                    if chunk:
                        f.write(chunk)

            logger.info(f"Contents of {url} written to {outfile}")

        except Exception as e:
            logger.error(e)
            raise

    except requests.exceptions.HTTPError as eh:
        logger.error(eh)
        raise

    except Exception as e:
        logger.error(e)
        raise


def download_zenodo_data(record_id: int, outfile_path: str | Path) -> None:
    """Download data from Zenodo based on the Zenodo record_id.

    The following files will be saved to the asset data folder:

        1. record_details.json, which details the Zenodo api details.
        2. all files available for the record_id.

    Args:
        record_id(:obj:`int`): The Zenodo record id.
        outfile_path(:obj:`str` | :obj:`Path`): Path to save files to.

    """
    url_zenodo = r"https://zenodo.org/api/records/"
    r = requests.get(f"{url_zenodo}{record_id}")

    r_json = r.json()

    logger.info("======")
    logger.info("Title: " + r_json["metadata"]["title"])
    logger.info("Version: " + r_json["metadata"]["version"])
    logger.info("URL: " + r_json["links"]["latest_html"])
    logger.info("Record DOI: " + r_json["doi"])
    logger.info("License: " + r_json["metadata"]["license"]["id"])
    logger.info("======\n")

    # create outfile_path if it does not exist
    outfile_path = Path(outfile_path).resolve()
    if not outfile_path.exists():
        outfile_path.mkdir(parents=True)

    # save record details to json file
    outfile = outfile_path / "record_details.json"

    with outfile.open("wb") as f:
        f.write(r.content)

    # download all files
    files = r_json["files"]
    for f in files:
        url_file = f["links"]["self"]

        outfile = outfile_path / (file_name := f["key"])

        # check if file exists
        if outfile.exists():
            # if it does check the checksum is correct
            with outfile.open("rb") as f_check:
                file_hash = hashlib.md5()
                while chunk := f_check.read(8192):
                    file_hash.update(chunk)

            if f["checksum"][4:] == file_hash.hexdigest():
                logger.info(f"File already exists: {file_name}")

            # download and unzip if the checksum isn't correct
            else:
                logger.info(f"Downloading: {file_name}")
                logger.info(f"File size: {f['size'] / (BYTES_MB):,.2f} MB")

                download_file(url_file, outfile)

                logger.info(f"Saved to: {outfile}\n")

                if outfile.suffix == ".zip":
                    with ZipFile(outfile) as zipfile:
                        zipfile.extractall(outfile_path)

        # download and unzip if the file doesn't exist
        else:
            logger.info(f"\nDownloading: {file_name}")
            logger.info(f"File size: {f['size'] / (BYTES_MB):,.2f} MB")

            download_file(url_file, outfile)

            logger.info(f"Saved to: {outfile}\n")

            if outfile.suffix == ".zip":
                with ZipFile(outfile) as zipfile:
                    zipfile.extractall(outfile_path)


def get_era5_monthly(
    lat: float,
    lon: float,
    save_pathname: str | Path,
    save_filename: str,
    start_date: str = "2000-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Get ERA5 data directly from the CDS service. This requires registration on the CDS service.
    See registration details at: https://cds.climate.copernicus.eu/how-to-api.

    This function returns monthly ERA5 data from the "ERA5 monthly averaged data on single levels
    from 1959 to present" dataset at the nearest grid point to the provided coordinates. See
    further details regarding the dataset at:
    https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means.
    Only 10m wind speed, the temperature at 2m, and the surface pressure are downloaded here.

    As well as returning the data as a dataframe, the data is also saved as a csv file with the
    concatenated data. These are located in the "save_pathname" directory, with "save_filename"
    prefix. This allows future loading without download from the CDS service.

    Args:
        lat(:obj:`float`): Latitude in WGS 84 spatial reference system (decimal degrees).
        lon(:obj:`float`): Longitude in WGS 84 spatial reference system (decimal degrees).
        save_pathname(:obj:`str` | :obj:`Path`): The path where the downloaded reanalysis data will
            be saved.
        save_filename(:obj:`str`): The file name used to save the downloaded reanalysis data.
        start_date(:obj:`str`): The starting year and month that data is downloaded for. This
            should be provided as a string in the format "YYYY-MM". Defaults to "2000-01".
        end_date(:obj:`str`): The final year and month that data is downloaded for. This should be
            provided as a string in the format "YYYY-MM". Defaults to current year and most recent
            month with full data, accounting for the fact that the ERA5 monthly dataset is released
            around the the 6th of the month.

    Returns:
        df(:obj:`dataframe`): A dataframe containing time series of the requested reanalysis
            variables:
            1. windspeed_ms: the wind speed in m/s at 10m height.
            2. temperature_K: air temperature in Kelvin at 2m height.
            3. surf_pres_Pa: surface pressure in Pascals.

    Raises:
        ValueError: If the start_date is greater than the end_date.
        Exception: If unable to connect to the cdsapi client.

    """
    logger.info("Please note access to ERA5 data requires registration")
    logger.info("Please see: https://cds.climate.copernicus.eu/api-how-to")

    # set up cds-api client
    try:
        c = cdsapi.Client()
    except Exception as e:
        logger.error("Failed to make connection to cds")
        logger.error("Please see https://cds.climate.copernicus.eu/api-how-to for help")
        logger.error(e)
        raise

    # create save_pathname if it does not exist
    save_pathname = Path(save_pathname).resolve()
    if not save_pathname.exists():
        save_pathname.mkdir(parents=True)

    # get the current date minus 37 days to find the most recent full month of data
    now = datetime.datetime.now() - datetime.timedelta(days=37)

    # assign end_year to current year if not provided by the user
    if end_date is None:
        end_date = f"{now.year}-{now.month:02}"

    # convert dates to datetime objects
    start_date = datetime.datetime.strptime(start_date, "%Y-%m")
    end_date = datetime.datetime.strptime(end_date, "%Y-%m")

    # check that the start and end dates are the right way around
    if start_date > end_date:
        logger.error("The start_date should be less than or equal to the end_date")
        logger.error(f"start_date = {start_date.date()}, end_date = {end_date.date()}")
        raise ValueError("The start_date should be less than or equal to the end_date")

    # list all dates that will be downloaded
    dates = pd.date_range(start=start_date, end=end_date, freq="MS", inclusive="both")

    # find the nearest coordinate grid point
    node_spacing = 0.25
    lat_nearest = node_spacing * np.round(lat / node_spacing)
    lon_nearest = node_spacing * np.round(lon / node_spacing)

    # Get data for 9 nearest grid points
    # See: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means?tab=form
    # for formulating other requests from cds
    cds_dataset = "reanalysis-era5-single-levels-monthly-means"
    cds_request = {
        "product_type": "monthly_averaged_reanalysis",
        "format": "netcdf",
        "variable": [
            "10m_wind_speed",
            "2m_temperature",
            "surface_pressure",
        ],
        "year": None,
        "month": None,
        "time": ["00:00"],
        "area": [
            lat_nearest + node_spacing,
            lon_nearest - node_spacing,
            lat_nearest - node_spacing,
            lon_nearest + node_spacing,
        ],
    }

    # download the data
    for date in dates:
        outfile = save_pathname / f"{save_filename}_{date.year}{date.month:02}.nc"

        if not outfile.is_file():
            logger.info(f"Downloading ERA5: {outfile}")

            try:
                cds_request.update({"year": date.year, "month": date.month})
                c.retrieve(cds_dataset, cds_request, outfile)

            except Exception as e:
                logger.error(f"Failed to download ERA5: {outfile}")
                logger.error(e)

    # get the saved data
    ds_nc = xr.open_mfdataset(str(save_pathname / f"{save_filename}*.nc"))

    # rename variables to conform with OpenOA
    ds_nc = ds_nc.rename_vars(
        {"si10": "windspeed_ms", "t2m": "temperature_K", "sp": "surf_pres_Pa"}
    )

    # select the central node only for now
    if "expver" in ds_nc.dims:
        sel = ds_nc.sel(expver=1, latitude=lat_nearest, longitude=lon_nearest, method="nearest")
    else:
        sel = ds_nc.sel(latitude=lat_nearest, longitude=lon_nearest, method="nearest")

    # convert to a pandas dataframe
    df = sel.to_dataframe()

    # select required columns
    df = df[["windspeed_ms", "temperature_K", "surf_pres_Pa"]]

    # rename the index to match other datasets
    df.index.name = "datetime"

    # drop any empty rows
    df = df.dropna()

    # crop time series to only the selected time period
    df = df.loc[start_date:end_date]

    # save to csv for easy loading as required
    df.to_csv(save_pathname / f"{save_filename}.csv", index=True)

    # delete downloaded NetCDF files
    for file in save_pathname.glob(f"{save_filename}*.nc"):
        file.unlink()

    return df


def get_era5_hourly(
    lat: float,
    lon: float,
    save_pathname: str | Path,
    save_filename: str,
    start_date: str = "2000-01",
    end_date: str | None = None,
    *,
    calc_derived_vars: bool = False,
) -> pd.DataFrame:
    """Get ERA5 data directly from the CDS service. This requires registration on the CDS service and
    an API key to be saved. See registration and API setup details at:
    https://cds.climate.copernicus.eu/how-to-api.

    This function returns hourly ERA5 data from the "ERA5 hourly data on single levels from 1940 to
    present" dataset at the nearest grid point to the provided coordinates. See further details
    regarding the dataset at:
    https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels.
    U and V components of wind speed at 100 m, temperature at 2 m, and surface pressure are
    downloaded here.

    As well as returning the data as a dataframe, the data is also saved as a csv file with the
    concatenated data. These are located in the "save_pathname" directory, with "save_filename"
    prefix. This allows future loading without download from the CDS service.

    Args:
        lat(:obj:`float`): Latitude in WGS 84 spatial reference system (decimal degrees).
        lon(:obj:`float`): Longitude in WGS 84 spatial reference system (decimal degrees).
        save_pathname(:obj:`str` | :obj:`Path`): The path where the downloaded reanalysis data will
            be saved.
        save_filename(:obj:`str`): The file name used to save the downloaded reanalysis data.
        start_date(:obj:`str`): The starting year, month, and day that data is downloaded for. This
            should be provided as a string in the format "YYYY-MM-DD". Defaults to "2000-01-01".
        end_date(:obj:`str`): The final year, month, and day that data is downloaded for. This should be
            provided as a string in the format "YYYY-MM-DD". Defaults to current date. Note that data
            may not be available yet for the most recent couple months.
        calc_derived_vars (:obj:`bool`, optional): Boolean that specifies whether wind speed, wind
            direction, and air density are computed from the downloaded reanalysis variables and
            saved. Defaults to False.


    Returns:
        df(:obj:`dataframe`): A dataframe containing time series of the requested reanalysis
            variables:
            1. u_ms: the U component of wind speed at a height of 100 m in m/s.
            2. v_ms: the V component of wind speed at a height of 100 m in m/s.
            3. temperature_K: air temperature at a height of 2 m in Kelvin.
            4. surf_pres_Pa: surface pressure in Pascals.

    Raises:
        ValueError: If the start_date is greater than the end_date.

    """
    logger.info("Please note access to ERA5 data requires registration")
    logger.info("Please see: https://cds.climate.copernicus.eu/api-how-to")

    # set up cds-api client
    try:
        c = cdsapi.Client()
    except SSLError:
        print("Skipping certificate verification")  # noqa: T201
        c = cdsapi.Client(verify=False)  # verification error for self-signed certificate

    # create save_pathname if it does not exist
    save_pathname = Path(save_pathname).resolve()
    if not save_pathname.exists():
        save_pathname.mkdir(parents=True)

    # get the current date
    now = datetime.datetime.now()

    # assign end_year to current year if not provided by the user
    if end_date is None:
        end_date = f"{now.year}-{now.month:02}-{now.day:02}"

    # convert dates to datetime objects
    start_date = datetime.datetime.strptime(start_date, "%Y-%m-%d")
    end_date = datetime.datetime.strptime(end_date, "%Y-%m-%d")
    end_date += datetime.timedelta(hours=23, minutes=59)  # include all times in last day

    # check that the start and end dates are the right way around
    if start_date > end_date:
        logger.error("The start_date should be less than or equal to the end_date")
        logger.error(f"start_date = {start_date.date()}, end_date = {end_date.date()}")
        raise ValueError("The start_date should be less than or equal to the end_date")

    # list all years that will be downloaded
    years = list(range(start_date.year, end_date.year + 1))

    # find the nearest coordinate grid point
    node_spacing = 0.25
    lat_nearest = node_spacing * np.round(lat / node_spacing)
    lon_nearest = node_spacing * np.round(lon / node_spacing)

    # Get data for single grid point
    # See: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=form
    # for formulating other requests from cds
    cds_dataset = "reanalysis-era5-single-levels"
    cds_request = {
        "product_type": "reanalysis",
        "format": "netcdf",
        "variable": [
            "100m_u_component_of_wind",
            "100m_v_component_of_wind",
            "2m_temperature",
            "surface_pressure",
        ],
        "year": None,
        "month": None,
        "day": [f"{i:02d}" for i in range(1, 32)],
        "time": [f"{i:02d}:00" for i in range(24)],
        "area": [
            lat_nearest,
            lon_nearest,
            lat_nearest,
            lon_nearest,
        ],
    }

    # download the data
    for year in years:
        # limit to months of interest
        if year == start_date.year:
            if year == end_date.year:
                months = list(range(start_date.month, end_date.month + 1))
            else:
                months = list(range(start_date.month, 12 + 1))
        elif year == end_date.year:
            months = list(range(1, end_date.month + 1))
        else:
            months = list(range(1, 12 + 1))

        # requesting individual months to avoid exceeding data limits
        for month in months:
            outfile = save_pathname / f"{save_filename}_{year}_{month}.nc"

            if not outfile.is_file():
                logger.info(f"Downloading ERA5: {outfile}")

                try:
                    cds_request.update({"year": year, "month": month})
                    c.retrieve(cds_dataset, cds_request, outfile)
                except Exception as e:
                    logger.error(f"Failed to download ERA5: {outfile}")
                    logger.error(e)

    # get the saved data
    ds_nc = xr.open_mfdataset(str(save_pathname / f"{save_filename}*.nc"))

    # rename variables to conform with OpenOA
    ds_nc = ds_nc.rename_vars(
        {"u100": "u_ms", "v100": "v_ms", "t2m": "temperature_K", "sp": "surf_pres_Pa"}
    )

    # select the central node only for now
    if "expver" in ds_nc.dims:
        sel = ds_nc.sel(expver=1, latitude=lat_nearest, longitude=lon_nearest, method="nearest")
    else:
        sel = ds_nc.sel(latitude=lat_nearest, longitude=lon_nearest, method="nearest")

    # convert to a pandas dataframe
    df = sel.to_dataframe()

    # select required columns
    df = df[["u_ms", "v_ms", "temperature_K", "surf_pres_Pa"]]

    # compute derived variables if requested
    if calc_derived_vars:
        df["windspeed_ms"] = np.sqrt(df["u_ms"] ** 2 + df["v_ms"] ** 2)
        df["winddirection_deg"] = met.compute_wind_direction(df["u_ms"], df["v_ms"]).values
        df["rho_kgm-3"] = met.compute_air_density(df["temperature_K"], df["surf_pres_Pa"])

    # rename the index to match other datasets
    df.index.name = "datetime"

    # drop any empty rows
    df = df.dropna()

    # crop time series to only the selected time period
    df = df.loc[start_date:end_date]

    # save to csv for easy loading as required
    df.to_csv(save_pathname / f"{save_filename}.csv", index=True)

    # delete downloaded NetCDF files
    for file in save_pathname.glob(f"{save_filename}*.nc"):
        file.unlink()

    return df


def get_merra2_monthly(
    lat: float | tuple[float, float],
    lon: float | tuple[float, float],
    save_pathname: str | Path,
    save_filename: str,
    start_date: str = "2000-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Get monthly MERRA2 wind speed, temperature, and pressure data directly from the NASA OPeNDAP
    service for access to the Earthdata catalog at a single point (:py:attr:`lat`, :py:attr:`lon` pair)
    or bounding box.

    This function returns monthly MERRA2 data from the "M2IMNXLFO" dataset at the nearest grid
    point to the provided coordinates. See further details regarding the dataset at:
    https://www.earthdata.nasa.gov/data/catalog/ges-disc-m2imnxlfo-5.12.4#overview.
    Only surface wind speed, temperature and surface pressure are downloaded here.

    As well as returning the data as a dataframe, the data is also saved as a csv file with the
    concatenated data. These are located in the "save_pathname" directory, with "save_filename"
    prefix. This allows future loading without download from the CDS service.

    See https://nasa-openscapes.github.io/earthdata-cloud-cookbook/tutorials/Earthdata_Cloud__Data_Access_OPeNDAP_Example.html
    for more information on using OPeNDAP for data access, including API access requirements.

    Args:
        lat(:obj:`float` | :obj:`tuple`[float, float]): Latitude in WGS 84 spatial reference system (decimal degrees),
            or tuple with minimum and maximum latitude values to act as a bounding box.
        lon(:obj:`float` | :obj:`tuple`[float, float]): Longitude in WGS 84 spatial reference system (decimal degrees)
            or tuple with minimum and maximum longitude values to act as a bounding box.
        save_pathname(:obj:`str` | :obj:`Path`): The path where the downloaded reanalysis data will
            be saved.
        save_filename(:obj:`str`): The file name used to save the downloaded reanalysis data.
        start_date(:obj:`str`): The starting year and month that data is downloaded for. This
            should be provided as a string in the format "YYYY-MM". Defaults to "2000-01".
        end_date(:obj:`str`): The final year and month that data is downloaded for. This should be
            provided as a string in the format "YYYY-MM". Defaults to current year and most recent
            month.

    Returns:
        df(:obj:`dataframe`): A dataframe containing time series of the requested reanalysis
            variables:

            1. windspeed_ms: the surface wind speed in m/s.
            2. temperature_K: surface air temperature in Kelvin.
            3. surf_pres_Pa: surface pressure in Pascals.

            If multiple values were provided for :py:attr:`lat` and :py:attr:`lon`, then the first
            two columns will be "lat" and "lon" values contained within the bounding box.

    Raises:
        ValueError: If the start_year is greater than the end_year.

    """
    logger.info("Please note access to MERRA2 data requires registration")
    logger.info(
        "Please see: https://nasa-openscapes.github.io/earthdata-cloud-cookbook/tutorials/Earthdata_Cloud__Data_Access_OPeNDAP_Example.html"
    )

    # create save_pathname if it does not exist
    save_pathname = Path(save_pathname).resolve()
    if not save_pathname.exists():
        save_pathname.mkdir(parents=True)

    # get the current date minus 37 days to find the most recent full month of data
    now = datetime.datetime.now() - datetime.timedelta(days=37)

    # assign end_year to current year if not provided by the user
    if end_date is None:
        end_date = f"{now.year}-{now.month:02}"

    # convert dates to datetime objects
    start_date = datetime.datetime.strptime(start_date, "%Y-%m")
    end_date = datetime.datetime.strptime(end_date, "%Y-%m")

    # check that the start and end dates are the right way around
    if start_date > end_date:
        logger.error("The start_date should be less than or equal to the end_date")
        logger.error(f"start_date = {start_date.date()}, end_date = {end_date.date()}")
        raise ValueError("The start_date should be less than or equal to the end_date")

    kwargs = {"temporal": (start_date, end_date)}
    use_point = True
    if isinstance(lat, float) and isinstance(lon, float):
        kwargs.update({"point": (lon, lat)})
    elif isinstance(lat, Iterable) and isinstance(lon, Iterable):
        if len(lat) != 2 or len(lon) != 2:
            raise ValueError("'lat' and 'lon' must only have 2 values when using a bounding box.")
        lon = (min(lon), max(lon))
        lat = (min(lat), max(lat))
        kwargs.update({"bounding_box": (lon[0], lat[0], lon[1], lat[1])})
        use_point = False
    else:
        raise ValueError("'lat' and 'lon' must both be floats or length-2 tuples of floats.")

    _auth = earthaccess.login(strategy="netrc")
    results = earthaccess.search_data(doi="10.5067/11F99Y6TXN99", **kwargs)
    session = create_session()

    opendap_urls = []
    variables = "%3B/".join(("PS", "SPEEDLML", "TLML", "time", "lat", "lon"))
    for item in results:
        for urls in item["umm"]["RelatedUrls"]:
            if "OPENDAP" in urls.get("Description", "").upper():
                url = f"{urls['URL'].replace('https', 'dap4')}?dap4.ce=/{variables}"
                opendap_urls.append(url)

    ds = xr.open_mfdataset(opendap_urls, engine="pydap", session=session)
    if use_point:
        lat_points = [lat]
        lon_points = [lon]
    else:
        lat_points = ds.lat.where((ds.lat >= lat[0]) & (ds.lat <= lat[1]), drop=True).values
        lon_points = ds.lon.where((ds.lon >= lon[0]) & (ds.lon <= lon[1]), drop=True).values

    ds = ds.sel(lat=lat_points, lon=lon_points, method="nearest")
    col_map = {
        "SPEEDLML": "windspeed_ms",
        "TLML": "temperature_K",
        "PS": "surf_pres_Pa",
        "time": "datetime",
    }
    df = (
        ds.to_dataframe(dim_order=["lat", "lon", "time"])
        .reset_index(drop=False)
        .drop(columns=["lat", "lon"] if use_point else [])
        .rename(columns=col_map)
        .dropna()
        .set_index("datetime")
    )

    df.to_csv(save_pathname / f"{save_filename}.csv", index=True)

    return df


def get_merra2_hourly(
    lat: float | tuple[float, float],
    lon: float | tuple[float, float],
    save_pathname: str | Path,
    save_filename: str,
    start_date: str = "2000-01",
    end_date: str | None = None,
    *,
    calc_derived_vars: bool = False,
) -> pd.DataFrame:
    """Get hourly MERRA2 directional wind speed, temperature, and pressure data directly from the NASA
    OPeNDAP service for access to the Earthdata catalog at a single point (:py:attr:`lat`,
    :py:attr:`lon` pair) or bounding box.

    This function returns hourly MERRA2 data from the "M2T1NXSLV" dataset at the nearest grid point
    to the provided coordinates. U and V components of wind speed at 50 m, temperature at 2 m, and
    surface pressure are downloaded here. See
    https://nasa-openscapes.github.io/earthdata-cloud-cookbook/tutorials/Earthdata_Cloud__Data_Access_OPeNDAP_Example.html
    for more information on using OPeNDAP for data access, including API access requirements.

    To limit memory consumption, the download will be chunked to 10 files per iteration, then
    geographically filtered based on :py:attr:`lat` and :py:attr:`lon`, with the intermediary
    results saved to a temporary directory within :py:attr:`save_pathname` that is automatically
    cleaned up after all downloads are completed and reloaded into memory.

    As well as returning the data as a dataframe, the data is also saved as a csv file with the
    concatenated data. These are located in the "save_pathname" directory, with "save_filename"
    prefix. This allows future loading without download from the CDS service.

    Args:
        lat(:obj:`float` | :obj:`tuple`[float, float]): Latitude in WGS 84 spatial reference system (decimal degrees),
            or tuple with minimum and maximum latitude values to act as a bounding box.
        lon(:obj:`float` | :obj:`tuple`[float, float]): Longitude in WGS 84 spatial reference system (decimal degrees)
            or tuple with minimum and maximum longitude values to act as a bounding box.
        save_pathname(:obj:`str` | :obj:`Path`): The path where the downloaded reanalysis data will
            be saved.
        save_filename(:obj:`str`): The file name used to save the downloaded reanalysis data.
        start_date(:obj:`str`): The starting year, month, and day that data is downloaded for. This
            should be provided as a string in the format "YYYY-MM-DD". Defaults to "2000-01-01".
        end_date(:obj:`str`): The final year, month, and day that data is downloaded for. This should be
            provided as a string in the format "YYYY-MM-DD". Defaults to current date. Note that data
            may not be available yet for the most recent couple months.
        calc_derived_vars (:obj:`bool`, optional): Boolean that specifies whether wind speed, wind
            direction, and air density are computed from the downloaded reanalysis variables and
            saved. Defaults to False.

    Returns:
        df(:obj:`dataframe`): A dataframe containing time series of the requested reanalysis
            variables

            1. u_ms: the U component of wind speed at a height of 50 m in m/s.
            2. v_ms: the V component of wind speed at a height of 50 m in m/s.
            3. temperature_K: air temperature at a height of 2 m in Kelvin.
            4. surf_pres_Pa: surface pressure in Pascals.

            If multiple values were provided for :py:attr:`lat` and :py:attr:`lon`, then the first
            two columns will be "lat" and "lon" values contained within the bounding box.

    Raises:
        ValueError: If the start_date is greater than the end_date.

    """
    logger.info("Please note access to MERRA2 data requires registration")
    logger.info(
        "Please see: https://nasa-openscapes.github.io/earthdata-cloud-cookbook/tutorials/Earthdata_Cloud__Data_Access_OPeNDAP_Example.html"
    )

    # create save_pathname if it does not exist
    save_pathname = Path(save_pathname).resolve()
    if not save_pathname.exists():
        save_pathname.mkdir(parents=True)

    # get the current date
    now = datetime.datetime.now()

    # assign end_year to current year if not provided by the user
    if end_date is None:
        end_date = f"{now.year}-{now.month:02}-{now.day:02}"

    # convert dates to datetime objects
    start_date = datetime.datetime.strptime(start_date, "%Y-%m-%d")
    end_date = datetime.datetime.strptime(end_date, "%Y-%m-%d")
    end_date += datetime.timedelta(hours=23, minutes=59)  # include all times in last day

    # check that the start and end dates are the right way around
    if start_date > end_date:
        logger.error("The start_date should be less than or equal to the end_date")
        logger.error(f"start_date = {start_date.date()}, end_date = {end_date.date()}")
        raise ValueError("The start_date should be less than or equal to the end_date")

    kwargs = {"temporal": (start_date, end_date)}
    use_point = True
    if isinstance(lat, float) and isinstance(lon, float):
        kwargs.update({"point": (lon, lat)})
    elif isinstance(lat, Iterable) and isinstance(lon, Iterable):
        if len(lat) != 2 or len(lon) != 2:
            raise ValueError("'lat' and 'lon' must only have 2 values when using a bounding box.")
        lon = (min(lon), max(lon))
        lat = (min(lat), max(lat))
        kwargs.update({"bounding_box": (lon[0], lat[0], lon[1], lat[1])})
        use_point = False
    else:
        raise ValueError("'lat' and 'lon' must both be floats or length-2 tuples of floats.")

    _auth = earthaccess.login(strategy="netrc")
    results = earthaccess.search_data(doi="10.5067/VJAFPLI1CSIV", **kwargs)
    session = create_session()

    # Additional noteworthy variables excluded from the query
    # QV2M, QV10M - specific humidity at 2 & 10 meters
    # T2MDEW, T2MWET - dew point and wet bulb temp at 2 meters
    # T10M - air temp at 10 m
    # U2M, U10M, V2M, V10M - U & V wind speed at 2 & 10 meters
    opendap_urls = []
    variables = "%3B/".join(("PS", "U50M", "V50M", "T2M", "time", "lat", "lon"))
    for item in results:
        for urls in item["umm"]["RelatedUrls"]:
            if "OPENDAP" in urls.get("Description", "").upper():
                url = f"{urls['URL'].replace('https', 'dap4')}?dap4.ce=/{variables}"
                opendap_urls.append(url)

    # Set default lat/lon filter, and update in first loop iteration if using a bounding box
    lat_points = [lat]
    lon_points = [lon]

    chunk = 10  # 10 datasets at a time to reduce memory consumption (30 days is ~2.4 GB)
    with tempfile.TemporaryDirectory(dir=save_pathname) as temp_dir:
        temp_path = Path(temp_dir).resolve()
        for i, url_subset in tqdm(
            enumerate([opendap_urls[i : i + chunk] for i in range(0, len(opendap_urls), chunk)]),
            unit="",
            unit_scale=chunk,
            desc="files downloaded",
        ):
            ds = xr.open_mfdataset(url_subset, engine="pydap", session=session)
            if i == 0 and not use_point:
                lat_points = ds.lat.where((ds.lat >= lat[0]) & (ds.lat <= lat[1]), drop=True).values
                lon_points = ds.lon.where((ds.lon >= lon[0]) & (ds.lon <= lon[1]), drop=True).values
            ds.sel(lat=lat_points, lon=lon_points, method="nearest").to_netcdf(
                temp_path / f"merra2_hourly{i}.nc"
            )
        ds = xr.open_mfdataset(str(temp_path / "merra2_hourly*.nc"), engine="netcdf4")

    col_map = {
        "U50M": "u_ms",
        "V50M": "v_ms",
        "T2M": "temperature_K",
        "PS": "surf_pres_Pa",
        "time": "datetime",
    }
    df = (
        ds.to_dataframe(dim_order=["time", "lat", "lon"])
        .reset_index(drop=False)
        .drop(columns=["lat", "lon"] if use_point else [])
        .rename(columns=col_map)
        .dropna()
        .set_index("datetime")
    )
    df.index = df.index.floor("h")  # MERRA2 hourly timesteps are at 30 minutes, not bottom of hour

    if calc_derived_vars:
        df["windspeed_ms"] = np.sqrt(df["u_ms"] ** 2 + df["v_ms"] ** 2)
        df["winddirection_deg"] = met.compute_wind_direction(df["u_ms"], df["v_ms"]).values
        df["rho_kgm-3"] = met.compute_air_density(df["temperature_K"], df["surf_pres_Pa"])

    df = df.loc[start_date:end_date]
    df.to_csv(save_pathname / f"{save_filename}.csv", index=True)

    return df
