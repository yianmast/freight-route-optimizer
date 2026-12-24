import math
import os
import re
from io import BytesIO
from typing import Iterable
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

try:
    import pgeocode
except ImportError:  # pragma: no cover - shown as a friendly Streamlit error below
    pgeocode = None


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

st.set_page_config(page_title="Freight Route Optimizer", layout="wide")
st.title("🚚 Freight Route Optimizer")
st.caption(
    "ZIP-based customer locations, road-network mileage from HeiGIT/openrouteservice, "
    "and a mixed-integer shipping-mode comparison. Cost assumptions are illustrative."
)

HEIGIT_MATRIX_URL = "https://api.heigit.org/openrouteservice/v2/matrix"
HEIGIT_SNAP_URL = "https://api.heigit.org/openrouteservice/v2/snap"
METERS_PER_MILE = 1609.344
MAX_MATRIX_ROUTES_PER_REQUEST = 2400  # Stay below the service's 2,500-route matrix limit.
MAX_MATRIX_SOURCE_ROWS = 25
MAX_MULTISTOP_CORRIDOR_MILES = 30.0
ZIP_CENTROID_SNAP_RADIUS_METERS = 5000
EXACT_COORDINATE_SNAP_RADIUS_METERS = 350

# Destination regions. Customer locations are still obtained from uploaded ZIPs or
# the synthetic ZIP catalog; only the candidate pool-point locations are configured here.
REGIONS = {
    "Midwest": {"IL", "IN", "MI", "OH", "WI", "MN", "IA", "MO", "ND", "SD", "NE", "KS"},
    "Northeast": {"CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"},
    "Southeast": {"DE", "DC", "MD", "VA", "WV", "KY", "TN", "NC", "SC", "GA", "FL", "AL", "MS"},
    "South Central": {"AR", "LA", "OK", "TX"},
    "West": {"AK", "AZ", "CA", "CO", "HI", "ID", "MT", "NV", "NM", "OR", "UT", "WA", "WY"},
}

# Pool points are fixed/configured locations. The optimizer considers every pool point
# in the selected destination region. A pool point may serve customer orders only when
# the customer's state equals the pool point's state.
POOL_POINTS = {
    "Chicago, IL": {"latitude": 41.8781, "longitude": -87.6298, "state": "IL", "region": "Midwest"},
    "Newark, NJ": {"latitude": 40.7357, "longitude": -74.1724, "state": "NJ", "region": "Northeast"},
    "Orlando, FL": {"latitude": 28.5383, "longitude": -81.3792, "state": "FL", "region": "Southeast"},
    "Dallas, TX": {"latitude": 32.7767, "longitude": -96.7970, "state": "TX", "region": "South Central"},
    "Los Angeles, CA": {"latitude": 34.0522, "longitude": -118.2437, "state": "CA", "region": "West"},
}


def pool_points_for_region(region: str) -> dict:
    """Return every configured pool point belonging to the selected region."""
    return {
        name: details.copy()
        for name, details in POOL_POINTS.items()
        if details["region"] == region
    }


def clean_zip(value) -> str:
    """Normalize ZIP/ZIP+4 values and Excel-style numeric ZIPs to five digits."""
    if pd.isna(value):
        return ""
    raw = str(value).strip()
    # Excel may serialize a ZIP as e.g. 1234.0; remove the decimal suffix first
    # so the intended leading-zero ZIP becomes 01234 rather than 12340.
    if re.fullmatch(r"\d+\.0+", raw):
        raw = raw.split(".", 1)[0]
    digits = re.sub(r"\D", "", raw)
    if not digits:
        return ""
    return digits[:5].zfill(5)


@st.cache_resource(show_spinner=False)
def get_us_geocoder():
    if pgeocode is None:
        raise RuntimeError(
            "The pgeocode package is not installed. Add pgeocode to requirements.txt and redeploy."
        )
    return pgeocode.Nominatim("us")


@st.cache_data(ttl=30 * 24 * 60 * 60, show_spinner=False)
def geocode_zip_codes(zip_codes: tuple[str, ...]) -> pd.DataFrame:
    """Look up ZIP centroids locally with pgeocode; data is cached for 30 days."""
    if not zip_codes:
        return pd.DataFrame()
    geocoder = get_us_geocoder()
    result = geocoder.query_postal_code(list(zip_codes))
    if isinstance(result, pd.Series):
        result = result.to_frame().T
    result = pd.DataFrame(result).copy()
    if "postal_code" not in result.columns:
        raise RuntimeError("ZIP geocoder returned an unexpected dataset format.")
    result["postal_code"] = result["postal_code"].astype(str).map(clean_zip)
    return result


def lookup_zip_records(zip_codes: Iterable[str]) -> dict:
    unique_zips = tuple(sorted(set(zip_codes)))
    lookup = geocode_zip_codes(unique_zips)
    if lookup.empty:
        return {}
    # Convert to dictionaries before indexing. ``itertuples()`` yields tuples,
    # so string-key access such as row["postal_code"] raises:
    # "tuple indices must be integers or slices, not str".
    records = {}
    for record in lookup.to_dict(orient="records"):
        zip_code = clean_zip(record.get("postal_code", ""))
        if zip_code:
            records[zip_code] = record
    return records


def get_record_value(record: dict, key: str, default=""):
    value = record.get(key, default)
    if pd.isna(value):
        return default
    return value


@st.cache_data(ttl=30 * 24 * 60 * 60, show_spinner=False)
def get_us_zip_catalog() -> pd.DataFrame:
    """Download and cache the public GeoNames US ZIP-centroid dataset.

    This deliberately uses the published dataset rather than pgeocode's private
    internal attributes. pgeocode remains the ZIP lookup engine for uploaded rows;
    this full catalog is only needed to sample valid ZIPs for synthetic orders.
    """
    geonames_columns = [
        "country_code",
        "postal_code",
        "place_name",
        "state_name",
        "state_code",
        "county_name",
        "county_code",
        "community_name",
        "community_code",
        "latitude",
        "longitude",
        "accuracy",
    ]
    sources = [
        ("https://download.geonames.org/export/zip/US.zip", True),
        ("https://symerio.github.io/postal-codes-data/data/geonames/us.txt", False),
    ]
    last_error = None
    postal_data = None

    for url, is_zip in sources:
        try:
            response = requests.get(url, timeout=(15, 90))
            response.raise_for_status()
            if is_zip:
                with ZipFile(BytesIO(response.content)) as archive:
                    member = next(
                        name for name in archive.namelist()
                        if name.lower().endswith("us.txt")
                    )
                    with archive.open(member) as source_file:
                        postal_data = pd.read_csv(
                            source_file,
                            sep="\t",
                            header=None,
                            names=geonames_columns,
                            dtype={"postal_code": str},
                            keep_default_na=False,
                        )
            else:
                postal_data = pd.read_csv(
                    BytesIO(response.content),
                    sep="\t",
                    header=None,
                    names=geonames_columns,
                    dtype={"postal_code": str},
                    keep_default_na=False,
                )
            break
        except Exception as exc:
            last_error = exc
            postal_data = None

    if postal_data is None:
        raise RuntimeError(
            "Could not download the GeoNames US ZIP dataset from the primary source "
            "or its mirror. Check Streamlit's outbound internet access and try again. "
            f"Last error: {last_error}"
        )

    catalog = postal_data[["postal_code", "place_name", "state_code", "latitude", "longitude"]].copy()
    catalog["ZIP"] = catalog["postal_code"].map(clean_zip)
    catalog["City"] = catalog["place_name"].fillna("").astype(str).str.strip()
    catalog["State"] = catalog["state_code"].fillna("").astype(str).str.strip().str.upper()
    catalog["Latitude"] = pd.to_numeric(catalog["latitude"], errors="coerce")
    catalog["Longitude"] = pd.to_numeric(catalog["longitude"], errors="coerce")
    catalog = catalog[
        catalog["ZIP"].str.fullmatch(r"\d{5}", na=False)
        & catalog["State"].ne("")
        & catalog["Latitude"].between(-90, 90)
        & catalog["Longitude"].between(-180, 180)
    ]
    # GeoNames can contain multiple locality rows for one ZIP. Use their average
    # coordinates to create one representative ZIP centroid for sampling.
    catalog = (
        catalog.groupby("ZIP", as_index=False)
        .agg(
            City=("City", "first"),
            State=("State", "first"),
            Latitude=("Latitude", "mean"),
            Longitude=("Longitude", "mean"),
        )
    )
    if catalog.empty:
        raise RuntimeError("The GeoNames US dataset did not contain usable ZIP-code coordinates.")
    return catalog.reset_index(drop=True)


def haversine_miles_to_point(
    locations: pd.DataFrame,
    point: tuple[float, float],
) -> np.ndarray:
    """Calculate straight-line miles for ZIP filtering only, not freight costing."""
    earth_radius_miles = 3958.7613
    lat1 = np.radians(locations["Latitude"].to_numpy(dtype=float))
    lon1 = np.radians(locations["Longitude"].to_numpy(dtype=float))
    lat2 = math.radians(float(point[0]))
    lon2 = math.radians(float(point[1]))
    delta_lat = lat1 - lat2
    delta_lon = lon1 - lon2
    a = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1) * math.cos(lat2) * np.sin(delta_lon / 2.0) ** 2
    )
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def generate_synthetic_orders(
    number_of_orders: int,
    zip_catalog: pd.DataFrame,
    pool_points: dict,
    region_states: Iterable[str],
    min_pool_distance_miles: float,
    selected_states: Iterable[str],
    min_pallets: int,
    max_pallets: int,
    min_pallet_weight: float,
    typical_pallet_weight: float,
    max_pallet_weight: float,
    seed: int,
) -> pd.DataFrame:
    """Generate reproducible orders at distinct, real US ZIP-code centroids."""
    if number_of_orders < 1:
        raise ValueError("Generate at least one synthetic order.")
    if min_pallets < 1 or max_pallets < min_pallets or max_pallets > 30:
        raise ValueError("Pallet settings must satisfy 1 ≤ minimum ≤ maximum ≤ 30.")
    if not (0 < min_pallet_weight <= typical_pallet_weight <= max_pallet_weight):
        raise ValueError(
            "Pallet weights must satisfy minimum ≤ typical ≤ maximum, and all must be positive."
        )

    eligible = zip_catalog.copy()
    allowed_region_states = {str(state).upper() for state in region_states}
    eligible = eligible[eligible["State"].isin(allowed_region_states)]
    states = sorted({str(state).upper() for state in selected_states if str(state).strip()})
    if states:
        invalid_selected = sorted(set(states) - allowed_region_states)
        if invalid_selected:
            raise ValueError("Selected synthetic states are outside the destination region: " + ", ".join(invalid_selected))
        eligible = eligible[eligible["State"].isin(states)]

    if not pool_points:
        raise ValueError("No pool points are configured for the selected destination region.")
    # Apply the pool-spacing filter only against a pool point in the customer's
    # own state. A nearby pool point in another state cannot serve that customer.
    eligible = eligible.copy()
    eligible["Distance_From_Same_State_Pool_Miles"] = np.inf
    for pool_details in pool_points.values():
        pool_state = str(pool_details["state"]).upper()
        same_state_mask = eligible["State"].astype(str).str.upper().eq(pool_state)
        if same_state_mask.any():
            same_state_rows = eligible.loc[same_state_mask]
            point = (float(pool_details["latitude"]), float(pool_details["longitude"]))
            distances_to_pool = haversine_miles_to_point(same_state_rows, point)
            current = eligible.loc[same_state_mask, "Distance_From_Same_State_Pool_Miles"].to_numpy()
            eligible.loc[same_state_mask, "Distance_From_Same_State_Pool_Miles"] = np.minimum(
                current, distances_to_pool
            )
    eligible = eligible[
        eligible["Distance_From_Same_State_Pool_Miles"] >= float(min_pool_distance_miles)
    ].reset_index(drop=True)

    if len(eligible) < number_of_orders:
        state_description = ", ".join(states) if states else ", ".join(sorted(allowed_region_states))
        raise ValueError(
            f"Only {len(eligible):,} unique ZIP codes meet the current geography settings "
            f"({state_description}, at least {min_pool_distance_miles:.0f} miles from a same-state pool point where one exists), "
            f"but {number_of_orders:,} orders were requested. Select more states, lower the "
            "minimum pool distance, or reduce the order count."
        )

    rng = np.random.default_rng(int(seed))
    sampled_positions = rng.choice(len(eligible), size=number_of_orders, replace=False)
    sampled = eligible.iloc[sampled_positions].reset_index(drop=True)
    rows = []

    for i, location in sampled.iterrows():
        pallets = int(rng.integers(min_pallets, max_pallets + 1))
        weight_per_pallet = rng.triangular(
            min_pallet_weight,
            typical_pallet_weight,
            max_pallet_weight,
            size=pallets,
        )
        rows.append(
            {
                "Order_ID": f"SYN-{i + 1:04d}",
                "Customer_Name": f"Synthetic Customer {i + 1:04d}",
                "ZIP": str(location["ZIP"]),
                "City": str(location["City"]),
                "State": str(location["State"]),
                "Latitude": float(location["Latitude"]),
                "Longitude": float(location["Longitude"]),
                "Coordinate_Source": "ZIP centroid",
                "Pallets": pallets,
                "Weight": round(float(weight_per_pallet.sum()), 1),
                "Cube": round(float(pallets * rng.uniform(45, 75)), 1),
                "Cases": int(pallets * rng.integers(35, 86)),
            }
        )
    return pd.DataFrame(rows)


def normalize_orders(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate uploaded orders and geocode ZIPs unless exact coordinates are supplied."""
    aliases = {
        "customer name": "Customer_Name",
        "customer_name": "Customer_Name",
        "customer": "Customer_Name",
        "zip": "ZIP",
        "zipcode": "ZIP",
        "zip code": "ZIP",
        "zip_code": "ZIP",
        "weight": "Weight",
        "weight_lb": "Weight",
        "pallets": "Pallets",
        "pallet_count": "Pallets",
        "cube": "Cube",
        "cases": "Cases",
        "case": "Cases",
        "order id": "Order_ID",
        "order_id": "Order_ID",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "coordinate_source": "Coordinate_Source",
        "city": "City",
        "state": "State",
    }
    df = raw.rename(
        columns={c: aliases.get(str(c).strip().lower(), str(c).strip()) for c in raw.columns}
    ).copy()

    if df.empty:
        raise ValueError("The uploaded file contains no order rows.")

    required = ["Customer_Name", "ZIP", "Weight", "Pallets", "Cube", "Cases"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    df["Customer_Name"] = df["Customer_Name"].fillna("").astype(str).str.strip()
    if (df["Customer_Name"] == "").any():
        raise ValueError("Customer_Name cannot be blank.")

    df["ZIP"] = df["ZIP"].map(clean_zip)
    invalid_zips = sorted(set(df.loc[df["ZIP"].str.len() != 5, "ZIP"].tolist()))
    if invalid_zips:
        raise ValueError("Every order needs a valid five-digit US ZIP code.")

    for column in ["Weight", "Pallets", "Cube", "Cases"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[["Weight", "Pallets", "Cube", "Cases"]].isna().any().any():
        raise ValueError("Weight, Pallets, Cube and Cases must contain numeric values.")
    if (df[["Weight", "Pallets", "Cube", "Cases"]] < 0).any().any():
        raise ValueError("Weight, Pallets, Cube and Cases cannot be negative.")
    if (df["Pallets"] <= 0).any():
        raise ValueError("Pallets must be greater than zero.")
    if not np.allclose(df["Pallets"], np.round(df["Pallets"])):
        raise ValueError("Pallets must be whole numbers.")
    df["Pallets"] = df["Pallets"].astype(int)

    if "Order_ID" not in df.columns:
        df["Order_ID"] = [f"ORD-{i + 1:04d}" for i in range(len(df))]
    else:
        df["Order_ID"] = df["Order_ID"].fillna("").astype(str).str.strip()
        blank_ids = df["Order_ID"] == ""
        df.loc[blank_ids, "Order_ID"] = [
            f"ORD-{i + 1:04d}" for i in df.index[blank_ids]
        ]
    if df["Order_ID"].duplicated().any():
        duplicates = df.loc[df["Order_ID"].duplicated(), "Order_ID"].tolist()
        raise ValueError("Order_ID values must be unique. Duplicates: " + ", ".join(duplicates[:10]))

    if ("Latitude" in df.columns) != ("Longitude" in df.columns):
        raise ValueError("Latitude and Longitude must either both be provided or both be omitted.")
    if "Latitude" not in df.columns:
        df["Latitude"] = np.nan
        df["Longitude"] = np.nan
    else:
        df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
        df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")

    if "City" not in df.columns:
        df["City"] = ""
    if "State" not in df.columns:
        df["State"] = ""
    df["City"] = df["City"].fillna("").astype(str).str.strip()
    df["State"] = df["State"].fillna("").astype(str).str.strip()

    missing_coordinates = (
        df["Latitude"].isna()
        | df["Longitude"].isna()
        | ~np.isfinite(df["Latitude"])
        | ~np.isfinite(df["Longitude"])
    )
    # Only query the ZIP dataset when coordinates, city, or state still need filling.
    # Synthetic orders already carry real ZIP-centroid coordinates from this dataset.
    needs_zip_lookup = (
        missing_coordinates.any()
        or df["City"].eq("").any()
        or df["State"].eq("").any()
    )
    zip_records = (
        lookup_zip_records(tuple(sorted(set(df["ZIP"].tolist()))))
        if needs_zip_lookup
        else {}
    )

    unresolved = []
    for index in df.index:
        zip_code = df.at[index, "ZIP"]
        record = zip_records.get(zip_code)
        if record:
            if not df.at[index, "City"]:
                df.at[index, "City"] = str(get_record_value(record, "place_name", ""))
            if not df.at[index, "State"]:
                state_code = get_record_value(record, "state_code", "")
                state_name = get_record_value(record, "state_name", "")
                df.at[index, "State"] = str(state_code or state_name)
        if missing_coordinates.loc[index]:
            if not record:
                unresolved.append(zip_code)
                continue
            latitude = get_record_value(record, "latitude", np.nan)
            longitude = get_record_value(record, "longitude", np.nan)
            if pd.isna(latitude) or pd.isna(longitude):
                unresolved.append(zip_code)
                continue
            df.at[index, "Latitude"] = float(latitude)
            df.at[index, "Longitude"] = float(longitude)

    if unresolved:
        unique_unresolved = sorted(set(unresolved))
        raise ValueError(
            "Could not geocode these ZIP codes: " + ", ".join(unique_unresolved[:25])
            + (" ..." if len(unique_unresolved) > 25 else "")
            + ". Check the ZIPs or provide Latitude and Longitude for those customers."
        )

    invalid_coords = (
        ~np.isfinite(df["Latitude"].astype(float))
        | ~np.isfinite(df["Longitude"].astype(float))
        | ~df["Latitude"].between(-90, 90)
        | ~df["Longitude"].between(-180, 180)
    )
    if invalid_coords.any():
        raise ValueError("Customer coordinates must be valid latitude/longitude values.")

    # Preserve provenance so ZIP centroids can use a wider road-snap search radius,
    # while customer-supplied dock coordinates use a conservative 350 m radius.
    if "Coordinate_Source" not in df.columns:
        df["Coordinate_Source"] = np.where(
            missing_coordinates,
            "ZIP centroid",
            "Provided coordinates",
        )
    else:
        blank_source = df["Coordinate_Source"].fillna("").astype(str).str.strip().eq("")
        inferred_source = np.where(missing_coordinates, "ZIP centroid", "Provided coordinates")
        df.loc[blank_source, "Coordinate_Source"] = inferred_source[blank_source.to_numpy()]
        df["Coordinate_Source"] = df["Coordinate_Source"].fillna("ZIP centroid").astype(str)

    return df.reset_index(drop=True)


def geocode_warehouse(zip_code: str, latitude_text: str = "", longitude_text: str = ""):
    """Resolve warehouse coordinates from exact coordinates or the warehouse ZIP centroid."""
    lat_text = str(latitude_text).strip()
    lon_text = str(longitude_text).strip()
    if bool(lat_text) != bool(lon_text):
        raise ValueError("Enter both warehouse latitude and longitude, or leave both blank.")
    if lat_text and lon_text:
        latitude = float(lat_text)
        longitude = float(lon_text)
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError("Warehouse coordinates are outside valid latitude/longitude ranges.")
        return (latitude, longitude), f"Custom coordinates ({latitude:.5f}, {longitude:.5f})"

    zip_code = clean_zip(zip_code)
    if len(zip_code) != 5:
        raise ValueError("Enter a valid five-digit warehouse ZIP code.")
    record = lookup_zip_records((zip_code,)).get(zip_code)
    if not record:
        raise ValueError(f"Could not geocode warehouse ZIP {zip_code}.")
    latitude = get_record_value(record, "latitude", np.nan)
    longitude = get_record_value(record, "longitude", np.nan)
    if pd.isna(latitude) or pd.isna(longitude):
        raise ValueError(f"Could not geocode warehouse ZIP {zip_code}.")
    city = get_record_value(record, "place_name", "")
    state = get_record_value(record, "state_code", "")
    return (float(latitude), float(longitude)), f"{city}, {state} {zip_code}".strip()


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def snap_locations_to_roads(
    points_lat_lon: tuple[tuple[float, float], ...],
    point_sources: tuple[str, ...],
    api_key: str,
    profile: str,
) -> tuple[list, list]:
    """Snap locations to the nearest routable road using HeiGIT's Snap API.

    ZIP-centroid locations receive a wider search radius (5 km) because they
    represent postal areas, not delivery docks. Supplied coordinates and the
    configured warehouse/pool-point coordinates use a conservative 350 m radius.
    Returns snapped [latitude, longitude] values and snap distances in meters.
    """
    if not api_key:
        raise RuntimeError("HeiGIT API key is missing. Configure HEIGIT_API_KEY in Streamlit secrets.")
    if len(points_lat_lon) != len(point_sources):
        raise ValueError("Every routing coordinate must have a matching location source.")

    snapped = [None] * len(points_lat_lon)
    snap_distances = [None] * len(points_lat_lon)
    groups = {
        ZIP_CENTROID_SNAP_RADIUS_METERS: [],
        EXACT_COORDINATE_SNAP_RADIUS_METERS: [],
    }
    for index, source in enumerate(point_sources):
        radius = (
            ZIP_CENTROID_SNAP_RADIUS_METERS
            if str(source).strip().lower() == "zip centroid"
            else EXACT_COORDINATE_SNAP_RADIUS_METERS
        )
        groups[radius].append(index)

    session = requests.Session()
    for radius, indices in groups.items():
        if not indices:
            continue
        locations = [
            [float(points_lat_lon[i][1]), float(points_lat_lon[i][0])]
            for i in indices
        ]
        try:
            response = session.post(
                f"{HEIGIT_SNAP_URL}/{profile}",
                json={"locations": locations, "radius": radius},
                headers={
                    "Authorization": api_key,
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                timeout=(15, 120),
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not connect to HeiGIT Snap service: {exc}") from exc

        if response.status_code == 401:
            raise RuntimeError("HeiGIT rejected the API key (401) while snapping locations.")
        if response.status_code == 403:
            raise RuntimeError("HeiGIT denied the Snap request (403). Check account access and quota.")
        if response.status_code == 429:
            raise RuntimeError("HeiGIT Snap API rate limit reached (429). Wait for quota to reset.")
        if response.status_code in (404, 405):
            raise RuntimeError(
                "HeiGIT's Snap endpoint is unavailable for this account or routing profile. "
                "Use exact customer/warehouse coordinates close to a routable road, or check that "
                "the Snap service is enabled in your HeiGIT API playground."
            )
        if not response.ok:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(f"HeiGIT Snap API returned HTTP {response.status_code}: {detail}")

        try:
            body = response.json()
        except ValueError as exc:
            raise RuntimeError("HeiGIT Snap API returned invalid JSON.") from exc
        returned_locations = body.get("locations")
        if returned_locations is None or len(returned_locations) != len(indices):
            raise RuntimeError("HeiGIT Snap API returned an unexpected location list.")

        for original_index, result in zip(indices, returned_locations):
            if result is None:
                continue
            location = result.get("location")
            if not isinstance(location, (list, tuple)) or len(location) != 2:
                continue
            snapped[original_index] = (float(location[1]), float(location[0]))
            snap_distances[original_index] = float(result.get("snapped_distance", 0.0))

    return snapped, snap_distances


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def get_road_distance_matrix(
    points_lat_lon: tuple[tuple[float, float], ...],
    api_key: str,
    profile: str,
) -> list:
    """Build a directed road-distance matrix in miles using HeiGIT's Matrix API.

    The request is divided into source-row batches so each request stays below
    the public matrix endpoint's 2,500 route-pair limit.
    """
    if not api_key:
        raise RuntimeError("HeiGIT API key is missing. Configure HEIGIT_API_KEY in Streamlit secrets.")
    if not points_lat_lon:
        raise ValueError("No locations were provided for the road-distance matrix.")

    # HeiGIT/OpenRouteService expects [longitude, latitude] coordinate pairs.
    locations = [[float(lon), float(lat)] for lat, lon in points_lat_lon]
    n_locations = len(locations)
    # Unreachable directed pairs are retained as +inf. The optimizer can still
    # use other finite pairs; only a warehouse-to-customer failure is fatal.
    matrix = np.full((n_locations, n_locations), np.inf, dtype=float)

    rows_per_request = max(
        1,
        min(MAX_MATRIX_SOURCE_ROWS, MAX_MATRIX_ROUTES_PER_REQUEST // n_locations),
    )
    destinations = [str(index) for index in range(n_locations)]
    session = requests.Session()

    for start in range(0, n_locations, rows_per_request):
        stop = min(start + rows_per_request, n_locations)
        sources = [str(index) for index in range(start, stop)]
        payload = {
            "locations": locations,
            "sources": sources,
            "destinations": destinations,
            "metrics": ["distance"],
            "units": "m",
        }
        url = f"{HEIGIT_MATRIX_URL}/{profile}"
        try:
            response = session.post(
                url,
                json=payload,
                headers={
                    "Authorization": api_key,
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                timeout=(15, 120),
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not connect to HeiGIT routing service: {exc}") from exc

        if response.status_code == 401:
            raise RuntimeError("HeiGIT rejected the API key (401). Check the key in Streamlit secrets.")
        if response.status_code == 403:
            raise RuntimeError("HeiGIT denied this request (403). Check your account access and API quota.")
        if response.status_code == 429:
            raise RuntimeError("HeiGIT rate limit reached (429). Wait for quota to reset and try again.")
        if not response.ok:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(f"HeiGIT Matrix API returned HTTP {response.status_code}: {detail}")

        try:
            body = response.json()
        except ValueError as exc:
            raise RuntimeError("HeiGIT returned a response that was not valid JSON.") from exc
        distances = body.get("distances")
        if distances is None:
            raise RuntimeError("HeiGIT response did not include a distance matrix.")
        if len(distances) != len(sources):
            raise RuntimeError("HeiGIT returned an unexpected number of matrix rows.")

        for local_row, values in enumerate(distances):
            if len(values) != n_locations:
                raise RuntimeError("HeiGIT returned an unexpected number of matrix columns.")
            for column, meters in enumerate(values):
                if meters is not None:
                    matrix[start + local_row, column] = float(meters) / METERS_PER_MILE

    return matrix.tolist()


def ltl(distance_miles: float, weight_lb: float) -> float:
    return 1.23 * (13 + 0.06 * distance_miles + 0.056 * weight_lb)


def tl(distance_miles: float) -> float:
    return 400 + 1.92686 * distance_miles


def build_multistop_route(group, distances, coords):
    """Sequence a multistop route using road miles and keep its farthest stop last.

    Corridor rule: for each stop k, road_miles(origin,k) + road_miles(k,end)
    may exceed road_miles(origin,end) by at most 60 miles. This approximates
    a 30-mile off-corridor allowance using road-network distances.
    """
    origin_index = 0
    # A candidate is feasible only if every directed leg used by the corridor
    # test is routable for the selected road profile.
    if any(not np.isfinite(distances[origin_index][k + 1]) for k in group):
        return None
    endpoint = max(group, key=lambda k: distances[origin_index][k + 1])
    endpoint_index = endpoint + 1
    direct_to_endpoint = distances[origin_index][endpoint_index]
    max_detour_excess = 2 * MAX_MULTISTOP_CORRIDOR_MILES

    for customer_index in group:
        matrix_index = customer_index + 1
        onward = distances[matrix_index][endpoint_index]
        if not np.isfinite(onward):
            return None
        detour_excess = (
            distances[origin_index][matrix_index]
            + onward
            - direct_to_endpoint
        )
        if detour_excess > max_detour_excess:
            return None

    # Insert the other customers where they add the least road mileage.
    route_order = [endpoint]
    remaining = [k for k in group if k != endpoint]
    remaining.sort(key=lambda k: distances[origin_index][k + 1], reverse=True)

    for customer_index in remaining:
        best_position = 0
        best_added = float("inf")
        customer_matrix_index = customer_index + 1
        for position in range(len(route_order)):
            previous_index = (
                origin_index if position == 0 else route_order[position - 1] + 1
            )
            following_index = route_order[position] + 1
            added = (
                distances[previous_index][customer_matrix_index]
                + distances[customer_matrix_index][following_index]
                - distances[previous_index][following_index]
            )
            if added < best_added:
                best_added = added
                best_position = position
        route_order.insert(best_position, customer_index)

    path_indices = [origin_index] + [k + 1 for k in route_order]
    leg_miles = [
        distances[a][b] for a, b in zip(path_indices, path_indices[1:])
    ]
    if not all(np.isfinite(value) for value in leg_miles):
        return None
    legs = [
        (coords[a], coords[b], "Multistop TL")
        for a, b in zip(path_indices, path_indices[1:])
    ]
    total_miles = sum(leg_miles)
    return route_order, legs, total_miles


def optimize(
    df: pd.DataFrame,
    maxstops: int,
    distances: list,
    origin: tuple[float, float],
    pool_points: dict,
):
    """Set-partitioning MILP with all regional pool points and same-state local delivery."""
    df = df.copy()
    n = len(df)
    pool_names = list(pool_points)
    pool_indices = {name: n + 1 + index for index, name in enumerate(pool_names)}
    pool_coords = {
        name: (float(details["latitude"]), float(details["longitude"]))
        for name, details in pool_points.items()
    }
    customer_lat_col = "Routing_Latitude" if "Routing_Latitude" in df.columns else "Latitude"
    customer_lon_col = "Routing_Longitude" if "Routing_Longitude" in df.columns else "Longitude"
    coords = [origin] + [
        (float(getattr(row, customer_lat_col)), float(getattr(row, customer_lon_col)))
        for row in df.itertuples()
    ] + [pool_coords[name] for name in pool_names]
    rng = np.random.default_rng(2027)

    baseline = []
    unreachable_customers = []
    for i, row in df.iterrows():
        road_miles = distances[0][i + 1]
        if not np.isfinite(road_miles):
            unreachable_customers.append(
                f"{row.Customer_Name} (ZIP {row.ZIP}, {row.State})"
            )
            baseline.append((np.inf, "Unroutable"))
            continue
        pallets = int(row.Pallets)
        if pallets <= 8:
            baseline.append((ltl(road_miles, row.Weight), "LTL"))
        elif pallets <= 18:
            baseline.append((0.8 * tl(road_miles), "Partial TL"))
        else:
            baseline.append((math.ceil(pallets / 30) * tl(road_miles), "TL"))
    if unreachable_customers:
        raise RuntimeError(
            "HeiGIT could not find a directed truck route from the warehouse to these customers: "
            + "; ".join(unreachable_customers[:12])
            + ("; ..." if len(unreachable_customers) > 12 else "")
            + ". The app snapped the coordinates to nearby roads first. These locations may be "
            "on a disconnected road network, outside the selected routing profile's coverage, "
            "or require more accurate dock coordinates. Try the Car profile as a diagnostic, "
            "or provide exact coordinates for the affected locations."
        )

    df["Direct_Cost"] = [item[0] for item in baseline]
    df["Direct_Mode"] = [item[1] for item in baseline]

    candidates = []
    seen = set()

    def add(mode, group, cost, legs, stops, road_miles, route_order=None):
        key = (mode, tuple(sorted(group)))
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "mode": mode,
                "group": list(group),
                "route_order": list(route_order or group),
                "cost": float(cost),
                "legs": legs,
                "stops": int(stops),
                "miles": float(road_miles),
            }
        )

    # Always-available direct options ensure that every order can be assigned.
    for i, row in df.iterrows():
        road_miles = distances[0][i + 1]
        add(
            row.Direct_Mode,
            [i],
            row.Direct_Cost,
            [(origin, coords[i + 1], row.Direct_Mode)],
            1,
            road_miles,
        )

    # Multistop proposals: nearby customers, capacity, stop limit and road-detour corridor.
    for i in range(n):
        neighbors = sorted(
            (
                j for j in range(n)
                if j != i and np.isfinite(distances[i + 1][j + 1])
            ),
            key=lambda j: distances[i + 1][j + 1],
        )[: min(n - 1, 24)]
        for trial in range(14):
            order = neighbors.copy()
            if trial:
                rng.shuffle(order)
            group = [i]
            pallets = int(df.loc[i, "Pallets"])
            for j in order:
                if len(group) >= maxstops:
                    break
                proposed_pallets = pallets + int(df.loc[j, "Pallets"])
                if proposed_pallets > 30:
                    continue
                proposed_group = group + [j]
                route_data = build_multistop_route(proposed_group, distances, coords)
                if route_data is None:
                    continue
                group = proposed_group
                pallets = proposed_pallets
                route_order, legs, path_miles = route_data
                add(
                    "Multistop TL",
                    group,
                    tl(path_miles) + 75 * (len(group) - 1),
                    legs,
                    len(group),
                    path_miles,
                    route_order=route_order,
                )

    # Pool option: evaluate every pool point in the selected region. Local LTL
    # deliveries are strictly limited to customers in the pool point's own state.
    for pool_name in pool_names:
        pool_details = pool_points[pool_name]
        pool_state = str(pool_details["state"]).upper()
        pool = pool_coords[pool_name]
        pool_index = pool_indices[pool_name]
        if not np.isfinite(distances[0][pool_index]):
            continue
        eligible_customers = [
            j for j in range(n)
            if str(df.loc[j, "State"]).strip().upper() == pool_state
            and np.isfinite(distances[pool_index][j + 1])
        ]
        if len(eligible_customers) < 2:
            continue

        nearby = sorted(
            eligible_customers,
            key=lambda j: distances[pool_index][j + 1],
        )
        linehaul_miles = distances[0][pool_index]
        for i in eligible_customers:
            neighbors = sorted(
                (
                    j for j in nearby
                    if j != i and np.isfinite(distances[i + 1][j + 1])
                ),
                key=lambda j: distances[i + 1][j + 1],
            )[: min(len(eligible_customers) - 1, 24)]
            for trial in range(10):
                order = neighbors.copy()
                if trial:
                    rng.shuffle(order)
                group = [i]
                pallets = int(df.loc[i, "Pallets"])
                for j in order:
                    proposed_pallets = pallets + int(df.loc[j, "Pallets"])
                    if proposed_pallets > 30:
                        continue
                    # Defensive state check: never allow an out-of-state local stop.
                    if str(df.loc[j, "State"]).strip().upper() != pool_state:
                        continue
                    group.append(j)
                    pallets = proposed_pallets
                    if len(group) >= 2:
                        legs = [(origin, pool, "Pool linehaul")] + [
                            (pool, coords[k + 1], "Pool local LTL") for k in group
                        ]
                        local_miles = sum(
                            distances[pool_index][k + 1] for k in group
                        )
                        cost = tl(linehaul_miles) + sum(
                            ltl(distances[pool_index][k + 1], df.loc[k, "Weight"])
                            for k in group
                        )
                        add(
                            "Pool via " + pool_name,
                            group,
                            cost,
                            legs,
                            1 + len(group),
                            linehaul_miles + local_miles,
                        )

    # Binary set partitioning: cover each order exactly once, minimize total cost.
    m = len(candidates)
    A = lil_matrix((n, m), dtype=float)
    for candidate_index, candidate in enumerate(candidates):
        for customer_index in candidate["group"]:
            A[customer_index, candidate_index] = 1

    result = milp(
        c=np.array([candidate["cost"] for candidate in candidates]),
        integrality=np.ones(m),
        bounds=Bounds(np.zeros(m), np.ones(m)),
        constraints=LinearConstraint(A.tocsr(), np.ones(n), np.ones(n)),
        options={"time_limit": 25, "mip_rel_gap": 0.015},
    )
    if result.x is None:
        raise RuntimeError("Optimization did not return a feasible plan. Try fewer orders.")

    selected = [candidate for candidate, chosen in zip(candidates, result.x) if chosen > 0.5]
    routes = []
    for route_number, candidate in enumerate(selected, 1):
        group = candidate["group"]
        ordered_names = []
        for customer_index in candidate.get("route_order", group):
            city = str(df.loc[customer_index, "City"]).strip()
            state = str(df.loc[customer_index, "State"]).strip()
            label = ", ".join(part for part in [city, state] if part)
            ordered_names.append(label or str(df.loc[customer_index, "ZIP"]))
        routes.append(
            {
                "Route_ID": f"R{route_number:03d}",
                "Mode": candidate["mode"],
                "Orders": len(group),
                "Pallets": int(df.loc[group, "Pallets"].sum()),
                "Miles": round(candidate["miles"]),
                "Stops": candidate["stops"],
                "Cost": round(candidate["cost"], 2),
                "Savings": round(
                    sum(df.loc[group, "Direct_Cost"]) - candidate["cost"], 2
                ),
                "Route": " → ".join(ordered_names),
                "Order_IDs": ", ".join(df.loc[group, "Order_ID"].astype(str)),
            }
        )
    return df, pd.DataFrame(routes), selected, result


def route_map(df, selected, origin, origin_label, pool_points):
    """Show stop connections and all eligible pool points in the selected region."""
    fig = go.Figure()
    colors = {
        "LTL": "#16a34a",
        "Partial TL": "#f59e0b",
        "TL": "#dc2626",
        "Multistop TL": "#7c3aed",
        "Pool linehaul": "#2563eb",
        "Pool local LTL": "#06b6d4",
    }
    shown = set()
    for route in selected:
        for a, b, mode in route["legs"]:
            color = colors.get(mode, "#64748b")
            legend = mode not in shown
            shown.add(mode)
            fig.add_trace(
                go.Scattergeo(
                    lon=[a[1], b[1]],
                    lat=[a[0], b[0]],
                    mode="lines",
                    line=dict(width=2, color=color),
                    name=mode,
                    legendgroup=mode,
                    showlegend=legend,
                    hoverinfo="name",
                )
            )
    fig.add_trace(
        go.Scattergeo(
            lon=[origin[1]],
            lat=[origin[0]],
            mode="markers+text",
            marker=dict(size=15, color="black", symbol="star"),
            text=["Warehouse"],
            textposition="top center",
            name=f"Warehouse ({origin_label})",
        )
    )
    if pool_points:
        fig.add_trace(
            go.Scattergeo(
                lon=[details["longitude"] for details in pool_points.values()],
                lat=[details["latitude"] for details in pool_points.values()],
                mode="markers+text",
                marker=dict(size=12, color="#2563eb", symbol="diamond"),
                text=list(pool_points.keys()),
                textposition="top center",
                name="Regional pool points",
            )
        )
    city_labels = df["City"].fillna("").astype(str) + ", " + df["State"].fillna("").astype(str)
    fig.add_trace(
        go.Scattergeo(
            lon=df["Routing_Longitude"] if "Routing_Longitude" in df.columns else df["Longitude"],
            lat=df["Routing_Latitude"] if "Routing_Latitude" in df.columns else df["Latitude"],
            mode="markers",
            marker=dict(size=6, color="#111827", opacity=0.75),
            text=df["Customer_Name"] + " | " + city_labels + " | ZIP " + df["ZIP"],
            hoverinfo="text",
            name="Customers",
        )
    )
    fig.update_geos(
        scope="usa",
        projection_type="albers usa",
        showland=True,
        landcolor="#f1f5f9",
        showsubunits=True,
        subunitcolor="#cbd5e1",
    )
    fig.update_layout(height=680, margin=dict(l=0, r=0, t=20, b=0), legend=dict(orientation="h", y=-0.08))
    return fig


def read_upload(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded_file, dtype=str)
    return pd.read_excel(uploaded_file, dtype=str)


def get_api_key() -> str:
    key = os.getenv("HEIGIT_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("HEIGIT_API_KEY", "")).strip()
    except Exception:
        return ""


# -----------------------------------------------------------------------------
# Streamlit controls
# -----------------------------------------------------------------------------

with st.sidebar:
    st.header("Scenario settings")
    source_mode = st.radio(
        "Order source",
        ["Generate synthetic orders", "Upload customer file"],
        index=0,
    )

    st.subheader("Warehouse")
    warehouse_zip = st.text_input(
        "Warehouse ZIP code", value="", placeholder="e.g. 60617", max_chars=10
    )
    warehouse_latitude = st.text_input("Exact warehouse latitude (optional)", value="")
    warehouse_longitude = st.text_input("Exact warehouse longitude (optional)", value="")

    st.subheader("Destination region")
    selected_region = st.selectbox("Shipping region", list(REGIONS.keys()), index=0)
    region_states = REGIONS[selected_region]
    available_pool_points = pool_points_for_region(selected_region)
    st.caption(
        "All configured pool points in this region will be evaluated: "
        + ", ".join(available_pool_points)
    )
    st.caption("Pool-point local deliveries are restricted to customers in the same state as that pool point.")

zip_catalog = None
if source_mode == "Generate synthetic orders":
    try:
        with st.spinner("Loading the US ZIP-code dataset for synthetic customers..."):
            zip_catalog = get_us_zip_catalog()
    except Exception as exc:
        st.error(f"Could not load ZIP-code data for synthetic generation: {exc}")
        st.stop()

with st.sidebar:
    if source_mode == "Generate synthetic orders":
        st.subheader("Synthetic orders")
        synthetic_count = st.number_input(
            "Number of orders", min_value=1, max_value=150, value=90, step=5
        )
        state_options = sorted(
            set(zip_catalog["State"].dropna().astype(str).str.upper().unique()) & region_states
        )
        synthetic_states = st.multiselect(
            "Optionally narrow customers to states (blank = whole region)",
            options=state_options,
            default=[],
            help="Customers are always restricted to the selected five-state-group region.",
        )
        min_pool_distance = st.slider(
            "Minimum distance from same-state pool point (straight-line miles)",
            min_value=0,
            max_value=500,
            value=100,
            step=25,
            help="For states with a configured pool point, synthetic ZIP centroids closer than this distance to that same-state pool point are excluded. States without a local pool point are not distance-filtered.",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            synthetic_min_pallets = st.number_input(
                "Minimum pallets/order", min_value=1, max_value=30, value=4
            )
        with col_b:
            synthetic_max_pallets = st.number_input(
                "Maximum pallets/order", min_value=1, max_value=30, value=12
            )
        synthetic_min_weight = st.number_input(
            "Minimum pallet weight (lb)", min_value=1.0, value=500.0, step=50.0
        )
        synthetic_typical_weight = st.number_input(
            "Typical pallet weight (lb)", min_value=1.0, value=1100.0, step=50.0
        )
        synthetic_max_weight = st.number_input(
            "Maximum pallet weight (lb)", min_value=1.0, value=1800.0, step=50.0
        )
        synthetic_seed = st.number_input(
            "Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1
        )
        st.caption(
            "Customers are sampled from distinct real ZIP codes within the selected region. "
            "Pool spacing uses same-state straight-line distance; freight costing uses HeiGIT road distances."
        )

    st.subheader("Routing")
    routing_profile_label = st.selectbox(
        "Road routing profile",
        ["Truck (HGV)", "Car (fallback)"],
        index=0,
        help="HGV uses the heavy-goods-vehicle road profile. It does not apply custom trailer dimensions in the Matrix API.",
    )
    routing_profile = "driving-hgv" if routing_profile_label == "Truck (HGV)" else "driving-car"
    maxstops = st.slider("Maximum delivery stops per multistop truckload", 1, 10, 4)
    st.caption(
        "Multistop corridor allowance: 30 road-network miles off the warehouse-to-farthest-stop corridor (detour-excess test)."
    )

st.subheader("Order data")
if source_mode == "Upload customer file":
    uploaded_file = st.file_uploader(
        "Upload customer orders (CSV or Excel)",
        type=["csv", "xlsx"],
        help="Required: Customer_Name, ZIP, Weight, Pallets, Cube and Cases. Exact customer coordinates are optional.",
    )
else:
    uploaded_file = None
    st.caption("Synthetic customer orders will be generated from the real US ZIP-code dataset using the settings in the sidebar.")

template = pd.DataFrame(
    columns=[
        "Order_ID", "Customer_Name", "ZIP", "Weight", "Pallets", "Cube", "Cases",
        "City", "State", "Latitude", "Longitude",
    ]
)
st.download_button(
    "Download input template",
    template.to_csv(index=False).encode("utf-8"),
    file_name="freight_orders_template.csv",
    mime="text/csv",
)

api_key = get_api_key()
if not api_key:
    st.error(
        "HeiGIT API key is not configured. Add `HEIGIT_API_KEY` to Streamlit Cloud → "
        "App settings → Secrets, or set it as an environment variable locally."
    )
    st.stop()

try:
    if source_mode == "Upload customer file":
        if uploaded_file is None:
            st.info(
                "Upload an order file to start. Required columns: Customer_Name, ZIP, Weight, "
                "Pallets, Cube and Cases. City, State, Order_ID, Latitude and Longitude are optional."
            )
            st.stop()
        raw_orders = read_upload(uploaded_file)
        source_description = f"Uploaded file: {uploaded_file.name}"
    else:
        raw_orders = generate_synthetic_orders(
            number_of_orders=int(synthetic_count),
            zip_catalog=zip_catalog,
            pool_points=available_pool_points,
            region_states=region_states,
            min_pool_distance_miles=float(min_pool_distance),
            selected_states=synthetic_states,
            min_pallets=int(synthetic_min_pallets),
            max_pallets=int(synthetic_max_pallets),
            min_pallet_weight=float(synthetic_min_weight),
            typical_pallet_weight=float(synthetic_typical_weight),
            max_pallet_weight=float(synthetic_max_weight),
            seed=int(synthetic_seed),
        )
        source_description = (
            f"Synthetic data · {len(raw_orders):,} orders · seed {int(synthetic_seed)}"
        )

    with st.spinner("Validating orders and resolving customer coordinates..."):
        orders = normalize_orders(raw_orders)
        orders["State"] = orders["State"].astype(str).str.strip().str.upper()
        outside_region = sorted(set(orders["State"]) - region_states)
        if outside_region:
            raise ValueError(
                f"The selected region is {selected_region}, but the uploaded file contains "
                f"orders from states outside that region: {', '.join(outside_region)}. "
                "Choose the correct region or upload only orders for the selected region."
            )
    origin, origin_label = geocode_warehouse(
        warehouse_zip,
        warehouse_latitude,
        warehouse_longitude,
    )
except Exception as exc:
    st.error(str(exc))
    st.stop()

# Build the matrix order: warehouse, each customer row, then every pool point in the region.
original_coords_lat_lon = [origin] + [
    (float(row.Latitude), float(row.Longitude)) for row in orders.itertuples()
] + [
    (float(details["latitude"]), float(details["longitude"]))
    for details in available_pool_points.values()
]
location_labels = (
    [f"Warehouse ({origin_label})"]
    + [
        f"{row.Customer_Name} · ZIP {row.ZIP} · {row.State}"
        for row in orders.itertuples()
    ]
    + [f"Pool point: {name}" for name in available_pool_points]
)
coordinate_sources = (
    ["ZIP centroid" if not (warehouse_latitude.strip() and warehouse_longitude.strip()) else "Provided coordinates"]
    + orders["Coordinate_Source"].astype(str).tolist()
    + ["Provided coordinates"] * len(available_pool_points)
)
location_count = len(original_coords_lat_lon)
rows_per_request = max(
    1,
    min(MAX_MATRIX_SOURCE_ROWS, MAX_MATRIX_ROUTES_PER_REQUEST // location_count),
)
request_count = math.ceil(location_count / rows_per_request)

st.caption(
    f"{source_description} · {len(orders):,} orders · {location_count:,} routed locations · "
    f"approximately {location_count * location_count:,} directed road pairs across "
    f"{request_count:,} HeiGIT Matrix request(s)."
)

try:
    with st.spinner(
        "Snapping ZIP centroids and exact coordinates to the nearest truck-routable roads..."
    ):
        snapped_coords, snap_distances_m = snap_locations_to_roads(
            tuple((float(lat), float(lon)) for lat, lon in original_coords_lat_lon),
            tuple(coordinate_sources),
            api_key,
            routing_profile,
        )

    failed_snaps = [
        f"{location_labels[i]} (search radius: "
        f"{ZIP_CENTROID_SNAP_RADIUS_METERS if coordinate_sources[i] == 'ZIP centroid' else EXACT_COORDINATE_SNAP_RADIUS_METERS:,} m)"
        for i, snapped in enumerate(snapped_coords)
        if snapped is None
    ]
    if failed_snaps:
        raise RuntimeError(
            "HeiGIT could not snap these locations to a routable road: "
            + "; ".join(failed_snaps[:10])
            + ("; ..." if len(failed_snaps) > 10 else "")
            + ". ZIP centroids were searched within 5 km; supplied/warehouse/pool coordinates "
            "were searched within 350 m. Provide more accurate coordinates or check the selected profile."
        )

    snapped_coords_lat_lon = [tuple(point) for point in snapped_coords]
    snap_miles = [float(distance or 0.0) / METERS_PER_MILE for distance in snap_distances_m]
    snapped_origin = snapped_coords_lat_lon[0]
    customer_start = 1
    customer_end = customer_start + len(orders)
    orders["Routing_Latitude"] = [point[0] for point in snapped_coords_lat_lon[customer_start:customer_end]]
    orders["Routing_Longitude"] = [point[1] for point in snapped_coords_lat_lon[customer_start:customer_end]]
    orders["Road_Snap_Miles"] = snap_miles[customer_start:customer_end]
    orders["Routing_Location"] = np.where(
        orders["Road_Snap_Miles"] > 0.01,
        "Snapped to road",
        "Near road",
    )

    # Use snapped road coordinates for all optimization and map calculations.
    snapped_pool_points = {}
    pool_start = customer_end
    for pool_offset, (pool_name, details) in enumerate(available_pool_points.items()):
        snapped_lat, snapped_lon = snapped_coords_lat_lon[pool_start + pool_offset]
        snapped_pool_points[pool_name] = {
            **details,
            "latitude": float(snapped_lat),
            "longitude": float(snapped_lon),
            "road_snap_miles": snap_miles[pool_start + pool_offset],
        }

    st.caption(
        f"Road snapping complete. ZIP-centroid search radius: {ZIP_CENTROID_SNAP_RADIUS_METERS / 1000:.1f} km; "
        f"exact-location search radius: {EXACT_COORDINATE_SNAP_RADIUS_METERS} m."
    )
    large_adjustments = [
        (location_labels[i], snap_miles[i])
        for i in range(len(location_labels))
        if snap_miles[i] > 0.25
    ]
    if large_adjustments:
        with st.expander(f"Review {len(large_adjustments)} location(s) moved more than 0.25 miles to a road"):
            st.dataframe(
                pd.DataFrame(large_adjustments, columns=["Location", "Snap distance (miles)"]),
                hide_index=True,
                use_container_width=True,
            )

    with st.spinner(
        f"Calculating {routing_profile_label.lower()} road distances for {location_count:,} locations. "
        "The directed matrix is cached for 24 hours..."
    ):
        distances = get_road_distance_matrix(
            tuple((float(lat), float(lon)) for lat, lon in snapped_coords_lat_lon),
            api_key,
            routing_profile,
        )
    # Null matrix cells are retained as unavailable directed links (+inf). A missing
    # customer-to-customer link only prevents that consolidation; it does not abort
    # the entire solve. A missing warehouse-to-customer route is diagnosed in optimize().
    matrix_array = np.asarray(distances, dtype=float)
    unreachable_pair_count = int(np.isinf(matrix_array).sum())
    if unreachable_pair_count:
        st.warning(
            f"HeiGIT returned {unreachable_pair_count:,} unreachable directed pairs. "
            "The optimizer will exclude those links and continue where feasible. "
            "If a warehouse-to-customer link is unavailable, that customer will be reported below."
        )

    with st.spinner("Generating candidate freight routes and solving the MILP..."):
        detail, routes, selected, solver = optimize(
            orders,
            maxstops,
            distances,
            snapped_origin,
            snapped_pool_points,
        )
    origin = snapped_origin
    available_pool_points = snapped_pool_points
    origin_snap_miles = snap_miles[0]
    if origin_snap_miles > 0.25:
        st.warning(
            f"The warehouse coordinate was moved {origin_snap_miles:.2f} miles to the nearest "
            "truck-routable road. Verify the warehouse ZIP or enter exact dock coordinates."
        )
except Exception as exc:
    st.error(str(exc))
    st.stop()

base = float(detail["Direct_Cost"].sum())
total = float(routes["Cost"].sum())
saved = base - total

c1, c2, c3, c4 = st.columns(4)
c1.metric("Orders", f"{len(detail):,}")
c2.metric("Direct shipping", f"${base:,.0f}")
c3.metric("Optimized estimate", f"${total:,.0f}")
c4.metric("Estimated savings", f"${saved:,.0f}", f"{saved / base:.1%}" if base else None)

t1, t2, t3, t4 = st.tabs(["Routes & savings", "Route map", "Orders", "Assumptions"])
with t1:
    st.subheader("Recommended shipping plan")
    st.caption(f"Optimization status: {solver.message}")
    st.dataframe(routes, hide_index=True, use_container_width=True)
    st.download_button(
        "Download routing plan CSV",
        routes.to_csv(index=False).encode("utf-8"),
        "routing_plan.csv",
        "text/csv",
    )
    chart = routes.groupby("Mode", as_index=False).agg(Cost=("Cost", "sum"), Orders=("Orders", "sum"))
    st.plotly_chart(
        px.bar(chart, x="Mode", y="Cost", color="Mode", title="Cost by selected shipping mode"),
        use_container_width=True,
    )
with t2:
    st.plotly_chart(
        route_map(detail, selected, origin, origin_label, available_pool_points),
        use_container_width=True,
    )
    st.caption(
        "Route mileage and optimization use HeiGIT road-network distances from snapped road coordinates. "
        "All pool points in the selected region are considered; pool-point local LTL legs only serve customers "
        "in that pool point's state. Map lines connect stops schematically rather than showing detailed road geometry."
    )
with t3:
    st.dataframe(detail, hide_index=True, use_container_width=True)
    if "Road_Snap_Miles" in detail.columns:
        st.caption("Road_Snap_Miles shows the distance from the original customer coordinate to the nearest truck-routable road point.")
    st.download_button(
        "Download geocoded orders CSV",
        detail.to_csv(index=False).encode("utf-8"),
        "geocoded_orders.csv",
        "text/csv",
    )
    st.map(detail.rename(columns={"Latitude": "lat", "Longitude": "lon"})[["lat", "lon", "Pallets"]], size="Pallets")
with t4:
    assumptions = f"""**Location and routing**  
Customer ZIPs are geocoded with `pgeocode` using the GeoNames postal-code dataset.  
Warehouse: **{origin_label}**. Destination region: **{selected_region}**. Eligible pool points: **{', '.join(available_pool_points)}**.  
Road distances use HeiGIT/openrouteservice profile `{routing_profile}` and are converted from meters to miles. Before matrix calculation, ZIP centroids are snapped to the nearest truck-routable road within 5 km; supplied customer/warehouse and configured pool-point coordinates use a 350 m snap radius. The customer table reports `Road_Snap_Miles`, the adjustment from the original coordinate to the road. The directed road-distance matrix is cached for 24 hours. ZIP-centroid coordinates approximate a delivery area; exact dock coordinates remain preferable.
Order source: **{source_description}**. Customer orders are restricted to the selected destination region ({', '.join(sorted(region_states))}). Synthetic orders are sampled without replacement from the public GeoNames US ZIP dataset. The optional state filter is data-driven, and the minimum pool-point distance filter uses straight-line miles to a pool point in the customer's own state for sample distribution only. All freight-cost and route-feasibility distances use the HeiGIT road matrix.

**Cost models**  
LTL = `1.23 × (13 + 0.06 × road miles + 0.056 × weight in lb)`  
TL = `400 + 1.92686 × road miles`  
Partial TL = `80% × TL` for 9–18 pallets.  
Direct LTL applies to **1–8 pallets**; direct TL applies to 19+ pallets, with additional trucks above 30.  
Multistop TL = TL on total sequenced road miles + **$75 per additional delivery stop**. Every stop must satisfy the approximate **{MAX_MULTISTOP_CORRIDOR_MILES:.0f}-mile corridor** test based on road-distance detour excess; the farthest destination is last.  
Pool = TL from warehouse to a configured pool point in the selected region + LTL from that pool point to each customer in the **same state as the pool point**; **no handling charge**. The optimizer evaluates every pool point in the selected region.

**Optimization and limitations**  
The MILP is a set-partitioning model over a bounded heuristic set of candidate routes, not an exhaustive vehicle-routing solver. It covers each order exactly once and minimizes estimated transportation cost. The candidate generator considers up to 24 nearby orders per seed order. Pool-point local delivery is constrained to the pool point's state; cross-state pool distribution is prohibited. No appointment windows, driver hours/HOS, fuel surcharges, backhauls, pool handling, or actual truck-specific dimensions/weight restrictions are modeled. HGV routing uses the general truck profile; ZIP centroids are not exact loading docks. Matrix road distances are profile-based network distances, not live traffic observations or guaranteed carrier routes. Solver time limit is 25 seconds with a 1.5% relative gap target."""
    st.markdown(assumptions)
