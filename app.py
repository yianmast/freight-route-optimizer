import math
import os
import re
from typing import Iterable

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

st.set_page_config(page_title="🍀Freight Route Optimizer", layout="wide")
st.title("🚚 Freight Route Optimizer")
st.caption(
    "ZIP-based customer locations, road-network mileage from HeiGIT/openrouteservice, "
    "and a mixed-integer shipping-mode comparison. Cost assumptions are illustrative."
)

HEIGIT_MATRIX_URL = "https://api.heigit.org/openrouteservice/v2/matrix"
METERS_PER_MILE = 1609.344
MAX_MATRIX_ROUTES_PER_REQUEST = 2400  # Stay below the service's 2,500-route matrix limit.
MAX_MATRIX_SOURCE_ROWS = 25
MAX_MULTISTOP_CORRIDOR_MILES = 30.0

# These are the only fixed geographic locations in the application: the pool-point options.
# The warehouse is entered by the user, and customer locations come from the uploaded file.
POOL_POINTS = {
    "Los Angeles, CA": (34.05, -118.24),
    "Dallas, TX": (32.78, -96.80),
    "Newark, NJ": (40.74, -74.17),
    "Orlando, FL": (28.54, -81.38),
}


def clean_zip(value) -> str:
    """Normalize ZIP/ZIP+4 values to a five-digit US ZIP string."""
    if pd.isna(value):
        return ""
    digits = re.sub(r"\D", "", str(value).strip())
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
    return {
        row["postal_code"]: row._asdict()
        for row in lookup.itertuples(index=False)
    }


def get_record_value(record: dict, key: str, default=""):
    value = record.get(key, default)
    if pd.isna(value):
        return default
    return value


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
    # Geocode all ZIPs to fill City/State too; only rows without exact coordinates
    # depend on the returned latitude/longitude values.
    zip_records = lookup_zip_records(tuple(sorted(set(df["ZIP"].tolist()))))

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
    matrix = np.full((n_locations, n_locations), np.nan, dtype=float)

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

    if not np.isfinite(matrix).all():
        bad = np.argwhere(~np.isfinite(matrix))
        row, column = bad[0]
        raise RuntimeError(
            "HeiGIT could not route between every location. The first unreachable pair is "
            f"location {row + 1} to location {column + 1}. ZIP-centroid coordinates can be "
            "too far from a routable road; provide exact customer/warehouse coordinates and retry."
        )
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
    endpoint = max(group, key=lambda k: distances[origin_index][k + 1])
    endpoint_index = endpoint + 1
    direct_to_endpoint = distances[origin_index][endpoint_index]
    max_detour_excess = 2 * MAX_MULTISTOP_CORRIDOR_MILES

    for customer_index in group:
        matrix_index = customer_index + 1
        detour_excess = (
            distances[origin_index][matrix_index]
            + distances[matrix_index][endpoint_index]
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
    legs = [
        (coords[a], coords[b], "Multistop TL")
        for a, b in zip(path_indices, path_indices[1:])
    ]
    total_miles = sum(
        distances[a][b] for a, b in zip(path_indices, path_indices[1:])
    )
    return route_order, legs, total_miles


def optimize(
    df: pd.DataFrame,
    maxstops: int,
    distances: list,
    origin: tuple[float, float],
    pool_name: str,
    pool: tuple[float, float],
):
    """Set-partitioning MILP over candidates priced with actual road-network miles."""
    df = df.copy()
    n = len(df)
    coords = [origin] + [
        (float(row.Latitude), float(row.Longitude)) for row in df.itertuples()
    ] + [pool]
    pool_index = n + 1
    rng = np.random.default_rng(2027)

    baseline = []
    for i, row in df.iterrows():
        road_miles = distances[0][i + 1]
        pallets = int(row.Pallets)
        if pallets <= 8:
            baseline.append((ltl(road_miles, row.Weight), "LTL"))
        elif pallets <= 18:
            baseline.append((0.8 * tl(road_miles), "Partial TL"))
        else:
            baseline.append((math.ceil(pallets / 30) * tl(road_miles), "TL"))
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
            (j for j in range(n) if j != i),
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

    # Pool option: one road linehaul to the selected pool point + local LTL deliveries.
    pool_name_short = pool_name
    nearby = sorted(range(n), key=lambda j: distances[pool_index][j + 1])
    linehaul_miles = distances[0][pool_index]
    for i in range(n):
        neighbors = sorted(
            (j for j in nearby if j != i),
            key=lambda j: distances[i + 1][j + 1],
        )[: min(n - 1, 24)]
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
                group.append(j)
                pallets = proposed_pallets
                if len(group) >= 2:
                    legs = [(origin, pool, "Pool linehaul")] + [
                        (pool, coords[k + 1], "Pool local LTL") for k in group
                    ]
                    local_miles = sum(distances[pool_index][k + 1] for k in group)
                    cost = tl(linehaul_miles) + sum(
                        ltl(distances[pool_index][k + 1], df.loc[k, "Weight"])
                        for k in group
                    )
                    add(
                        "Pool via " + pool_name_short,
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


def route_map(df, selected, origin, origin_label, pool_name, pool):
    """Show stop connections; distances used by the model are road-network distances."""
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
    fig.add_trace(
        go.Scattergeo(
            lon=[pool[1]],
            lat=[pool[0]],
            mode="markers+text",
            marker=dict(size=12, color="#2563eb", symbol="diamond"),
            text=[pool_name],
            textposition="top center",
            name="Pool point",
        )
    )
    city_labels = df["City"].fillna("").astype(str) + ", " + df["State"].fillna("").astype(str)
    fig.add_trace(
        go.Scattergeo(
            lon=df["Longitude"],
            lat=df["Latitude"],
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
    st.subheader("Warehouse")
    warehouse_zip = st.text_input("Warehouse ZIP code", value="", placeholder="e.g. 60617", max_chars=10)
    warehouse_latitude = st.text_input("Exact warehouse latitude (optional)", value="")
    warehouse_longitude = st.text_input("Exact warehouse longitude (optional)", value="")

    st.subheader("Pool point")
    pool_name = st.selectbox("Pool point", list(POOL_POINTS.keys()), index=1)
    pool_coords = POOL_POINTS[pool_name]

    st.subheader("Routing")
    routing_profile_label = st.selectbox(
        "Road routing profile",
        ["Truck (HGV)", "Car (fallback)"],
        index=0,
        help="HGV uses the heavy-goods-vehicle road profile. It does not apply custom trailer dimensions in the Matrix API.",
    )
    routing_profile = "driving-hgv" if routing_profile_label == "Truck (HGV)" else "driving-car"
    maxstops = st.slider("Maximum delivery stops per multistop truckload", 1, 10, 4)
    st.caption("Multistop corridor allowance: 30 road-network miles off the warehouse-to-farthest-stop corridor (detour-excess test).")

uploaded_file = st.file_uploader(
    "Upload customer orders (CSV or Excel)",
    type=["csv", "xlsx"],
    help="Customer ZIP codes are geocoded automatically. Exact customer coordinates can be supplied to override ZIP centroids.",
)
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

if uploaded_file is None:
    st.info(
        "Upload an order file to start. Required columns: Customer_Name, ZIP, Weight, Pallets, Cube and Cases. "
        "City, State, Order_ID, Latitude and Longitude are optional."
    )
    st.stop()

api_key = get_api_key()
if not api_key:
    st.error(
        "HeiGIT API key is not configured. Add `HEIGIT_API_KEY` to Streamlit Cloud → "
        "App settings → Secrets, or set it as an environment variable locally."
    )
    st.stop()

try:
    raw_orders = read_upload(uploaded_file)
    with st.spinner("Validating orders and geocoding ZIP codes..."):
        orders = normalize_orders(raw_orders)
    origin, origin_label = geocode_warehouse(
        warehouse_zip,
        warehouse_latitude,
        warehouse_longitude,
    )
except Exception as exc:
    st.error(str(exc))
    st.stop()

# Build the matrix order: warehouse, each customer row, then the selected pool point.
coords_lat_lon = [origin] + [
    (float(row.Latitude), float(row.Longitude)) for row in orders.itertuples()
] + [pool_coords]
location_count = len(coords_lat_lon)
rows_per_request = max(
    1,
    min(MAX_MATRIX_SOURCE_ROWS, MAX_MATRIX_ROUTES_PER_REQUEST // location_count),
)
request_count = math.ceil(location_count / rows_per_request)

st.caption(
    f"{len(orders):,} orders · {location_count:,} routed locations · "
    f"approximately {location_count * location_count:,} directed road pairs across "
    f"{request_count:,} HeiGIT Matrix request(s)."
)

try:
    with st.spinner(
        f"Calculating HGV road distances for {location_count:,} locations. "
        "First run can take longer; the matrix is cached for 24 hours..."
    ):
        distances = get_road_distance_matrix(
            tuple((float(lat), float(lon)) for lat, lon in coords_lat_lon),
            api_key,
            routing_profile,
        )
    with st.spinner("Generating candidate freight routes and solving the MILP..."):
        detail, routes, selected, solver = optimize(
            orders,
            maxstops,
            distances,
            origin,
            pool_name,
            pool_coords,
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
        route_map(detail, selected, origin, origin_label, pool_name, pool_coords),
        use_container_width=True,
    )
    st.caption(
        "Route mileage and optimization use HeiGIT road-network distances. Map lines connect the routed "
        "stops schematically; they are not the detailed road geometry returned by turn-by-turn directions."
    )
with t3:
    st.dataframe(detail, hide_index=True, use_container_width=True)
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
Warehouse: **{origin_label}**. Pool point: **{pool_name}** (fixed pool-point coordinates).  
Road distances use HeiGIT/openrouteservice profile `{routing_profile}` and are converted from meters to miles. The directed road-distance matrix is cached for 24 hours. ZIP-centroid coordinates approximate a delivery area; provide exact customer/warehouse coordinates when available.

**Cost models**  
LTL = `1.23 × (13 + 0.06 × road miles + 0.056 × weight in lb)`  
TL = `400 + 1.92686 × road miles`  
Partial TL = `80% × TL` for 9–18 pallets.  
Direct LTL applies to **1–8 pallets**; direct TL applies to 19+ pallets, with additional trucks above 30.  
Multistop TL = TL on total sequenced road miles + **$75 per additional delivery stop**. Every stop must satisfy the approximate **{MAX_MULTISTOP_CORRIDOR_MILES:.0f}-mile corridor** test based on road-distance detour excess; the farthest destination is last.  
Pool = TL from warehouse to the selected pool point + LTL from the pool point to each customer; **no handling charge**.

**Optimization and limitations**  
The MILP is a set-partitioning model over a bounded heuristic set of candidate routes, not an exhaustive vehicle-routing solver. It covers each order exactly once and minimizes estimated transportation cost. The candidate generator considers up to 24 nearby orders per seed order. No appointment windows, driver hours/HOS, fuel surcharges, backhauls, pool handling, or actual truck-specific dimensions/weight restrictions are modeled. HGV routing uses the general truck profile; ZIP centroids are not exact loading docks. Matrix road distances are profile-based network distances, not live traffic observations or guaranteed carrier routes. Solver time limit is 25 seconds with a 1.5% relative gap target."""
    st.markdown(assumptions)
