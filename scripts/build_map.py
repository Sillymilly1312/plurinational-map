import glob
import os
import urllib.request

import geopandas as gpd
import pandas as pd
import requests
import shapely

RAW_DIR = "data/raw"
OVERRIDE_DIR = "data/raw/overrides"
OUT_DIR = "data/output"
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OVERRIDE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

CRS = "EPSG:5070"


def download_file(url: str, dest_path: str) -> str:
    """Download to a temporary file so an interrupted download is never cached as complete."""
    if not os.path.exists(dest_path):
        print(f"Downloading {url} -> {dest_path} ...")
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Accept": "*/*",
            },
        )
        temp_path = f"{dest_path}.part"
        try:
            with urllib.request.urlopen(req, timeout=180) as resp, open(temp_path, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if os.path.getsize(temp_path) == 0:
                raise RuntimeError(f"Downloaded an empty file from {url}")
            os.replace(temp_path, dest_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    return dest_path


def clean_geom(gdf: gpd.GeoDataFrame, tol: float = 0.0) -> gpd.GeoDataFrame:
    """Drop unusable geometries and repair topology before any spatial operation."""
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(gdf.copy() if gdf is not None else {}, geometry="geometry", crs=getattr(gdf, "crs", None))
    if gdf.geometry.name not in gdf.columns:
        raise ValueError("GeoDataFrame has no active geometry column")

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        return gdf

    def repair(geom):
        if geom is None or geom.is_empty:
            return None
        try:
            geom = shapely.make_valid(geom)
        except Exception:
            geom = geom.buffer(0)
        if tol > 0:
            geom = geom.simplify(tol, preserve_topology=True)
        # buffer(0) is a useful second repair for polygonal topology, while
        # make_valid handles cases where buffer(0) alone is insufficient.
        try:
            geom = geom.buffer(0)
            geom = shapely.make_valid(geom)
        except Exception:
            geom = geom.buffer(0)
        return geom

    gdf[gdf.geometry.name] = gdf.geometry.map(repair)
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()


def safe_overlay(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
    how: str,
) -> gpd.GeoDataFrame:
    """Run an overlay only after repairing both inputs; retry with a second repair."""
    left = clean_geom(left)
    right = clean_geom(right)
    if left.crs is not None and right.crs is not None and left.crs != right.crs:
        right = right.to_crs(left.crs)

    try:
        result = gpd.overlay(left, right, how=how, make_valid=True)
    except Exception as first_error:
        left = clean_geom(left.assign(geometry=left.geometry.buffer(0)))
        right = clean_geom(right.assign(geometry=right.geometry.buffer(0)))
        try:
            result = gpd.overlay(left, right, how=how, make_valid=True)
        except Exception as second_error:
            raise RuntimeError(
                f"Spatial overlay ({how}) failed after repairing both inputs: {second_error}"
            ) from first_error
    return clean_geom(result)


def fetch_geoboundaries(iso3: str, adm: str, out_path: str) -> gpd.GeoDataFrame:
    if not os.path.exists(out_path):
        api_url = f"https://www.geoboundaries.org/api/current/gbOpen/{iso3}/{adm}/"
        r = requests.get(api_url, timeout=60)
        r.raise_for_status()
        meta = r.json()
        gj_url = meta.get("gjDownloadURL")
        if not gj_url:
            raise RuntimeError(f"No gjDownloadURL returned for {iso3} {adm}")
        download_file(gj_url, out_path)
    return clean_geom(gpd.read_file(out_path).to_crs(CRS))


# 1. US + Canada landmass mask. Repair source features before dissolving them;
# dissolving invalid source polygons was the source of recent GEOS failures.
usa_adm0 = fetch_geoboundaries("USA", "ADM0", f"{RAW_DIR}/geoboundaries_USA_ADM0.geojson")
can_adm0 = fetch_geoboundaries("CAN", "ADM0", f"{RAW_DIR}/geoboundaries_CAN_ADM0.geojson")
land_parts = clean_geom(
    gpd.GeoDataFrame(
        pd.concat([usa_adm0[["geometry"]], can_adm0[["geometry"]]], ignore_index=True),
        crs=CRS,
    )
)
us_can_land = clean_geom(land_parts.dissolve(), tol=1200.0)

# 2. Bioregions (EPA/CEC Level II Ecoregions with ADM1 fallback + custom override)
bioregions = None
eco_zip_path = f"{RAW_DIR}/na_cec_eco_l2.zip"
for eco_url in [
    "https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/cec_na/na_cec_eco_l2.zip",
    "https://gaftp.epa.gov/EPADataCommons/ORD/Ecoregions/cec_na/na_cec_eco_l2.zip",
]:
    try:
        download_file(eco_url, eco_zip_path)
        eco_gdf = clean_geom(gpd.read_file(f"zip://{eco_zip_path}").to_crs(CRS))
        eco_gdf = safe_overlay(eco_gdf, us_can_land, how="intersection")
        if "NA_L2NAME" not in eco_gdf.columns:
            raise KeyError("EPA/CEC data is missing the NA_L2NAME field")
        eco_gdf = clean_geom(
            eco_gdf.dissolve(by="NA_L2NAME").reset_index()[["NA_L2NAME", "geometry"]]
        )
        eco_gdf = eco_gdf.rename(columns={"NA_L2NAME": "BIOREGION"})
        bioregions = clean_geom(eco_gdf, tol=1500.0)
        break
    except Exception as exc:
        print(f"Ecoregion download/processing attempt failed ({eco_url}): {exc}")
        # A bad/partial cached archive must not block the fallback or next run.
        if os.path.exists(eco_zip_path):
            os.remove(eco_zip_path)

if bioregions is None:
    usa_adm1 = fetch_geoboundaries("USA", "ADM1", f"{RAW_DIR}/geoboundaries_USA_ADM1.geojson")
    can_adm1 = fetch_geoboundaries("CAN", "ADM1", f"{RAW_DIR}/geoboundaries_CAN_ADM1.geojson")
    usa_adm1_name = "shapeName" if "shapeName" in usa_adm1.columns else next(
        (c for c in usa_adm1.columns if c != usa_adm1.geometry.name), None
    )
    can_adm1_name = "shapeName" if "shapeName" in can_adm1.columns else next(
        (c for c in can_adm1.columns if c != can_adm1.geometry.name), None
    )
    if not usa_adm1_name or not can_adm1_name:
        raise RuntimeError("Could not find administrative-region names in geoBoundaries data")
    adm1_all = pd.concat(
        [
            usa_adm1[[usa_adm1_name, "geometry"]].rename(columns={usa_adm1_name: "BIOREGION"}),
            can_adm1[[can_adm1_name, "geometry"]].rename(columns={can_adm1_name: "BIOREGION"}),
        ],
        ignore_index=True,
    )
    adm1_all = clean_geom(gpd.GeoDataFrame(adm1_all, crs=CRS))
    adm1_all = safe_overlay(adm1_all, us_can_land, how="intersection")
    bioregions = clean_geom(
        clean_geom(adm1_all).dissolve(by="BIOREGION").reset_index(), tol=1500.0
    )

custom_bio_path = f"{OVERRIDE_DIR}/bioregions_custom.geojson"
if os.path.exists(custom_bio_path):
    cb = clean_geom(gpd.read_file(custom_bio_path).to_crs(CRS))
    cb_col = "BIOREGION" if "BIOREGION" in cb.columns else (
        "Name" if "Name" in cb.columns else next((c for c in cb.columns if c != cb.geometry.name), None)
    )
    if not cb_col:
        raise RuntimeError(f"No bioregion name column found in {custom_bio_path}")
    bioregions = clean_geom(
        cb[[cb_col, "geometry"]].rename(columns={cb_col: "BIOREGION"}), tol=1500.0
    )

bioregions.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/base_bioregions_unclipped.geojson", driver="GeoJSON")

# 3. Indigenous territories via Native Land Digital API + custom overrides + overlaps
nl_key = os.environ.get("NATIVE_LAND_KEY", "").strip()
if not nl_key:
    raise RuntimeError(
        "Missing NATIVE_LAND_KEY in GitHub Secrets. Add the key as a repository Actions secret."
    )

nl_geojson_path = f"{RAW_DIR}/native_land_territories.geojson"
if not os.path.exists(nl_geojson_path):
    nl_url = f"https://native-land.ca/api/polygons/geojson/territories?key={nl_key}"
    resp = requests.get(nl_url, timeout=180)
    resp.raise_for_status()
    with open(nl_geojson_path, "wb") as f:
        f.write(resp.content)

indigenous = clean_geom(gpd.read_file(nl_geojson_path).to_crs(CRS))
name_col = "Name" if "Name" in indigenous.columns else next(
    (c for c in indigenous.columns if c != indigenous.geometry.name), None
)
if not name_col:
    raise RuntimeError("Native Land data has no territory name field")
indigenous = clean_geom(
    safe_overlay(
        indigenous[[name_col, "geometry"]].rename(columns={name_col: "Nation"}),
        us_can_land,
        how="intersection",
    ),
    tol=1200.0,
)

reserved_overrides = {
    os.path.abspath(f"{OVERRIDE_DIR}/bioregions_custom.geojson"),
    os.path.abspath(f"{OVERRIDE_DIR}/new_afrika_state_claim.geojson"),
    os.path.abspath(f"{OVERRIDE_DIR}/new_afrika_black_belt.geojson"),
}

for ov_path in sorted(glob.glob(f"{OVERRIDE_DIR}/*.geojson")):
    if os.path.abspath(ov_path) in reserved_overrides:
        continue
    ov_gdf = clean_geom(gpd.read_file(ov_path).to_crs(CRS))
    ov_col = "Nation" if "Nation" in ov_gdf.columns else (
        "Name" if "Name" in ov_gdf.columns else next((c for c in ov_gdf.columns if c != ov_gdf.geometry.name), None)
    )
    if not ov_col:
        raise RuntimeError(f"No Nation/Name field found in override {ov_path}")
    ov_gdf = ov_gdf.rename(columns={ov_col: "Nation"})
    if "mode" not in ov_gdf.columns:
        ov_gdf["mode"] = "union"
    ov_gdf["mode"] = ov_gdf["mode"].fillna("union").astype(str).str.lower()
    unknown_modes = sorted(set(ov_gdf["mode"]) - {"union", "replace"})
    if unknown_modes:
        raise ValueError(f"Unsupported mode(s) in {ov_path}: {', '.join(unknown_modes)}")
    ov_gdf = clean_geom(ov_gdf[["Nation", "mode", "geometry"]], tol=1000.0)
    replace_names = ov_gdf.loc[ov_gdf["mode"] == "replace", "Nation"].dropna().unique()
    if len(replace_names) > 0:
        indigenous = indigenous[~indigenous["Nation"].isin(replace_names)]
    indigenous = pd.concat([indigenous, ov_gdf[["Nation", "geometry"]]], ignore_index=True)
    indigenous = gpd.GeoDataFrame(indigenous, geometry="geometry", crs=CRS)

indigenous = clean_geom(
    clean_geom(indigenous).dissolve(by="Nation").reset_index(), tol=1200.0
)

left_ind = indigenous.rename(columns={"Nation": "Nation_A"})
right_ind = indigenous.rename(columns={"Nation": "Nation_B"})
overlaps = safe_overlay(left_ind, right_ind, how="intersection")
overlaps = clean_geom(overlaps[overlaps["Nation_A"] < overlaps["Nation_B"]], tol=1000.0)

indigenous.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_nations.geojson", driver="GeoJSON")
overlaps.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_overlaps.geojson", driver="GeoJSON")

# 4. New Afrika (5-state claim & Black Belt core) + Indigenous enclaves
states_zip = download_file(
    "https://www2.census.gov/geo/tiger/TIGER2025/STATE/tl_2025_us_state.zip",
    f"{RAW_DIR}/tl_2025_us_state.zip",
)
counties_zip = download_file(
    "https://www2.census.gov/geo/tiger/TIGER2025/COUNTY/tl_2025_us_county.zip",
    f"{RAW_DIR}/tl_2025_us_county.zip",
)
states = clean_geom(gpd.read_file(f"zip://{states_zip}").to_crs(CRS))
counties = clean_geom(gpd.read_file(f"zip://{counties_zip}").to_crs(CRS))

na_state_raw = clean_geom(
    clean_geom(states[states["STATEFP"].isin(["22", "28", "01", "13", "45"])]).dissolve(),
    tol=1200.0,
)
state_ov = f"{OVERRIDE_DIR}/new_afrika_state_claim.geojson"
if os.path.exists(state_ov):
    state_override = clean_geom(gpd.read_file(state_ov).to_crs(CRS))
    na_state_raw = clean_geom(state_override.dissolve(), tol=1200.0)

bb_ov = f"{OVERRIDE_DIR}/new_afrika_black_belt.geojson"
if os.path.exists(bb_ov):
    bb_override = clean_geom(gpd.read_file(bb_ov).to_crs(CRS))
    na_bb_raw = clean_geom(bb_override.dissolve(), tol=1200.0)
else:
    bb_states = ["51", "37", "45", "13", "01", "28", "22", "05"]
    c_4326 = clean_geom(counties[counties["STATEFP"].isin(bb_states)]).to_crs("EPSG:4326")
    # Centroids are intentionally calculated in geographic coordinates to retain
    # the existing latitude/longitude selection bounds used by this region rule.
    cx, cy = c_4326.geometry.centroid.x, c_4326.geometry.centroid.y
    bb_candidates = c_4326[(cy < 37.0) & (cy > 30.2) & (cx > -92.2) & (cx < -76.5)].to_crs(CRS)
    na_bb_raw = clean_geom(clean_geom(bb_candidates).dissolve(), tol=1200.0)

indig_union = clean_geom(clean_geom(indigenous).dissolve(), tol=1200.0)

indig_in_na_state = safe_overlay(indigenous, na_state_raw[["geometry"]], how="intersection")
indig_in_na_state = clean_geom(indig_in_na_state, tol=1000.0)
na_state_final = safe_overlay(na_state_raw[["geometry"]], indig_union[["geometry"]], how="difference")
na_state_final = clean_geom(na_state_final, tol=1200.0)

indig_in_na_bb = safe_overlay(indigenous, na_bb_raw[["geometry"]], how="intersection")
indig_in_na_bb = clean_geom(indig_in_na_bb, tol=1000.0)
a_bb_final = safe_overlay(na_bb_raw[["geometry"]], indig_union[["geometry"]], how="difference")
a_bb_final = clean_geom(a_bb_final, tol=1200.0)

indig_in_na_state.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_in_na_state.geojson", driver="GeoJSON")
a_state_final = na_state_final
na_state_final.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/new_afrika_state_final.geojson", driver="GeoJSON")
indig_in_na_bb.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_in_na_bb.geojson", driver="GeoJSON")
a_bb_final.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/new_afrika_black_belt_final.geojson", driver="GeoJSON")

# 5. Residual bioregions exclude Indigenous and New Afrika areas.
mask_state = safe_overlay(
    indig_union[["geometry"]], na_state_final[["geometry"]], how="union"
)
residual_state = safe_overlay(bioregions, clean_geom(mask_state), how="difference")
residual_state = clean_geom(residual_state, tol=1200.0)
residual_state.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/residual_bioregions.geojson", driver="GeoJSON")

mask_bb = safe_overlay(indig_union[["geometry"]], a_bb_final[["geometry"]], how="union")
residual_bb = safe_overlay(bioregions, clean_geom(mask_bb), how="difference")
residual_bb = clean_geom(residual_bb, tol=1200.0)
residual_bb.to_crs("EPSG:4326").to_file(
    f"{OUT_DIR}/residual_bioregions_bb_variant.geojson", driver="GeoJSON"
)

print("Build complete! Outputs written to data/output/.")
