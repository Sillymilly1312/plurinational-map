import os
import glob
import zipfile
import urllib.request
import requests
import geopandas as gpd
import pandas as pd

# ==============================================================================
# CONFIGURATION & DIRECTORIES
# ==============================================================================
RAW_DIR = "data/raw"
OVERRIDE_DIR = "data/raw/overrides"
OUT_DIR = "data/output"
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OVERRIDE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

CRS = "EPSG:5070"  # North America Albers Equal Area Conic (meters)


def download_file(url: str, dest_path: str) -> str:
    """Download a file if it does not already exist locally."""
    if not os.path.exists(dest_path):
        print(f"Downloading {url} -> {dest_path} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(dest_path, "wb") as out:
            out.write(resp.read())
    return dest_path


def clean_geom(gdf: gpd.GeoDataFrame, tol: float = 1500.0) -> gpd.GeoDataFrame:
    """Simplify topology-safely and repair self-intersections."""
    gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf["geometry"].simplify(tol, preserve_topology=True).buffer(0)
    return gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty]


# ==============================================================================
# STEP 1: AUTO-DOWNLOAD ALL BASE DATASETS
# ==============================================================================
# A. US + Canada Sovereign Landmass Mask (Natural Earth 50m Admin 0)
ne_zip = download_file(
    "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip",
    f"{RAW_DIR}/ne_50m_admin_0_countries.zip",
)
countries = gpd.read_file(f"zip://{ne_zip}").to_crs(CRS)
us_can_land = countries[countries["ADM0_A3"].isin(["USA", "CAN"])].dissolve()
us_can_land = clean_geom(us_can_land, tol=1000.0)

# B. HydroSHEDS HydroBASINS North America (Level 4 basins + Level 3 major river basins)
# Provides exact watershed divides ("coast to crest", never splitting a drainage basin)
hybas_zip = download_file(
    "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_na_lev01-12_v1c.zip",
    f"{RAW_DIR}/hybas_na_lev01-12_v1c.zip",
)
# Read Level 4 sub-basins inside the multi-level zip
basins_l4 = gpd.read_file(f"zip://{hybas_zip}!hybas_na_lev04_v1c.shp").to_crs(CRS)

# C. EPA/CEC North American Level II Ecoregions (for ecological triangulation of basins)
eco_zip = download_file(
    "https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/cec_na/na_cec_eco_l2.zip",
    f"{RAW_DIR}/na_cec_eco_l2.zip",
)
ecoregions = gpd.read_file(f"zip://{eco_zip}").to_crs(CRS)
ecoregions = ecoregions.dissolve(by="NA_L2NAME").reset_index()[["NA_L2NAME", "geometry"]]
ecoregions = clean_geom(ecoregions, tol=2000.0)

# D. Native Land Digital API (Indigenous Territories)
nl_key = os.environ.get("NATIVE_LAND_KEY", "").strip()
if not nl_key:
    raise RuntimeError("Missing NATIVE_LAND_KEY environment variable in GitHub Secrets.")

nl_geojson_path = f"{RAW_DIR}/native_land_territories.geojson"
nl_url = f"https://native-land.ca/api/polygons/geojson/territories?key={nl_key}"
resp = requests.get(nl_url, timeout=180)
resp.raise_for_status()
with open(nl_geojson_path, "wb") as f:
    f.write(resp.content)

indigenous = gpd.read_file(nl_geojson_path).to_crs(CRS)

# E. 2025 US Census TIGER/Line States & Counties (for New Afrika State Claim & Black Belt)
states_zip = download_file(
    "https://www2.census.gov/geo/tiger/TIGER2025/STATE/tl_2025_us_state.zip",
    f"{RAW_DIR}/tl_2025_us_state.zip",
)
counties_zip = download_file(
    "https://www2.census.gov/geo/tiger/TIGER2025/COUNTY/tl_2025_us_county.zip",
    f"{RAW_DIR}/tl_2025_us_county.zip",
)
states = gpd.read_file(f"zip://{states_zip}").to_crs(CRS)
counties = gpd.read_file(f"zip://{counties_zip}").to_crs(CRS)


# ==============================================================================
# STEP 2: BUILD BIOREGIONS VIA MCCLOSKEY'S CASCADIA FRAMEWORK
# ==============================================================================
# Rule 1: Clip basins to US + Canada so Arctic/Mexican drainages outside scope are excluded
basins_us_can = gpd.clip(basins_l4, us_can_land)
basins_us_can = clean_geom(basins_us_can, tol=1500.0)

# Rule 2: Group hydrologically connected basins by MAIN_BAS (major river drainage system:
# e.g., Columbia, Fraser, Yukon, Mackenzie, Nelson-Saskatchewan, St. Lawrence/Great Lakes,
# Mississippi, Missouri, Ohio, Rio Grande, Colorado, Sacramento-San Joaquin, etc.)
major_drainages = basins_us_can.dissolve(by="MAIN_BAS").reset_index()

# Rule 3: For small coastal drainage systems (where MAIN_BAS area < 150,000 km^2, such as
# Puget Sound / Salish Sea / Oregon Coast / Coastal BC / New England coastal streams),
# group them by their dominant CEC Level II Ecoregion so coastal mountain-to-sea slopes
# form unified bioregions (matching McCloskey's Coast-to-Crest Cascadia rule).
major_drainages["area_km2"] = major_drainages.geometry.area / 1e6
large_basins = major_drainages[major_drainages["area_km2"] >= 150000].copy()
coastal_small = major_drainages[major_drainages["area_km2"] < 150000].copy()

# Assign dominant ecoregion to each intact basin via representative point (never splitting a basin)
large_pts = large_basins.copy()
large_pts["geometry"] = large_pts.geometry.representative_point()
large_joined = gpd.sjoin(large_pts, ecoregions, how="left", predicate="within")
large_basins["BIOREGION"] = (
    large_joined["NA_L2NAME"].fillna("Interior Basin")
    + " Watershed ("
    + large_basins["MAIN_BAS"].astype(str)
    + ")"
)

coastal_pts = coastal_small.copy()
coastal_pts["geometry"] = coastal_pts.geometry.representative_point()
coastal_joined = gpd.sjoin(coastal_pts, ecoregions, how="left", predicate="within")
coastal_small["BIOREGION"] = coastal_joined["NA_L2NAME"].fillna("Coastal Drainage") + " Coast-to-Crest"
coastal_grouped = coastal_small.dissolve(by="BIOREGION").reset_index()[["BIOREGION", "geometry"]]

bioregions = pd.concat(
    [large_basins[["BIOREGION", "geometry"]], coastal_grouped[["BIOREGION", "geometry"]]],
    ignore_index=True,
)
bioregions = gpd.GeoDataFrame(bioregions, crs=CRS)
bioregions = clean_geom(bioregions, tol=1500.0)
bioregions.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/base_bioregions_unclipped.geojson", driver="GeoJSON")


# ==============================================================================
# STEP 3: INDIGENOUS TERRITORIES + CUSTOM OVERRIDES + CONFLICTING CLAIMS
# ==============================================================================
name_col = "Name" if "Name" in indigenous.columns else indigenous.columns[0]
indigenous = indigenous[[name_col, "geometry"]].rename(columns={name_col: "Nation"})
indigenous = gpd.clip(indigenous, us_can_land)
indigenous = clean_geom(indigenous, tol=1200.0)

# Ingest any custom override GeoJSONs from data/raw/overrides/*.geojson
# Supported optional property in override GeoJSON features:
#   - "Nation": string name of the nation
#   - "mode": "replace" (replaces matching Nation polygon) or "union" (merges/expands into existing)
override_files = sorted(glob.glob(f"{OVERRIDE_DIR}/*.geojson"))
for ov_path in override_files:
    print(f"Applying custom Indigenous override: {ov_path}")
    ov_gdf = gpd.read_file(ov_path).to_crs(CRS)
    ov_name_col = "Nation" if "Nation" in ov_gdf.columns else ("Name" if "Name" in ov_gdf.columns else ov_gdf.columns[0])
    ov_gdf = ov_gdf.rename(columns={ov_name_col: "Nation"})
    if "mode" not in ov_gdf.columns:
        ov_gdf["mode"] = "union"
    ov_gdf = clean_geom(ov_gdf[["Nation", "mode", "geometry"]], tol=1000.0)

    replace_names = ov_gdf[ov_gdf["mode"] == "replace"]["Nation"].unique()
    if len(replace_names) > 0:
        indigenous = indigenous[~indigenous["Nation"].isin(replace_names)]

    indigenous = pd.concat([indigenous, ov_gdf[["Nation", "geometry"]]], ignore_index=True)

# Dissolve same-named polygons (e.g., displaced nations merged with ancestral homelands)
indigenous = indigenous.dissolve(by="Nation").reset_index()
indigenous = clean_geom(indigenous, tol=1200.0)

# Detect pairwise conflicting/overlapping Indigenous claims
left_ind = indigenous.rename(columns={"Nation": "Nation_A"})
right_ind = indigenous.rename(columns={"Nation": "Nation_B"})
overlaps = gpd.overlay(left_ind, right_ind, how="intersection")
overlaps = overlaps[overlaps["Nation_A"] < overlaps["Nation_B"]]
overlaps = clean_geom(overlaps, tol=1000.0)

indigenous.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_nations.geojson", driver="GeoJSON")
overlaps.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_overlaps.geojson", driver="GeoJSON")


# ==============================================================================
# STEP 4: NEW AFRIKA (2 SEPARATE FILES) & INDIGENOUS AUTONOMOUS ENCLAVES
# ==============================================================================
# File A: Republic of New Afrika 5-State Claim (LA=22, MS=28, AL=01, GA=13, SC=45)
rna_state_fips = ["22", "28", "01", "13", "45"]
na_state_raw = states[states["STATEFP"].isin(rna_state_fips)].dissolve()
na_state_raw = clean_geom(na_state_raw, tol=1200.0)

# File B: Black Belt Crescent Claim (contiguous Black Belt coastal plain & alluvial counties)
# Optional override: drop data/raw/overrides/new_afrika_black_belt.geojson to replace this default
bb_override_path = f"{OVERRIDE_DIR}/new_afrika_black_belt.geojson"
if os.path.exists(bb_override_path):
    na_bb_raw = gpd.read_file(bb_override_path).to_crs(CRS).dissolve()
else:
    bb_states = ["51", "37", "45", "13", "01", "28", "22", "05"]
    c_4326 = counties[counties["STATEFP"].isin(bb_states)].to_crs("EPSG:4326")
    cx, cy = c_4326.geometry.centroid.x, c_4326.geometry.centroid.y
    na_bb_raw = c_4326[(cy < 37.0) & (cy > 30.2) & (cx > -92.2) & (cx < -76.5)].to_crs(CRS).dissolve()
na_bb_raw = clean_geom(na_bb_raw, tol=1200.0)

# Optional override for 5-state claim: data/raw/overrides/new_afrika_state_claim.geojson
state_override_path = f"{OVERRIDE_DIR}/new_afrika_state_claim.geojson"
if os.path.exists(state_override_path):
    na_state_raw = clean_geom(gpd.read_file(state_override_path).to_crs(CRS).dissolve(), tol=1200.0)

# Carve Indigenous Nations out of New Afrika & export light-green autonomous regions
indig_union = indigenous.dissolve()

indig_in_na_state = gpd.overlay(indigenous, na_state_raw[["geometry"]], how="intersection")
indig_in_na_state = clean_geom(indig_in_na_state, tol=1000.0)
na_state_final = gpd.overlay(na_state_raw[["geometry"]], indig_union[["geometry"]], how="difference")
na_state_final = clean_geom(na_state_final, tol=1200.0)

indig_in_na_bb = gpd.overlay(indigenous, na_bb_raw[["geometry"]], how="intersection")
indig_in_na_bb = clean_geom(indig_in_na_bb, tol=1000.0)
na_bb_final = gpd.overlay(na_bb_raw[["geometry"]], indig_union[["geometry"]], how="difference")
na_bb_final = clean_geom(na_bb_final, tol=1200.0)

indig_in_na_state.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_in_na_state.geojson", driver="GeoJSON")
na_state_final.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/new_afrika_state_final.geojson", driver="GeoJSON")

indig_in_na_bb.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_in_na_bb.geojson", driver="GeoJSON")
na_bb_final.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/new_afrika_black_belt_final.geojson", driver="GeoJSON")


# ==============================================================================
# STEP 5: REDRAW BIOREGIONS TO SNAP ONTO SOVEREIGN BORDERS (UNCLAIMED ONLY)
# ==============================================================================
# Combine all Indigenous territories + New Afrika (State Claim) into the sovereign mask
sovereign_mask_state = gpd.overlay(indig_union[["geometry"]], na_state_final[["geometry"]], how="union").dissolve()
residual_bio_state = gpd.overlay(bioregions, sovereign_mask_state[["geometry"]], how="difference")
residual_bio_state = clean_geom(residual_bio_state, tol=1200.0)
residual_bio_state.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/residual_bioregions.geojson", driver="GeoJSON")

# Also export residual bioregions paired with the Black Belt variant so you can toggle both
sovereign_mask_bb = gpd.overlay(indig_union[["geometry"]], na_bb_final[["geometry"]], how="union").dissolve()
residual_bio_bb = gpd.overlay(bioregions, sovereign_mask_bb[["geometry"]], how="difference")
residual_bio_bb = clean_geom(residual_bio_bb, tol=1200.0)
residual_bio_bb.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/residual_bioregions_bb_variant.geojson", driver="GeoJSON")

print("Build complete! All GeoJSON layers saved to data/output/.")
