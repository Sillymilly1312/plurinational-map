import os
import glob
import urllib.request
import requests
import geopandas as gpd
import pandas as pd

RAW_DIR = "data/raw"
OVERRIDE_DIR = "data/raw/overrides"
OUT_DIR = "data/output"
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OVERRIDE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

CRS = "EPSG:5070"


def download_file(url: str, dest_path: str) -> str:
    if not os.path.exists(dest_path):
        print(f"Downloading {url} -> {dest_path} ...")
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Accept": "*/*",
            },
        )
        with urllib.request.urlopen(req, timeout=180) as resp, open(dest_path, "wb") as out:
            out.write(resp.read())
    return dest_path


def clean_geom(gdf: gpd.GeoDataFrame, tol: float = 1500.0) -> gpd.GeoDataFrame:
    """Remove null/empty geometries and repair topology before boolean operations."""
    gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    gdf["geometry"] = gdf["geometry"].simplify(tol, preserve_topology=True).buffer(0)
    gdf["geometry"] = gdf.geometry.make_valid()
    return gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()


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
    return gpd.read_file(out_path).to_crs(CRS)


# 1. US + Canada landmass mask
usa_adm0 = fetch_geoboundaries("USA", "ADM0", f"{RAW_DIR}/geoboundaries_USA_ADM0.geojson")
can_adm0 = fetch_geoboundaries("CAN", "ADM0", f"{RAW_DIR}/geoboundaries_CAN_ADM0.geojson")
us_can_land = clean_geom(
    gpd.GeoDataFrame(
        pd.concat([usa_adm0[["geometry"]], can_adm0[["geometry"]]], ignore_index=True),
        crs=CRS,
    ).dissolve(),
    tol=1200.0,
)

# 2. Bioregions (EPA/CEC Level II Ecoregions with ADM1 fallback + custom override)
bioregions = None
eco_zip_path = f"{RAW_DIR}/na_cec_eco_l2.zip"
for eco_url in [
    "https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/cec_na/na_cec_eco_l2.zip",
    "https://gaftp.epa.gov/EPADataCommons/ORD/Ecoregions/cec_na/na_cec_eco_l2.zip",
]:
    try:
        download_file(eco_url, eco_zip_path)
        eco_gdf = gpd.read_file(f"zip://{eco_zip_path}").to_crs(CRS)
        eco_gdf = gpd.clip(eco_gdf, us_can_land)
        eco_gdf = eco_gdf.dissolve(by="NA_L2NAME").reset_index()[["NA_L2NAME", "geometry"]]
        eco_gdf = eco_gdf.rename(columns={"NA_L2NAME": "BIOREGION"})
        bioregions = clean_geom(eco_gdf, tol=1500.0)
        break
    except Exception as exc:
        print(f"Ecoregion download attempt failed ({eco_url}): {exc}")

if bioregions is None:
    usa_adm1 = fetch_geoboundaries("USA", "ADM1", f"{RAW_DIR}/geoboundaries_USA_ADM1.geojson")
    can_adm1 = fetch_geoboundaries("CAN", "ADM1", f"{RAW_DIR}/geoboundaries_CAN_ADM1.geojson")
    usa_adm1_name = "shapeName" if "shapeName" in usa_adm1.columns else usa_adm1.columns[0]
    can_adm1_name = "shapeName" if "shapeName" in can_adm1.columns else can_adm1.columns[0]
    adm1_all = pd.concat(
        [
            usa_adm1[[usa_adm1_name, "geometry"]].rename(columns={usa_adm1_name: "BIOREGION"}),
            can_adm1[[can_adm1_name, "geometry"]].rename(columns={can_adm1_name: "BIOREGION"}),
        ],
        ignore_index=True,
    )
    adm1_all = gpd.clip(gpd.GeoDataFrame(adm1_all, crs=CRS), us_can_land)
    bioregions = clean_geom(adm1_all.dissolve(by="BIOREGION").reset_index(), tol=1500.0)

custom_bio_path = f"{OVERRIDE_DIR}/bioregions_custom.geojson"
if os.path.exists(custom_bio_path):
    cb = gpd.read_file(custom_bio_path).to_crs(CRS)
    cb_col = "BIOREGION" if "BIOREGION" in cb.columns else ("Name" if "Name" in cb.columns else cb.columns[0])
    bioregions = clean_geom(cb[[cb_col, "geometry"]].rename(columns={cb_col: "BIOREGION"}), tol=1500.0)

bioregions.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/base_bioregions_unclipped.geojson", driver="GeoJSON")

# 3. Indigenous territories via Native Land Digital API + custom overrides + overlaps
nl_key = os.environ.get("NATIVE_LAND_KEY", "").strip()
if not nl_key:
    raise RuntimeError("Missing NATIVE_LAND_KEY in GitHub Secrets.")

nl_geojson_path = f"{RAW_DIR}/native_land_territories.geojson"
if not os.path.exists(nl_geojson_path):
    nl_url = f"https://native-land.ca/api/polygons/geojson/territories?key={nl_key}"
    resp = requests.get(nl_url, timeout=180)
    resp.raise_for_status()
    with open(nl_geojson_path, "wb") as f:
        f.write(resp.content)

indigenous = gpd.read_file(nl_geojson_path).to_crs(CRS)
name_col = "Name" if "Name" in indigenous.columns else indigenous.columns[0]
indigenous = clean_geom(
    gpd.clip(indigenous[[name_col, "geometry"]].rename(columns={name_col: "Nation"}), us_can_land),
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
    ov_gdf = gpd.read_file(ov_path).to_crs(CRS)
    ov_col = "Nation" if "Nation" in ov_gdf.columns else ("Name" if "Name" in ov_gdf.columns else ov_gdf.columns[0])
    ov_gdf = ov_gdf.rename(columns={ov_col: "Nation"})
    if "mode" not in ov_gdf.columns:
        ov_gdf["mode"] = "union"
    ov_gdf = clean_geom(ov_gdf[["Nation", "mode", "geometry"]], tol=1000.0)
    replace_names = ov_gdf[ov_gdf["mode"] == "replace"]["Nation"].unique()
    if len(replace_names) > 0:
        indigenous = indigenous[~indigenous["Nation"].isin(replace_names)]
    indigenous = pd.concat([indigenous, ov_gdf[["Nation", "geometry"]]], ignore_index=True)

indigenous = clean_geom(indigenous.dissolve(by="Nation").reset_index(), tol=1200.0)

left_ind = indigenous.rename(columns={"Nation": "Nation_A"})
right_ind = indigenous.rename(columns={"Nation": "Nation_B"})
overlaps = clean_geom(gpd.overlay(left_ind, right_ind, how="intersection"), tol=1000.0)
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
states = gpd.read_file(f"zip://{states_zip}").to_crs(CRS)
counties = gpd.read_file(f"zip://{counties_zip}").to_crs(CRS)

na_state_raw = clean_geom(
    states[states["STATEFP"].isin(["22", "28", "01", "13", "45"])].dissolve(),
    tol=1200.0,
)
state_ov = f"{OVERRIDE_DIR}/new_afrika_state_claim.geojson"
if os.path.exists(state_ov):
    na_state_raw = clean_geom(gpd.read_file(state_ov).to_crs(CRS).dissolve(), tol=1200.0)

bb_ov = f"{OVERRIDE_DIR}/new_afrika_black_belt.geojson"
if os.path.exists(bb_ov):
    na_bb_raw = clean_geom(gpd.read_file(bb_ov).to_crs(CRS).dissolve(), tol=1200.0)
else:
    bb_states = ["51", "37", "45", "13", "01", "28", "22", "05"]
    c_4326 = counties[counties["STATEFP"].isin(bb_states)].to_crs("EPSG:4326")
    cx, cy = c_4326.geometry.centroid.x, c_4326.geometry.centroid.y
    na_bb_raw = clean_geom(
        c_4326[(cy < 37.0) & (cy > 30.2) & (cx > -92.2) & (cx < -76.5)].to_crs(CRS).dissolve(),
        tol=1200.0,
    )

indig_union = clean_geom(indigenous.dissolve(), tol=1200.0)

indig_in_na_state = clean_geom(
    gpd.overlay(indigenous, na_state_raw[["geometry"]], how="intersection"),
    tol=1000.0,
)
na_state_final = clean_geom(
    gpd.overlay(na_state_raw[["geometry"]], indig_union[["geometry"]], how="difference"),
    tol=1200.0,
)

indig_in_na_bb = clean_geom(
    gpd.overlay(indigenous, na_bb_raw[["geometry"]], how="intersection"),
    tol=1000.0,
)
a_bb_final = clean_geom(
    gpd.overlay(na_bb_raw[["geometry"]], indig_union[["geometry"]], how="difference"),
    tol=1200.0,
)

indig_in_na_state.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_in_na_state.geojson", driver="GeoJSON")
a_state_final = na_state_final
na_state_final.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/new_afrika_state_final.geojson", driver="GeoJSON")
indig_in_na_bb.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/indigenous_in_na_bb.geojson", driver="GeoJSON")
a_bb_final.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/new_afrika_black_belt_final.geojson", driver="GeoJSON")

# 5. Snap residual bioregions to unclaimed land only
mask_state = gpd.overlay(indig_union[["geometry"]], na_state_final[["geometry"]], how="union").dissolve()
residual_state = clean_geom(
    gpd.overlay(bioregions, clean_geom(mask_state, tol=1200.0)[["geometry"]], how="difference"),
    tol=1200.0,
)
residual_state.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/residual_bioregions.geojson", driver="GeoJSON")

mask_bb = gpd.overlay(indig_union[["geometry"]], a_bb_final[["geometry"]], how="union").dissolve()
residual_bb = clean_geom(
    gpd.overlay(bioregions, clean_geom(mask_bb, tol=1200.0)[["geometry"]], how="difference"),
    tol=1200.0,
)
residual_bb.to_crs("EPSG:4326").to_file(f"{OUT_DIR}/residual_bioregions_bb_variant.geojson", driver="GeoJSON")

print("Build complete! Outputs written to data/output/.")

