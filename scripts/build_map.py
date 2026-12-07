"""
build_map.py

Produces the same output files as the original build_map.py:

  data/output/base_bioregions_unclipped.geojson
  data/output/indigenous_nations.geojson
  data/output/indigenous_overlaps.geojson
  data/output/indigenous_in_na_state.geojson
  data/output/new_afrika_state_final.geojson
  data/output/indigenous_in_na_bb.geojson
  data/output/new_afrika_black_belt_final.geojson
  data/output/residual_bioregions.geojson
  data/output/residual_bioregions_bb_variant.geojson

Claim rules and residual bioregion rules are the weighted county model and the
McCloskey watershed-crest ruleset. All outputs are EPSG:4326 GeoJSON.

Required environment: NATIVE_LAND_KEY (GitHub Actions secret).
"""

import csv
import glob
import os
import urllib.request
from collections import defaultdict, deque

import geopandas as gpd
import pandas as pd
import requests
import shapely

# ============================================================
# Config
# ============================================================
RAW_DIR = "data/raw"
OVERRIDE_DIR = "data/raw/overrides"
OUT_DIR = "data/output"
for _d in (RAW_DIR, OVERRIDE_DIR, OUT_DIR):
    os.makedirs(_d, exist_ok=True)

CRS = "EPSG:5070"
WGS84 = "EPSG:4326"

GB_URL = "https://www.geoboundaries.org/api/current/gbOpen/{iso3}/{adm}/"
COUNTY_URL = "https://www2.census.gov/geo/tiger/TIGER2025/COUNTY/tl_2025_us_county.zip"
STATE_URL = "https://www2.census.gov/geo/tiger/TIGER2025/STATE/tl_2025_us_state.zip"
AIANNH_URL = "https://www2.census.gov/geo/tiger/TIGER2025/AIANNH/tl_2025_us_aiannh.zip"
UAC_URL = "https://www2.census.gov/geo/tiger/TIGER2025/UAC/tl_2025_us_uac20.zip"  # verify path
WBD_URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Hydrography/WBD/National/GDB/WBD_National_GDB.zip"
ECO_URLS = [
    "https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/cec_na/na_cec_eco_l2.zip",
    "https://gaftp.epa.gov/EPADataCommons/ORD/Ecoregions/cec_na/na_cec_eco_l2.zip",
]

# Optional inputs. Absent files simply disable the related rule.
FED_LAND_PATH = f"{RAW_DIR}/pad_us_federal.geojson"             # PAD-US federal fee lands
POP_CSV = f"{RAW_DIR}/county_population.csv"                    # GEOID,population
ACTIVE_CSV = f"{OVERRIDE_DIR}/active_claims.csv"                # Nation,GEOID
FLAGS_CSV = f"{OVERRIDE_DIR}/county_flags.csv"                  # GEOID,industrial,minority_majority
XWALK_CSV = f"{OVERRIDE_DIR}/nation_reservation_crosswalk.csv"  # Nation,ReservationName
OCEAN_OVERRIDE = f"{OVERRIDE_DIR}/huc4_ocean_override.csv"      # huc4,ocean
BIOREGION_CUSTOM = f"{OVERRIDE_DIR}/bioregions_custom.geojson"
NA_STATE_OVERRIDE = f"{OVERRIDE_DIR}/new_afrika_state_claim.geojson"
NA_BB_OVERRIDE = f"{OVERRIDE_DIR}/new_afrika_black_belt.geojson"
RESERVED_OVERRIDES = {"new_afrika_state_claim", "new_afrika_black_belt", "bioregions_custom"}

# Claim model
CLAIM_THRESHOLD = 3.0
DENSITY_SETTLER = 100.0  # people per km^2
W = {
    "own_reservation": 4.0,
    "core_historical": 3.0,          # non-displaced: land on historical territory
    "core_displaced_3x": 3.0,        # displaced: original core, capped at 3x reservation area
    "core_adjacent_displaced": 3.0,  # displaced: immediately surrounding the core
    "fed_adjacent_1_5": 3.0,         # federal county, 1-5 rings from living space
    "private_adjacent_1_3": 1.5,     # private county, 1-3 rings from living space
    "actively_claimed": 2.5,
    "far_from_living": -2.0,         # non-core county more than 5 rings from living space
    "settler_dense": -2.0,
    "major_urban": -2.5,             # urbanized area (UATYPE == U) unless minority_majority
    "industrial": -1.5,
}
NA_SCORES = {"state_claim": 3.0, "black_belt": 4.0}
NA_STATES = ["22", "28", "01", "13", "45"]
BB_STATES = ["51", "37", "45", "13", "01", "28", "22", "05"]

# Bioregion model (McCloskey watershed-crest ruleset)
MIN_UNCLAIMED_SHARE = 0.5
MIN_AREA_KM2 = 300_000
MAX_AREA_KM2 = 600_000
HUC2_OCEAN = {
    "01": "Atlantic", "02": "Atlantic", "03": "Atlantic", "21": "Atlantic",
    "04": "Great Lakes",
    "05": "Gulf of Mexico", "06": "Gulf of Mexico", "07": "Gulf of Mexico",
    "08": "Gulf of Mexico", "10": "Gulf of Mexico", "11": "Gulf of Mexico",
    "12": "Gulf of Mexico", "13": "Gulf of Mexico",
    "09": "Hudson Bay",
    "14": "Pacific", "15": "Pacific", "17": "Pacific", "18": "Pacific", "20": "Pacific",
    "16": "Endorheic (Great Basin)",
}


# ============================================================
# Helpers
# ============================================================
def download_file(url: str, dest_path: str) -> str:
    """Download to a temp file so an interrupted download is never cached as complete."""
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


def clean_geom(gdf, tol: float = 0.0):
    """Drop unusable geometries and repair topology before any spatial operation."""
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(gdf.copy() if gdf is not None else {}, geometry="geometry",
                                crs=getattr(gdf, "crs", None))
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
        try:
            geom = shapely.make_valid(geom.buffer(0))
        except Exception:
            geom = geom.buffer(0)
        return geom

    gdf[gdf.geometry.name] = gdf.geometry.map(repair)
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()


def safe_overlay(left, right, how: str):
    """Overlay only after repairing both inputs; retry with a second repair."""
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


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def optional_zip(url, name):
    try:
        p = download_file(url, f"{RAW_DIR}/{name}")
        return clean_geom(gpd.read_file(f"zip://{p}").to_crs(CRS))
    except Exception as exc:
        print(f"[optional] {name} skipped: {exc}")
        return None


def write_geojson(gdf, name):
    gdf.to_crs(WGS84).to_file(f"{OUT_DIR}/{name}", driver="GeoJSON")
    print(f"wrote {OUT_DIR}/{name} ({len(gdf)} features)")


def norm(s):
    s = str(s).lower()
    for w in ["reservation", "nation", "tribe", "tribal", "indian", "pueblo", "community", "band"]:
        s = s.replace(w, " ")
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def ring_map(seeds, adj, max_ring):
    """County-ring distance from a seed set (0 = seed, 1 = touching, ...)."""
    dist = {g: 0 for g in seeds}
    q = deque(seeds)
    while q:
        g = q.popleft()
        if dist[g] >= max_ring:
            continue
        for n in adj.get(g, ()):
            if n not in dist:
                dist[n] = dist[g] + 1
                q.append(n)
    return dist


def adjacency(gdf, id_col, buf=500):
    """Touch/overlap graph. The buffer tolerates small edge gaps in source data."""
    probe = gdf[[id_col, "geometry"]].copy()
    probe["geometry"] = probe.geometry.buffer(buf)
    pairs = gpd.sjoin(probe, gdf[[id_col, "geometry"]], predicate="intersects")
    adj = defaultdict(set)
    for a, b in zip(pairs[f"{id_col}_left"], pairs[f"{id_col}_right"]):
        if a != b:
            adj[a].add(b)
    return adj


def empty_gdf(columns):
    return gpd.GeoDataFrame({c: [] for c in columns}, geometry="geometry", crs=CRS)


# ============================================================
# 1. Land mask and base bioregions (original steps 0-2)
# ============================================================
def fetch_geoboundaries(iso3, adm, out_path):
    if not os.path.exists(out_path):
        r = requests.get(GB_URL.format(iso3=iso3, adm=adm), timeout=60)
        r.raise_for_status()
        gj_url = r.json().get("gjDownloadURL")
        if not gj_url:
            raise RuntimeError(f"No gjDownloadURL returned for {iso3} {adm}")
        download_file(gj_url, out_path)
    return clean_geom(gpd.read_file(out_path).to_crs(CRS))


usa_adm0 = fetch_geoboundaries("USA", "ADM0", f"{RAW_DIR}/geoboundaries_USA_ADM0.geojson")
can_adm0 = fetch_geoboundaries("CAN", "ADM0", f"{RAW_DIR}/geoboundaries_CAN_ADM0.geojson")
land_parts = clean_geom(gpd.GeoDataFrame(
    pd.concat([usa_adm0[["geometry"]], can_adm0[["geometry"]]], ignore_index=True), crs=CRS))
us_can_land = clean_geom(land_parts.dissolve(), tol=1200.0)

bioregions = None
eco_zip_path = f"{RAW_DIR}/na_cec_eco_l2.zip"
for eco_url in ECO_URLS:
    try:
        download_file(eco_url, eco_zip_path)
        eco_gdf = clean_geom(gpd.read_file(f"zip://{eco_zip_path}").to_crs(CRS))
        eco_gdf = safe_overlay(eco_gdf, us_can_land, how="intersection")
        if "NA_L2NAME" not in eco_gdf.columns:
            raise KeyError("EPA/CEC data is missing the NA_L2NAME field")
        eco_gdf = clean_geom(
            eco_gdf.dissolve(by="NA_L2NAME").reset_index()[["NA_L2NAME", "geometry"]])
        eco_gdf = eco_gdf.rename(columns={"NA_L2NAME": "BIOREGION"})
        bioregions = clean_geom(eco_gdf, tol=1500.0)
        break
    except Exception as exc:
        print(f"Ecoregion download/processing attempt failed ({eco_url}): {exc}")
        if os.path.exists(eco_zip_path):
            os.remove(eco_zip_path)

if bioregions is None:
    usa_adm1 = fetch_geoboundaries("USA", "ADM1", f"{RAW_DIR}/geoboundaries_USA_ADM1.geojson")
    can_adm1 = fetch_geoboundaries("CAN", "ADM1", f"{RAW_DIR}/geoboundaries_CAN_ADM1.geojson")
    usa_name = "shapeName" if "shapeName" in usa_adm1.columns else next(
        (c for c in usa_adm1.columns if c != usa_adm1.geometry.name), None)
    can_name = "shapeName" if "shapeName" in can_adm1.columns else next(
        (c for c in can_adm1.columns if c != can_adm1.geometry.name), None)
    if not usa_name or not can_name:
        raise RuntimeError("Could not find administrative-region names in geoBoundaries data")
    adm1_all = pd.concat([
        usa_adm1[[usa_name, "geometry"]].rename(columns={usa_name: "BIOREGION"}),
        can_adm1[[can_name, "geometry"]].rename(columns={can_name: "BIOREGION"}),
    ], ignore_index=True)
    adm1_all = clean_geom(gpd.GeoDataFrame(adm1_all, crs=CRS))
    adm1_all = safe_overlay(adm1_all, us_can_land, how="intersection")
    bioregions = clean_geom(clean_geom(adm1_all).dissolve(by="BIOREGION").reset_index(), tol=1500.0)

if os.path.exists(BIOREGION_CUSTOM):
    cb = clean_geom(gpd.read_file(BIOREGION_CUSTOM).to_crs(CRS))
    cb_col = "BIOREGION" if "BIOREGION" in cb.columns else (
        "Name" if "Name" in cb.columns else next((c for c in cb.columns if c != cb.geometry.name), None))
    if not cb_col:
        raise RuntimeError(f"No bioregion name column found in {BIOREGION_CUSTOM}")
    bioregions = clean_geom(cb[[cb_col, "geometry"]].rename(columns={cb_col: "BIOREGION"}), tol=1500.0)

write_geojson(bioregions, "base_bioregions_unclipped.geojson")


# ============================================================
# 2. Indigenous territories (original step 3, fetch and clipping only)
# ============================================================
def load_indigenous():
    nl_key = os.environ.get("NATIVE_LAND_KEY", "").strip()
    if not nl_key:
        raise RuntimeError(
            "Missing NATIVE_LAND_KEY in GitHub Secrets. Add the key as a repository Actions secret.")

    path = f"{RAW_DIR}/native_land_territories.geojson"
    if not os.path.exists(path):
        r = requests.get(
            f"https://native-land.ca/api/polygons/geojson/territories?key={nl_key}", timeout=180)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)

    ind = clean_geom(gpd.read_file(path).to_crs(CRS))
    name_col = "Name" if "Name" in ind.columns else next(
        (c for c in ind.columns if c != ind.geometry.name), None)
    if not name_col:
        raise RuntimeError("Native Land data has no territory name field")
    ind = clean_geom(safe_overlay(
        ind[[name_col, "geometry"]].rename(columns={name_col: "Nation"}),
        us_can_land, how="intersection"), tol=1200.0)

    for ov_path in sorted(glob.glob(f"{OVERRIDE_DIR}/*.geojson")):
        stem = os.path.splitext(os.path.basename(ov_path))[0]
        if stem in RESERVED_OVERRIDES:
            continue
        ov = clean_geom(gpd.read_file(ov_path).to_crs(CRS))
        col = "Nation" if "Nation" in ov.columns else (
            "Name" if "Name" in ov.columns else next((c for c in ov.columns if c != ov.geometry.name), None))
        if not col:
            raise RuntimeError(f"No Nation/Name field in override {ov_path}")
        ov = ov.rename(columns={col: "Nation"})
        if "mode" not in ov.columns:
            ov["mode"] = "union"
        ov["mode"] = ov["mode"].fillna("union").astype(str).str.lower()
        unknown = sorted(set(ov["mode"]) - {"union", "replace"})
        if unknown:
            raise ValueError(f"Unsupported mode(s) in {ov_path}: {', '.join(unknown)}")
        ov = clean_geom(ov[["Nation", "mode", "geometry"]], tol=1000.0)
        replace_names = ov.loc[ov["mode"] == "replace", "Nation"].dropna().unique()
        if len(replace_names):
            ind = ind[~ind["Nation"].isin(replace_names)]
        ind = gpd.GeoDataFrame(pd.concat([ind, ov[["Nation", "geometry"]]], ignore_index=True),
                               geometry="geometry", crs=CRS)

    ind = clean_geom(clean_geom(ind).dissolve(by="Nation").reset_index(), tol=1200.0)
    return ind[["Nation", "geometry"]]


indigenous = load_indigenous()
write_geojson(indigenous, "indigenous_nations.geojson")


# ============================================================
# 3. County-level claim model
# ============================================================
county_zip = download_file(COUNTY_URL, f"{RAW_DIR}/tl_2025_us_county.zip")
counties = clean_geom(gpd.read_file(f"zip://{county_zip}").to_crs(CRS))
counties = counties[["GEOID", "STATEFP", "geometry"]].reset_index(drop=True)
counties["area"] = counties.geometry.area
cty_idx = counties.set_index("GEOID")
area_of = cty_idx["area"].to_dict()
rep = counties.geometry.representative_point()
cent_by_geoid = dict(zip(counties["GEOID"], rep))
county_adj = adjacency(counties, "GEOID")


def counties_within(geom):
    if geom is None or geom.is_empty:
        return set()
    hits = set(counties.loc[rep.within(geom).values, "GEOID"])
    if not hits:
        hits = set(counties.loc[counties.intersects(geom).values, "GEOID"])
    return hits


def union_of(geoids):
    if not geoids:
        return shapely.GeometryCollection()
    return shapely.union_all(list(cty_idx.loc[sorted(geoids), "geometry"]))


def federal_set():
    if not os.path.exists(FED_LAND_PATH):
        print("[optional] no PAD-US layer; federal-adjacency rule disabled")
        return set()
    fed = clean_geom(gpd.read_file(FED_LAND_PATH).to_crs(CRS))
    if fed.empty:
        return set()
    fed_u = clean_geom(fed[["geometry"]].dissolve().reset_index(drop=True))
    ov = safe_overlay(counties[["GEOID", "geometry"]], fed_u, how="intersection")
    ov["a"] = ov.geometry.area
    share = ov.groupby("GEOID")["a"].sum() / cty_idx["area"]
    return set(share[share >= 0.25].index)


fed_set = federal_set()

uac = optional_zip(UAC_URL, "tl_2025_us_uac20.zip")
urban = set()
if uac is not None and "UATYPE" in uac.columns:
    big = clean_geom(uac[uac["UATYPE"] == "U"][["geometry"]].dissolve().reset_index(drop=True))
    if not big.empty:
        urban = set(counties.loc[rep.within(big.geometry.iloc[0]).values, "GEOID"])

flags = read_rows(FLAGS_CSV)
industrial = {r["GEOID"] for r in flags if r.get("industrial") == "1"}
minority = {r["GEOID"] for r in flags if r.get("minority_majority") == "1"}
pop = {r["GEOID"]: float(r["population"]) for r in read_rows(POP_CSV) if r.get("population")}
settler = {g for g, p in pop.items() if g in area_of and p / (area_of[g] / 1e6) > DENSITY_SETTLER}

active = defaultdict(set)
for r in read_rows(ACTIVE_CSV):
    active[r["Nation"]].add(r["GEOID"])
xwalk = {r["Nation"]: r["ReservationName"] for r in read_rows(XWALK_CSV)}

aian = optional_zip(AIANNH_URL, "tl_2025_us_aiannh.zip")
aian_by_norm = defaultdict(list)
if aian is not None:
    for nm, geom in zip(aian["NAME"], aian.geometry):
        aian_by_norm[norm(nm)].append(geom)


def score_nation(nation, hist_geom):
    H = counties_within(hist_geom)

    res_key = xwalk.get(nation, nation)
    res_geoms = aian_by_norm.get(norm(res_key), [])
    if res_geoms:
        res_union = shapely.union_all(res_geoms)
        R = counties_within(res_union)
        res_area = res_union.area
    else:
        print(f"[warn] no reservation matched for {nation}; using historical land as living space")
        R = set(H)
        res_area = hist_geom.area

    displaced = len(R & H) / max(len(R), 1) < 0.5

    if displaced:
        hc = hist_geom.centroid
        core, acc = set(), 0.0
        for g in sorted(H, key=lambda g: cent_by_geoid[g].distance(hc)):
            if acc + area_of[g] > 3 * res_area:
                break
            core.add(g)
            acc += area_of[g]
    else:
        core = set(H)

    ring_res = ring_map(R, county_adj, 5)
    ring_core = ring_map(core, county_adj, 5)

    scores = {}
    for g in set(ring_res) | core:
        r = ring_res.get(g, 99)
        rc = ring_core.get(g, 99)
        s = 0.0
        if r == 0:
            s += W["own_reservation"]
        if g in core:
            s += W["core_displaced_3x"] if displaced else W["core_historical"]
        if displaced and rc == 1:
            s += W["core_adjacent_displaced"]
        if g in fed_set and 1 <= r <= 5:
            s += W["fed_adjacent_1_5"]
        elif g not in fed_set and 1 <= r <= 3:
            s += W["private_adjacent_1_3"]
        if g in active[nation]:
            s += W["actively_claimed"]
        if g not in core and r > 5:
            s += W["far_from_living"]
        if g in settler:
            s += W["settler_dense"]
        if g in urban and g not in minority:
            s += W["major_urban"]
        if g in industrial:
            s += W["industrial"]
        scores[g] = s

    return {g: s for g, s in scores.items() if s >= CLAIM_THRESHOLD}, displaced


def new_afrika_sets():
    if os.path.exists(NA_STATE_OVERRIDE):
        ov = clean_geom(gpd.read_file(NA_STATE_OVERRIDE).to_crs(CRS))
        state_set = counties_within(shapely.union_all(list(ov.geometry)))
    else:
        state_set = set(counties.loc[counties["STATEFP"].isin(NA_STATES), "GEOID"])

    if os.path.exists(NA_BB_OVERRIDE):
        ov = clean_geom(gpd.read_file(NA_BB_OVERRIDE).to_crs(CRS))
        bb_set = counties_within(shapely.union_all(list(ov.geometry)))
    else:
        sub = counties[counties["STATEFP"].isin(BB_STATES)]
        sub84 = sub.to_crs(WGS84)
        cx, cy = sub84.geometry.centroid.x.values, sub84.geometry.centroid.y.values
        mask = (cy < 37.0) & (cy > 30.2) & (cx > -92.2) & (cx < -76.5)
        bb_set = set(sub.loc[mask, "GEOID"])
    return state_set, bb_set


state_set, bb_set = new_afrika_sets()
na_scores = {}
for g in state_set | bb_set:
    s = 0.0
    if g in state_set:
        s = max(s, NA_SCORES["state_claim"])
    if g in bb_set:
        s = max(s, NA_SCORES["black_belt"])
    na_scores[g] = s

# Indigenous nation claims
nat = indigenous.dissolve(by="Nation").reset_index()[["Nation", "geometry"]]
results = {}
for nation, geom in zip(nat["Nation"], nat.geometry):
    claimed_counties, disp = score_nation(nation, geom)
    if claimed_counties:
        results[nation] = claimed_counties
    print(f"{nation}: displaced={disp}, claimed counties={len(claimed_counties)}")

# New Afrika competes under the same overlap rule
results["New Afrika"] = na_scores

claimants = defaultdict(set)
for name, gmap in results.items():
    for g in gmap:
        claimants[g].add(name)

by_claimants = defaultdict(list)
for g, names in claimants.items():
    by_claimants[tuple(sorted(names))].append(g)

claim_rows = []
for key, gids in by_claimants.items():
    is_cogov = len(key) > 1
    claim_rows.append({
        "Nation": "Co-governed: " + ", ".join(key) if is_cogov else key[0],
        "claimants": " | ".join(key),
        "geometry": union_of(gids),
    })

claims = clean_geom(gpd.GeoDataFrame(claim_rows, geometry="geometry", crs=CRS), tol=1000.0)
claims = safe_overlay(claims, us_can_land, how="intersection")  # keep claims on land


# ---------- overlaps file: co-governed zones ----------
overlaps = claims[claims["claimants"].str.contains(r"\|")].copy()
write_geojson(overlaps, "indigenous_overlaps.geojson")


# ---------- New Afrika final regions ----------
na_state_claimed = {g for g in results["New Afrika"] if g in state_set}
na_bb_claimed = {g for g in results["New Afrika"] if g in bb_set}

na_state_geom = union_of(state_set)
na_bb_geom = union_of(bb_set)

write_geojson(
    gpd.GeoDataFrame(geometry=[union_of(na_state_claimed)], crs=CRS),
    "new_afrika_state_final.geojson")
write_geojson(
    gpd.GeoDataFrame(geometry=[union_of(na_bb_claimed)], crs=CRS),
    "new_afrika_black_belt_final.geojson")


# ---------- Indigenous land inside New Afrika regions ----------
write_geojson(
    safe_overlay(indigenous, gpd.GeoDataFrame(geometry=[na_state_geom], crs=CRS), how="intersection"),
    "indigenous_in_na_state.geojson")
write_geojson(
    safe_overlay(indigenous, gpd.GeoDataFrame(geometry=[na_bb_geom], crs=CRS), how="intersection"),
    "indigenous_in_na_bb.geojson")


# ============================================================
# 4. Residual bioregions (McCloskey watershed-crest ruleset)
# ============================================================
wbd_zip = download_file(WBD_URL, f"{RAW_DIR}/WBD_National_GDB.zip")
wbd = clean_geom(gpd.read_file(f"zip://{wbd_zip}", layer="WBDHU4").to_crs(CRS))
wbd = wbd[["huc4", "name", "geometry"]].reset_index(drop=True)
wbd["huc2"] = wbd["huc4"].str[:2]
wbd["area"] = wbd.geometry.area / 1e6

ocean_ov = {r["huc4"]: r["ocean"] for r in read_rows(OCEAN_OVERRIDE)}
wbd["ocean"] = [ocean_ov.get(h, HUC2_OCEAN.get(h2, "Unknown"))
                for h, h2 in zip(wbd["huc4"], wbd["huc2"])]
if (wbd["ocean"] == "Unknown").any():
    print("[warn] some HUC-4s have no ocean assignment; add them to huc4_ocean_override.csv")


def build_residual(claimed_geoids):
    """Partition land not in claimed_geoids into bioregions. Returns (GeoDataFrame, audit rows)."""
    claimed = union_of(claimed_geoids)
    w = wbd.copy()
    w["unclaimed"] = [1 - g.intersection(claimed).area / g.area if g.area > 0 else 0.0
                      for g in w.geometry]
    atoms = w[w["unclaimed"] >= MIN_UNCLAIMED_SHARE].copy().reset_index(drop=True)
    if atoms.empty:
        print("[warn] no mostly-unclaimed HUC-4s; residual is empty")
        return empty_gdf(["BIOREGION"]), []

    adj = adjacency(atoms, "huc4")
    meta = atoms.set_index("huc4")

    # Tier 1: merge only within one terminal drainage.
    # Tier 2: prefer a neighbour from the same HUC-2 trunk.
    # Tier 3: otherwise the smallest legal neighbour. Stop at MAX_AREA_KM2.
    owner = {h: h for h in meta.index}
    groups = {h: {"members": {h}, "area": meta.loc[h, "area"], "ocean": meta.loc[h, "ocean"],
                  "huc2": {meta.loc[h, "huc2"]}} for h in meta.index}

    def neighbours(gid):
        nb = set()
        for m in groups[gid]["members"]:
            for n in adj.get(m, ()):
                if owner[n] != gid:
                    nb.add(owner[n])
        return nb

    while True:
        small = [g for g in groups if groups[g]["area"] < MIN_AREA_KM2]
        progressed = False
        for g in sorted(small, key=lambda g: groups[g]["area"]):
            cands = [n for n in neighbours(g)
                     if groups[n]["ocean"] == groups[g]["ocean"]
                     and groups[g]["area"] + groups[n]["area"] <= MAX_AREA_KM2]
            if not cands:
                continue
            n = min(cands, key=lambda n: (0 if groups[n]["huc2"] & groups[g]["huc2"] else 1,
                                          groups[n]["area"]))
            groups[g]["members"] |= groups[n]["members"]
            groups[g]["area"] += groups[n]["area"]
            groups[g]["huc2"] |= groups[n]["huc2"]
            for m in groups[n]["members"]:
                owner[m] = g
            del groups[n]
            progressed = True
            break
        if not progressed:
            break

    print(f"Residual bioregions: {len(groups)} (target 15-25)")

    labels, used = {}, defaultdict(int)
    for g in groups:
        biggest = max(groups[g]["members"], key=lambda m: meta.loc[m, "area"])
        base = f"{meta.loc[biggest, 'name']} bioregion"
        used[base] += 1
        labels[g] = base if used[base] == 1 else f"{base} #{used[base]}"

    atoms["group"] = atoms["huc4"].map(owner)
    atom_res = gpd.GeoDataFrame({"group": atoms["group"].values},
                                geometry=[g.difference(claimed) for g in atoms.geometry],
                                crs=CRS)

    # Zero-gap rule: unclaimed remnants of mostly-claimed HUC-4s go to the nearest bioregion.
    rem_src = w[w["unclaimed"] < MIN_UNCLAIMED_SHARE]
    rem = gpd.GeoDataFrame(geometry=[g.difference(claimed) for g in rem_src.geometry], crs=CRS)
    rem = rem[~rem.geometry.is_empty].explode(index_parts=False).reset_index(drop=True)
    if not rem.empty:
        rem = gpd.sjoin_nearest(rem, atom_res[["group", "geometry"]], how="left")
        rem = rem[~rem.index.duplicated(keep="first")].dropna(subset=["group"])
    else:
        rem = gpd.GeoDataFrame({"group": []}, geometry=[], crs=CRS)

    parts = defaultdict(list)
    for grp, geom in zip(atom_res["group"], atom_res.geometry):
        if not geom.is_empty:
            parts[grp].append(geom)
    for grp, geom in zip(rem["group"], rem.geometry):
        parts[grp].append(geom)

    rows, audit = [], []
    for g in groups:
        if not parts[g]:
            continue
        rows.append({"BIOREGION": labels[g], "geometry": shapely.union_all(parts[g])})
        audit.append({"BIOREGION": labels[g], "ocean": groups[g]["ocean"],
                      "members": "|".join(sorted(groups[g]["members"]))})

    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS) if rows else empty_gdf(["BIOREGION"])
    return clean_geom(out, tol=1200.0), audit


# Main residual: everything not claimed by Indigenous nations or New Afrika.
main_claimed = set(claimants.keys())
residual, residual_audit = build_residual(main_claimed)
write_geojson(residual, "residual_bioregions.geojson")

# BB variant: New Afrika counts only where it claims the Black Belt.
variant_claimed = {g for g, names in claimants.items()
                   if any(n != "New Afrika" for n in names)} | na_bb_claimed
residual_bb, _ = build_residual(variant_claimed)
write_geojson(residual_bb, "residual_bioregions_bb_variant.geojson")

print("Build complete. Nine output files written to data/output/.")
