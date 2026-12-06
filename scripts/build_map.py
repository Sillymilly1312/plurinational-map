import os
import geopandas as gpd

os.makedirs("data/output", exist_ok=True)
CRS = "EPSG:5070"  # Albers Equal Area Conic for North America

# 1. Load & standardize raw layers (replace with local data/raw/*.geojson or public URLs)
bioregions = gpd.read_file("data/raw/bioregions.geojson").to_crs(CRS)
indigenous = gpd.read_file("data/raw/indigenous_nations.geojson").to_crs(CRS)
na_state = gpd.read_file("data/raw/new_afrika_state_claim.geojson").to_crs(CRS)
na_blackbelt = gpd.read_file("data/raw/new_afrika_black_belt.geojson").to_crs(CRS)

for gdf in [bioregions, indigenous, na_state, na_blackbelt]:
    gdf["geometry"] = gdf["geometry"].simplify(1500, preserve_topology=True).buffer(0)

# 2. Detect conflicting/overlapping Indigenous claims
nation_col = "Name" if "Name" in indigenous.columns else indigenous.columns[0]
left = indigenous[[nation_col, "geometry"]].rename(columns={nation_col: "Nation_A"})
right = indigenous[[nation_col, "geometry"]].rename(columns={nation_col: "Nation_B"})
overlaps = gpd.overlay(left, right, how="intersection")
overlaps = overlaps[overlaps["Nation_A"] < overlaps["Nation_B"]]
overlaps.to_crs("EPSG:4326").to_file("data/output/indigenous_overlaps.geojson", driver="GeoJSON")

# 3. Cut Indigenous nations out of New Afrika (both files) & mark overlapping enclaves light green
indig_union = indigenous.dissolve()

indig_in_na_state = gpd.overlay(indigenous[[nation_col, "geometry"]], na_state, how="intersection")
indig_in_na_state.to_crs("EPSG:4326").to_file("data/output/indigenous_in_na_state.geojson", driver="GeoJSON")
na_state_final = gpd.overlay(na_state, indig_union, how="difference")
na_state_final.to_crs("EPSG:4326").to_file("data/output/new_afrika_state_final.geojson", driver="GeoJSON")

indig_in_na_bb = gpd.overlay(indigenous[[nation_col, "geometry"]], na_blackbelt, how="intersection")
indig_in_na_bb.to_crs("EPSG:4326").to_file("data/output/indigenous_in_na_bb.geojson", driver="GeoJSON")
na_bb_final = gpd.overlay(na_blackbelt, indig_union, how="difference")
na_bb_final.to_crs("EPSG:4326").to_file("data/output/new_afrika_black_belt_final.geojson", driver="GeoJSON")

# 4. Snap remaining bioregions to unclaimed territory only
sovereign_mask = gpd.overlay(indig_union, na_state.dissolve(), how="union").dissolve()
residual_bioregions = gpd.overlay(bioregions, sovereign_mask, how="difference")
residual_bioregions.to_crs("EPSG:4326").to_file("data/output/residual_bioregions.geojson", driver="GeoJSON")

indigenous[[nation_col, "geometry"]].to_crs("EPSG:4326").to_file("data/output/indigenous_nations.geojson", driver="
GeoJSON")
