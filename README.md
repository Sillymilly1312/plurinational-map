# Plurinational Turtle Island Map Pipeline

Automated GeoJSON boolean clipping and GitHub Pages viewer for a post-settler continental plurinational mapping scenario covering the US and Canada.

## Layer Hierarchy
1. **Indigenous Nations & Conflicting Claims:** Restituted/expanded ancestral territories (including displaced nations), with overlapping claims isolated into `indigenous_overlaps.geojson`.
2. **New Afrika (State Claim & Black Belt Core):** Kept as separate layers (`new_afrika_state_claim.geojson` and `new_afrika_black_belt.geojson`), with overlapping Indigenous nations cut out and exported as light-green (`#90EE90`) autonomous regions.
3. **Residual Bioregions:** Watershed/ecoregion units clipped so they sit outside Indigenous and New Afrikan territories rather than cutting through them.
