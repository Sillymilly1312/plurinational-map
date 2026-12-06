# Plurinational Map Build Health

This workflow can be triggered manually if required.

## Validation

The build validates all geometries with `make_valid`, simplifies, and uses `.buffer(0)` before boolean operations.
