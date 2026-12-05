# CubeTumble

Procedural generator for kinetic sculptures where a cube rolls down chained catenary tracks.

See [ARCHITECTURE.md](ARCHITECTURE.md).

## Renders

![segment gallery](docs/renders/segment_gallery.png)
![feasibility](docs/renders/feasibility_map.png)
![valley pivots](docs/renders/valley_pivots.png)

### Three right turns, then drop off (M4)

`uv run python scripts/build_spiral.py` writes `out/spiral.stl` and these renders.

![spiral 3D](docs/renders/spiral_3d.png)
![spiral plan](docs/renders/spiral_plan.png)
![spiral elevation](docs/renders/spiral_elevation.png)
![corner debug](docs/renders/corner_debug.png)

### Friction test coupons

`uv run python scripts/build_coupons.py` writes `models/coupons/*.stl`; the print and filming protocol, with sim predictions, is in [docs/friction_test.md](docs/friction_test.md).

![coupons](docs/renders/coupons.png)
