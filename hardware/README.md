# Hardware

The physical build: printed parts and electronics. Simulation models are in
`software/sim/models/`, the arm model in `modules/ro-arm/`.

Run every script from the repo root with the project venv, e.g.
`.venv/bin/python hardware/parts/undertray/view_undertray.py`.

## parts/ — 3D-printed parts
One folder per part. Where there is a `build_*.py`, edit it and rerun; don't edit the STL.
- `body_frame/`: `body-n.stl`, two end plates + two Ø25 mm tubes (reference).
- `canhub_case/`: snap-fit case for the CAN hub, base + lid.
- `torso_servo_mount/`: servo mount on the tubes.
- `undertray/`: zip-tie cable tray under the tubes for the CAN hub case.
- `oak_mount/`: OAK-D Lite camera mount; `.3mf` = Bambu Studio project.
- `stand/`: parking stand (2 towers + 2 floor bars).
- `star_bar_cradle/`: holds a Ø37 mm bar on a servo star horn. `star_bar_clamp_base` + `_cap`:
  bolted clamp (4 × M4 x 20 + nuts) for the servo in `torso_servo_mount`, the bar slides past
  the star. `star_bar_cradle.stl`: open half-round cradle in line with the star, zip ties.
  (`star_hub_bar_enclosure.stl` = the earlier closed-tube Ø25 version the star comes from).

## electronics/
- [Wiring and power](electronics/README.md)

## BOM.md
Parts list (to fill in).
