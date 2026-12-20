# Hardware

Run every script from the repo root with the project venv, e.g.
`.venv/bin/python hardware/models/view_full_build.py`.

## models/ — simulation models (MuJoCo / URDF)
- `rs_dog/`: the dog model the walking policy is trained on (mjlab `rs_dog.xml`).
- `dog/`: articulated dog. `build_dog.py` generates `dog.xml`, `meshes/` and
  `../dog_with_arm.xml` from `hardware/Full_dog.stl` (edit the script, not the XML).
- `ro-arm/`: RoArm-M2-S model and URDF; `view.py` opens it.
- `dog_with_arm.xml`: dog + arm on the front plate; `view_dog_arm.py` opens it.
- `view_full_build.py`: the full 6.0 kg build parked on the stand, with physics.

## parts/ — 3D-printed parts
One folder per part. Where there is a `build_*.py`, edit it and rerun; don't edit the STL.
- `body_frame/`: `body-n.stl`, two end plates + two Ø25 mm tubes (reference).
- `canhub_case/`: snap-fit case for the CAN hub, base + lid.
- `torso_servo_mount/`: servo mount on the tubes.
- `undertray/`: zip-tie cable tray under the tubes for the CAN hub case.
- `oak_mount/`: OAK-D Lite camera mount; `.3mf` = Bambu Studio project.
- `stand/`: parking stand (2 towers + 2 floor bars).

## electronics/
- [Wiring and power](electronics/README.md)

## BOM.md
Parts list (to fill in).
