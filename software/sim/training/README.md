# Walking-policy training (mjlab)

The policies in `software/control/policy/` were trained with [mjlab](https://github.com/mujocolab/mjlab)
(MuJoCo + PPO). This folder holds everything added to mjlab for the dog, so training can
be repeated or continued on any machine.

## Contents

- `mjlab/`: files to copy into an mjlab checkout, at the same paths:
  - `src/mjlab/asset_zoo/robots/rs_dog/`: the dog model (`rs_dog.xml` + meshes, same as
    `software/sim/models/rs_dog/`) and `rs_dog_constants.py` (RS00 motor model, full-build masses
    and solid part shapes: tray, CAN-hub case, second battery, servo mount).
  - `src/mjlab/asset_zoo/robots/single_actuator/`, `single_leg/`: the measured RS00 model
    the dog uses, and the single-motor / single-leg steps that came before it.
  - `src/mjlab/tasks/velocity/config/rs_dog/`: the walking tasks and reward recipes
    (`Mjlab-Velocity-Flat-RsDog-FullBuild-Go2Recipe` = round 19).
  - `src/mjlab/tasks/single_actuator/`, `single_leg/`, `single_motor/`: earlier tasks.
  - `scripts/tools/`: build the model from the CAD STL, export to ONNX
    (`export_rs_dog.py`), evaluate (`eval_rs_dog.py`), drive in sim (`drive_rs_dog_sim.py`),
    joint viewer, single-motor/leg tools.
- `mjlab_velocity_command.patch`: a 2-line fix to mjlab's command GUI (an axis with a
  fixed zero range crashed the viewer).
- `checkpoints/round19_go2_recipe/`: round 19's final training checkpoint
  (`model_2999.pt`) and its exact settings (`params/env.yaml`, `params/agent.yaml`).

## Setup

Made on mjlab commit `8ee51fbcf` (version 1.6.0); newer versions may need small changes.

```bash
git clone https://github.com/mujocolab/mjlab && cd mjlab
git checkout 8ee51fbcf
cp -r <Rubicon>/sim/training/mjlab/. .
git apply <Rubicon>/sim/training/mjlab_velocity_command.patch
```

Run everything with `uv run` from the mjlab folder.

## Train

Always use 4096 parallel robots; with mjlab's default (1) the policies come out frozen.

```bash
uv run train Mjlab-Velocity-Flat-RsDog-FullBuild-Go2Recipe \
  --env.scene.num-envs 4096 --agent.max-iterations 3000 --agent.run-name my_run
```

Continue from round 19 (e.g. a fine-tune):

```bash
mkdir -p logs/rsl_rl/rs_dog_velocity/round19
cp <Rubicon>/sim/training/checkpoints/round19_go2_recipe/model_2999.pt \
   logs/rsl_rl/rs_dog_velocity/round19/
uv run train Mjlab-Velocity-Flat-RsDog-FullBuild-Go2Recipe --env.scene.num-envs 4096 \
  --agent.resume True --agent.load-run round19 --agent.load-checkpoint model_2999.pt
```

## Export for the robot

```bash
uv run python scripts/tools/export_rs_dog.py --task <task> --checkpoint <run>/model_X.pt
```

This writes `rs_dog_policy.onnx` + `rs_dog_policy.json` (observation/action contract, gains,
torque cap) next to the checkpoint; copy both to `software/control/policy/<name>/`.
