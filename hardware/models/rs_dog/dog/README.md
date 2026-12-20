# dog/: older dog model

**Older version.** This is the first articulated dog model, from the requirements phase.
Use `../rs_dog.xml` (the model the walking policies are trained on) for anything current.

It is kept because it is the only model with the arm attached (`dog_with_arm.xml`), and it
will be the reference when a policy is trained with the arm.

How it differs from `rs_dog.xml`:
- Joint names `{FL,FR,BL,BR}_{abduct,hip,knee}` instead of Go1-style
  `{FL,FR,RL,RR}_{hip,thigh,calf}_joint`.
- Front = +Y (rs_dog: +X).
- 6.77 kg with estimated leg masses (rs_dog: 5.41 kg; the training code uses the measured 6.0 kg).
- 12 position actuators with estimated gains (rs_dog has none; mjlab adds the RS00 motor model).

Files:
- `build_dog.py` generates `dog.xml`, `dog_with_arm.xml` and `meshes/` from
  `hardware/Full_dog.stl`. Edit the script, not the XML. Restore the STL first with
  `git checkout 72e3c33 -- hardware/Full_dog.stl`.
- `view_dog_arm.py` opens `dog_with_arm.xml`.
