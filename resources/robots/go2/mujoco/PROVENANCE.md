# Go2 MuJoCo model provenance

Source: https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/unitree_go2

The visual meshes, scene and BSD 3-Clause license come from this public reference. The robot uses a named free joint `root`. Masses, local centers of mass, full inertia tensors, joint frames, angle and torque limits, and collision primitives follow [the Go2 training URDF](../urdf/go2.urdf). The head and feet are fixed bodies. Collision cylinders use capsules as in the Isaac Gym asset options.

Compiled mass: 15.019 kg. The 12 joints have zero passive damping, armature and friction loss. The controller supplies PD damping. Contact uses nominal friction 1 and three contact dimensions. PhysX and MuJoCo contact solvers differ. Terrain tiles are exported from the deterministic `TerrainAtlas` height field by `deploy/deploy_mujoco/export_go2_terrain.py`; independently exported scenes capture the robot snapshot at export time.
