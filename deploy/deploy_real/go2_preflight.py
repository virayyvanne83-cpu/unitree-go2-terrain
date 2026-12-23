"""Go2 flat-v2 offline checks or read-only SDK2 telemetry. No motor commands."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "logs/go2_flat_v2/Dec15_10-39-42_flat_v2/exported/model_1500/policy_1.pt"
# Standard Go2 only. SDK2 example/go2/low_level/unitree_legged_const.py
SDK_JOINTS = [f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL")
              for joint in ("hip", "thigh", "calf")]
ACTOR_JOINTS = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                for joint in ("hip", "thigh", "calf")]
SDK_TO_ACTOR = [SDK_JOINTS.index(name) for name in ACTOR_JOINTS]


def read_state(msg):
    q = np.array([msg.motor_state[i].q for i in SDK_TO_ACTOR])
    dq = np.array([msg.motor_state[i].dq for i in SDK_TO_ACTOR])
    quat = np.asarray(msg.imu_state.quaternion, dtype=float)
    omega = np.asarray(msg.imu_state.gyroscope, dtype=float)
    if quat.shape != (4,) or omega.shape != (3,) or not np.isfinite(
            np.concatenate([q, dq, quat, omega])).all():
        raise ValueError("Invalid IMU or joint data")
    if abs(np.linalg.norm(quat) - 1.0) > 0.05:
        raise ValueError("Invalid IMU quaternion norm")
    return q, dq, quat, omega


def mode_name(code, result):
    if code != 0:
        raise ValueError(f"Control-mode query failed, SDK error {code}")
    if not isinstance(result, dict) or not isinstance(result.get("name"), str):
        raise ValueError(f"Unexpected control-mode response: {result!r}")
    return result["name"]


def check_mode(interface):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

    ChannelFactoryInitialize(0, interface)
    client = MotionSwitcherClient()
    client.SetTimeout(5.0)
    client.Init()
    try:
        name = mode_name(*client.CheckMode())
    except ValueError as exc:
        raise SystemExit(str(exc))
    if name:
        print(f"Motion mode active: {name!r}. Control is not released.")
        return 2
    print("Motion mode name is empty: released per the official Go2 example.")
    print("This query does not verify exclusive command ownership or policy readiness.")
    return 0


def listen(interface, seconds):
    # Import only the reader. Never release motion services or publish LowCmd.
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

    ChannelFactoryInitialize(0, interface)
    reader = ChannelSubscriber("rt/lowstate", LowState_)
    samples = []
    errors = []

    def receive(msg):
        try:
            samples.append((time.monotonic(), int(msg.tick), read_state(msg)))
        except Exception as exc:
            errors.append(str(exc))

    reader.Init(receive, 10)
    try:
        time.sleep(seconds)
    finally:
        reader.Close()
    if errors:
        raise SystemExit(f"{len(errors)} invalid samples. First error: {errors[0]}")
    if len(samples) < 2 or len({row[1] for row in samples}) < 2:
        raise SystemExit("No advancing rt/lowstate stream")
    gaps = np.diff([row[0] for row in samples])
    print(f"{len(samples)} samples, mean {1/gaps.mean():.1f} Hz, "
          f"max receive gap {1000*gaps.max():.1f} ms")
    q, dq, quat, omega = samples[-1][2]
    print("Last joint positions [rad], FL FR RL RR, hip/thigh/calf:")
    print(q.reshape(4, 3).round(4))
    print("Max absolute joint speed [rad/s]", abs(dq).max())
    print("IMU quaternion", quat, "gyro", omega)
    print("Telemetry only. Body linear velocity and motor control are unverified.")


def offline():
    import torch
    import yaml
    sys.path.insert(0, str(ROOT))
    from deploy.deploy_mujoco.deploy_go2 import DEFAULT_CONFIG, Go2Simulation, rotation

    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    if cfg["joint_names"] != ACTOR_JOINTS:
        raise ValueError("Unexpected actor joint order")
    torch.set_num_threads(1)
    sim = Go2Simulation(cfg, POLICY)
    if not np.isclose(sim.dt * sim.decimation, 0.02):
        raise ValueError("Unexpected policy period")
    print("Offline only:", POLICY)
    print("SDK indices in actor order:", SDK_TO_ACTOR)
    for command in ([0, 0, 0], [0.4, 0, 0], [-0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.6]):
        cmd = np.asarray(command, dtype=float)
        for masked in (False, True):
            sim.reset()
            # Test the effect of losing the first 3 inputs in simulation only.
            sim.com_velocity = (lambda: np.zeros(3)) if masked else (
                Go2Simulation.com_velocity.__get__(sim))
            peak = 0.0
            for i in range(round(6.0 / sim.dt)):
                sim.step(cmd)
                cos_tilt = rotation(sim.data.qpos[3:7])[2, 2]
                peak = max(peak, np.degrees(np.arccos(np.clip(cos_tilt, -1, 1))))
                if peak > 60 or sim.data.qpos[2] < 0.12:
                    break
            print(command, "zero velocity input" if masked else "sim velocity input",
                  f"{(i+1)*sim.dt:.2f} s, peak tilt {peak:.1f} deg")
            if not masked and (peak > 60 or sim.data.qpos[2] < 0.12):
                raise SystemExit("Baseline simulation failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--listen", metavar="INTERFACE",
                        help="Subscribe only to rt/lowstate instead of running offline")
    mode.add_argument("--check-mode", metavar="INTERFACE",
                      help="Query motion-control mode only; does not release control")
    parser.add_argument("--seconds", type=int, default=5, choices=range(1, 31))
    args = parser.parse_args()
    if args.check_mode:
        raise SystemExit(check_mode(args.check_mode))
    elif args.listen:
        listen(args.listen, args.seconds)
    else:
        offline()
