"""Go2 MuJoCo sim2sim: hold WASD/arrows to move, E/Q to turn, release to stop.

Keyboard: [/] speed, Space stop, P pause, R reset, Esc exit.
Headless example: --headless --cmd 0.4 0 0 --duration 5 --fast

This is the same lightweight pattern as the g1/h1 configs: one MJCF, one YAML,
one policy file. Go2 needs its own script only because its 48-dim observation
(cartesian base velocity, no gait phase) differs from the humanoid 47-dim layout.
"""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import glfw
import mujoco
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).parent / "configs/go2.yaml"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, name):
    if not np.isfinite(value).all():
        raise FloatingPointError(f"Non-finite {name}")


def resolve(path):
    return Path(str(path).replace("{LEGGED_GYM_ROOT_DIR}", str(ROOT))).expanduser().resolve()


def rotation(quat_wxyz):
    matrix = np.empty((3, 3))
    mujoco.mju_quat2Mat(matrix.reshape(-1), quat_wxyz)
    return matrix


def rpy(matrix):
    return (math.atan2(matrix[2, 1], matrix[2, 2]),
            math.atan2(-matrix[2, 0], math.hypot(matrix[2, 1], matrix[2, 2])),
            math.atan2(matrix[1, 0], matrix[0, 0]))


class KeyboardState:
    """Window-local controls. GLFW repeat events must not re-trigger toggles."""
    codes = {getattr(glfw, "KEY_" + c): c.lower() for c in
             ("W", "A", "S", "D", "Q", "E", "P", "R", "UP", "LEFT", "DOWN", "RIGHT", "SPACE")}
    codes.update({glfw.KEY_ESCAPE: "esc", glfw.KEY_LEFT_BRACKET: "[",
                  glfw.KEY_RIGHT_BRACKET: "]", glfw.KEY_COMMA: ",", glfw.KEY_PERIOD: "."})

    def __init__(self):
        self.held = set()
        self.blocked = set()
        self.events = []

    def on_key(self, window, key, scancode, action, mods):
        code = self.codes.get(key)
        if code is None:
            return
        if action == glfw.PRESS:
            self.press(code)
        elif action == glfw.RELEASE:
            self.release(code)

    def on_focus(self, window, focused):
        if not focused:
            self.held.clear()
            self.blocked.clear()
            self.events.clear()

    def press(self, code):
        if code in self.held:
            return
        self.held.add(code)
        if code in ("esc", "space", "p", "r", "[", "]", ",", "."):
            self.events.append(code)

    def release(self, code):
        self.held.discard(code)
        self.blocked.discard(code)

    def snapshot(self):
        keys, events = self.held - self.blocked, self.events
        self.events = []
        if "space" in keys or "space" in events:
            # Forget held directions too: Space actually stops until a new press.
            self.blocked.update(self.held & {"w", "s", "a", "d", "e", "q", "up", "down", "left", "right"})
            keys = set()
        return keys, events


class Go2Window:
    """Render through MuJoCo with a single GLFW input handler for keyboard driving."""
    def __init__(self, sim, keyboard):
        self.sim = sim
        self.keyboard = keyboard
        self.window = self.context = None
        self.pan = np.zeros(3)

    def __enter__(self):
        if not glfw.init():
            raise RuntimeError("GLFW needs a desktop session. Use --headless with --cmd for batch runs.")
        try:
            self.window = glfw.create_window(1200, 760, "Go2 | MuJoCo", None, None)
            if not self.window:
                raise RuntimeError("Cannot create the Go2 OpenGL window")
            glfw.make_context_current(self.window)
            glfw.swap_interval(0)
            self.cam = mujoco.MjvCamera()
            self.opt = mujoco.MjvOption()
            self.scene = mujoco.MjvScene(self.sim.model, maxgeom=2000)
            self.context = mujoco.MjrContext(self.sim.model, mujoco.mjtFontScale.mjFONTSCALE_100)
            self.cursor = glfw.get_cursor_pos(self.window)
            glfw.set_key_callback(self.window, self.keyboard.on_key)
            glfw.set_window_focus_callback(self.window, self.keyboard.on_focus)
            glfw.set_cursor_pos_callback(self.window, self.on_drag)
            glfw.set_scroll_callback(self.window, self.on_scroll)
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.context is not None:
            self.context.free()
        if self.window:
            glfw.destroy_window(self.window)
        glfw.terminate()

    def __exit__(self, *args):
        self.close()

    def is_running(self):
        glfw.poll_events()
        return not glfw.window_should_close(self.window)

    def on_drag(self, window, x, y):
        last_x, last_y = self.cursor
        self.cursor = (x, y)
        shift = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT)
        mouse = mujoco.mjtMouse
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            action = mouse.mjMOUSE_ROTATE_H if shift else mouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT):
            action = mouse.mjMOUSE_MOVE_H if shift else mouse.mjMOUSE_MOVE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE):
            action = mouse.mjMOUSE_ZOOM
        else:
            return
        height = max(glfw.get_window_size(window)[1], 1)
        before = self.cam.lookat.copy()
        mujoco.mjv_moveCamera(self.sim.model, action, (x-last_x)/height, (y-last_y)/height, self.scene, self.cam)
        self.pan += self.cam.lookat - before

    def on_scroll(self, window, dx, dy):
        mujoco.mjv_moveCamera(self.sim.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, .05*dy, self.scene, self.cam)

    def sync(self):
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        self.cam.lookat[:] = self.sim.data.qpos[:3] + self.pan
        mujoco.mjv_updateScene(self.sim.model, self.sim.data, self.opt, None, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scene, self.context)
        glfw.swap_buffers(self.window)

    def update_hfield(self, field_id):
        mujoco.mjr_uploadHField(self.sim.model, self.context, field_id)


class MotionCommands:
    def __init__(self, cfg):
        self.base = np.array([cfg["cmd_base"][key] for key in ("vx", "vy", "yaw")])
        self.limits = np.array([cfg["cmd_range"][key] for key in ("vx", "vy", "yaw")])
        finite(self.limits, "command limits")
        require(self.limits.shape == (3, 2) and np.all(self.limits[:, 0] <= self.limits[:, 1]), "Invalid command ranges")
        self.scale = 1.0
        self.scale_step = cfg["cmd_scale_step"]
        self.scale_bounds = cfg["cmd_scale_range"]
        self.paused = False

    def clamp(self, command):
        command = np.asarray(command, dtype=float)
        require(command.shape == (3,), "Expected three motion commands")
        finite(command, "command")
        return np.clip(command, self.limits[:, 0], self.limits[:, 1])

    def update(self, keys, events):
        for event in events:
            if event in ("[", "]"):
                self.scale = float(np.clip(self.scale + (1 if event == "]" else -1) * self.scale_step,
                                           *self.scale_bounds))
            elif event == "p":
                self.paused = not self.paused
        direction = np.array([int(bool(keys & {"w", "up"})) - int(bool(keys & {"s", "down"})),
                              int(bool(keys & {"a", "left"})) - int(bool(keys & {"d", "right"})),
                              int("e" in keys) - int("q" in keys)])
        return self.clamp(direction * self.base * self.scale)


class Go2Simulation:
    def __init__(self, cfg, policy_path):
        self.cfg = cfg
        require(cfg["num_obs"] == 48 and cfg["num_actions"] == 12,
                "Only 48-observation/12-action Go2 policies are supported")
        self.dt = float(cfg["simulation_dt"])
        self.decimation = int(cfg["control_decimation"])
        require(math.isfinite(self.dt) and self.dt > 0 and self.decimation > 0, "Invalid simulation timing")
        self.model = mujoco.MjModel.from_xml_path(str(resolve(cfg["xml_path"])))
        self.model.opt.timestep = self.dt
        require((self.model.nq, self.model.nv, self.model.nu) == (19, 18, 12),
                "Expected a free-root 12-joint Go2 model")
        root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        require(root >= 0 and self.model.jnt_type[root] == mujoco.mjtJoint.mjJNT_FREE and
                self.model.jnt_qposadr[root] == 0 and self.model.jnt_dofadr[root] == 0,
                "Expected free joint 'root' at qpos/qvel offset 0")
        joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in cfg["joint_names"]]
        require(len(joint_ids) == 12 and len(set(joint_ids)) == 12 and min(joint_ids) >= 0,
                "Missing or duplicate Go2 joint names")
        require(all(self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in joint_ids),
                "Go2 leg joints must be hinges")
        self.qidx = self.model.jnt_qposadr[joint_ids].copy()
        self.vidx = self.model.jnt_dofadr[joint_ids].copy()
        actuators = []
        for joint in joint_ids:
            matches = np.flatnonzero((self.model.actuator_trnid[:, 0] == joint) &
                                      (self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
            require(len(matches) == 1, "Each Go2 joint needs exactly one joint motor")
            actuators.append(int(matches[0]))
        self.aidx = np.array(actuators)
        require(np.allclose(self.model.actuator_gear[self.aidx, 0], 1), "Expected unit motor gear ratios")
        for field in ("default_angles", "kps", "kds", "torque_limits"):
            value = np.asarray(cfg[field], dtype=float)
            require(value.shape == (12,), f"{field} must have 12 entries")
            finite(value, field)
            setattr(self, field, value)
        require(np.all(self.kps > 0) and np.all(self.kds >= 0) and np.all(self.torque_limits > 0),
                "Invalid PD gains or torque limits")
        self.action_scale = float(cfg["action_scale"])
        self.clip_actions = float(cfg["clip_actions"])
        self.clip_observations = float(cfg["clip_observations"])
        self.cmd_scale = np.asarray(cfg["cmd_scale"], dtype=float)
        require(self.cmd_scale.shape == (3,), "cmd_scale must have 3 entries")
        self.data = mujoco.MjData(self.model)
        mujoco.mj_setConst(self.model, self.data)
        self.base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'base')
        self.floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        if not cfg["self_collisions"]:
            # Keep robot<->ground, drop robot<->robot contacts (matches training).
            robot = (self.model.geom_bodyid != 0) & ((self.model.geom_contype | self.model.geom_conaffinity) != 0)
            ground = self.model.geom_bodyid == 0
            self.model.geom_contype[robot], self.model.geom_conaffinity[robot] = 1, 0
            self.model.geom_contype[ground], self.model.geom_conaffinity[ground] = 0, 1
        for field, scale_key in (("lin_vel_scale", "lin_vel_scale"), ("ang_vel_scale", "ang_vel_scale"),
                                 ("dof_pos_scale", "dof_pos_scale"), ("dof_vel_scale", "dof_vel_scale")):
            require(float(cfg[scale_key]) >= 0, f"Invalid {scale_key}")
        self.policy = torch.jit.load(str(policy_path), map_location="cpu").eval()
        with torch.inference_mode():
            probe = self.policy(torch.zeros(1, 48))
        require(isinstance(probe, torch.Tensor) and tuple(probe.shape) == (1, 12),
                "Policy must return a [1,12] action tensor for [1,48] observations")
        finite(probe.numpy(), "policy probe")
        self.policy_calls = 0
        self.command = np.zeros(3)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        # Optional spawn_xy lets a full-atlas scene start on any tile's fixed
        # spawn pad. It defaults to the origin used by single-tile scenes.
        spawn_xy = self.cfg.get("spawn_xy", [0.0, 0.0])
        self.data.qpos[:3] = [float(spawn_xy[0]), float(spawn_xy[1]),
                              self.cfg["init_height"]]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.data.qpos[self.qidx] = self.default_angles
        mujoco.mj_forward(self.model, self.data)
        self.action = np.zeros(12)
        self.target = self.default_angles.copy()
        self.control_steps = 0
        self.policy_steps = 0
        self.last_torque = np.zeros(12)

    def com_velocity(self):
        matrix = rotation(self.data.qpos[3:7])
        return matrix.T @ self.data.qvel[:3] + np.cross(self.data.qvel[3:6], self.model.body_ipos[self.base_id])

    def observe(self, command):
        matrix = rotation(self.data.qpos[3:7])
        obs = np.concatenate((self.com_velocity() * self.cfg["lin_vel_scale"],
                              self.data.qvel[3:6] * self.cfg["ang_vel_scale"],
                              -matrix[2],
                              command * self.cmd_scale,
                              (self.data.qpos[self.qidx] - self.default_angles) * self.cfg["dof_pos_scale"],
                              self.data.qvel[self.vidx] * self.cfg["dof_vel_scale"],
                              self.action)).astype(np.float32)
        finite(obs, "48-dimensional observation")
        return np.clip(obs, -self.clip_observations, self.clip_observations)

    def step(self, command):
        if self.control_steps % self.decimation == 0:
            self.policy_calls += 1
            observation = self.observe(command)
            with torch.inference_mode():
                raw = self.policy(torch.from_numpy(observation).unsqueeze(0)).numpy()
            require(raw.shape == (1, 12), "Policy returned an invalid action shape")
            finite(raw, "policy action")
            self.action = np.clip(raw[0], -self.clip_actions, self.clip_actions)
            self.target = self.default_angles + self.action * self.action_scale
        torque = self.kps * (self.target - self.data.qpos[self.qidx]) - self.kds * self.data.qvel[self.vidx]
        finite(torque, "PD torque")
        self.last_torque = np.clip(torque, -self.torque_limits, self.torque_limits)
        self.data.ctrl[self.aidx] = self.last_torque
        mujoco.mj_step(self.model, self.data)
        finite(self.data.qpos, "qpos")
        finite(self.data.qvel, "qvel")
        if any(warning.number for warning in self.data.warning):
            raise FloatingPointError("MuJoCo reported a simulation warning; inspect policy and dynamics")
        self.control_steps += 1
        if self.control_steps % self.decimation == 0:
            self.policy_steps += 1

    def physical_settings(self):
        return dict(mass_kg=float(self.model.body_mass.sum()), physics_dt=self.dt,
                    policy_period=self.dt * self.decimation, self_collisions=self.cfg["self_collisions"],
                    terrain=self.cfg.get('terrain'))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    scene.add_argument("--course", action="store_const", const="go2_terrain",
                       help="Use the compact practice course and newest exported go2_terrain policy")
    scene.add_argument("--course2", dest="course", action="store_const", const="go2_terrain2",
                       help="Use the L0-L15 course and the newest selected (else latest exported) terrain2 policy")
    scene.add_argument("--course3", dest="course", action="store_const", const="go2_terrain3",
                       help="Use the L0-L15 course and the newest selected (else latest exported) terrain3 policy")
    scene.add_argument("--course4", dest="course", action="store_const", const="go2_terrain4",
                       help="Use the L0-L23 course and the newest selected (else latest exported) terrain4 policy")
    parser.add_argument("--level", type=int, help="Initial level for --course (0-7), --course2/--course3 (0-15) or --course4 (0-23)")
    parser.add_argument("--policy", type=Path, help="Override go2.yaml's policy_path")
    parser.add_argument("--cmd", nargs=3, type=float, metavar=("VX", "VY", "YAW"), help="Fixed command; disables keyboard")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, help="Simulation seconds, excluding pauses")
    parser.add_argument("--fast", action="store_true", help="Run fixed-command simulation without wall-clock pacing")
    parser.add_argument("--report", type=Path, help="Write run summary JSON")
    args = parser.parse_args(argv)
    if args.level is not None and not args.course:
        parser.error("--level requires --course, --course2, --course3 or --course4")
    if (args.headless or args.fast) and args.cmd is None:
        parser.error('--headless/--fast requires --cmd VX VY YAW')
    return args


def run(args):
    cfg = yaml.safe_load(args.config.read_text())
    if args.course:
        from deploy.deploy_mujoco.export_go2_terrain import set_course_level
        from legged_gym.terrain_curriculum import TERRAIN_TASKS, TerrainAtlas
        atlas = TerrainAtlas(geometry=TERRAIN_TASKS[args.course])
        level = atlas.num_rows // 2 if args.level is None else args.level
        require(0 <= level < atlas.num_rows, f"{args.course} supports levels 0-{atlas.num_rows-1}")
        cfg.update(xml_path=ROOT / "resources/robots/go2/mujoco/course.xml",
                   terrain=True, simulation_duration=3600.0)
        if args.policy is None:
            exports = (ROOT / "logs" / args.course).glob("*/exported/model_*/policy_1.pt")
            selected = None
            if args.course in ("go2_terrain2", "go2_terrain3", "go2_terrain4"):
                candidates = [path for path in
                              (ROOT / "logs" / args.course).glob("*/exported/selected.pt")
                              if path.is_file()]
                selected = max(candidates, key=lambda path: path.stat().st_mtime_ns,
                               default=None)
            if selected is not None:
                cfg["policy_path"] = selected
            else:
                latest = max(exports, key=lambda path: path.stat().st_mtime_ns, default=None)
                if latest is None:
                    raise FileNotFoundError(
                        f"No exported {args.course} policy found. Pass --policy /path/to/policy_1.pt")
                cfg["policy_path"] = latest
    duration = args.duration if args.duration is not None else cfg["simulation_duration"]
    require(math.isfinite(duration) and duration > 0, "Duration must be finite and positive")
    policy_path = resolve(args.policy or cfg["policy_path"])
    if not policy_path.is_file():
        raise FileNotFoundError(
            f"Policy not found: {policy_path}. First run export_go2_policy.py --checkpoint /path/to/model_N.pt")
    torch.set_num_threads(1)
    sim = Go2Simulation(cfg, policy_path)
    if args.course:
        set_course_level(sim.model, atlas, level)
        sim.reset()
        print(f"[sim2sim] 地形等级 L{level}，逗号降级，句号升级，切换后回到起点", flush=True)
    motion = MotionCommands(cfg)
    command = motion.clamp(args.cmd if args.cmd is not None else [0, 0, 0])
    keyboard = KeyboardState() if args.cmd is None else None
    settings = sim.physical_settings()
    if args.course:
        settings["course_level"] = level
        settings["task"] = args.course
    print("[sim2sim] policy:", policy_path, flush=True)
    print("[sim2sim] physics:", json.dumps(settings), flush=True)
    target_steps = int(math.ceil(duration / sim.dt))
    count = 0
    changes, event_counts = [], {"speed": 0, "pause": 0, "reset": 0, "stop": 0, "quit": 0}
    stats = np.zeros(5)
    samples = 0
    min_height, max_torque_ratio = float(sim.data.qpos[2]), 0.0
    previous, reason = None, "duration"
    context = nullcontext(None)
    if keyboard is not None:
        context = Go2Window(sim, keyboard)
    elif not args.headless:
        from mujoco import viewer as mj_viewer
        context = mj_viewer.launch_passive(sim.model, sim.data)
    try:
        with context as viewer:
            if viewer is not None:
                with nullcontext() if keyboard is not None else viewer.lock():
                    camera = (5.0, 135, -30) if cfg.get('terrain') else (2.5, 135, -20)
                    if args.course:
                        camera = (4.5, 0, -32)
                    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = camera
            if keyboard is not None:
                print("[sim2sim] 键盘已就绪: WASD/方向键移动, E左转/Q右转, [/]调速, 空格停, P暂停, R重置, Esc退出", flush=True)
            while count < target_steps:
                start = time.monotonic()
                if viewer is not None and not viewer.is_running():
                    reason = "window_closed"
                    break
                if keyboard is not None:
                    keys, events = keyboard.snapshot()
                    command = motion.update(keys, events)
                    if events:
                        print(f"[sim2sim] controls={events} scale={motion.scale:.2f} paused={motion.paused}", flush=True)
                    for event, name in (("[", "speed"), ("]", "speed"), ("p", "pause"), ("r", "reset"),
                                        ("space", "stop"), ("esc", "quit")):
                        event_counts[name] += events.count(event)
                    if "r" in events:
                        sim.reset()
                    if args.course and ("," in events or "." in events):
                        new_level = min(atlas.num_rows - 1, max(0, level + events.count(".") - events.count(",")))
                        if new_level != level:
                            set_course_level(sim.model, atlas, new_level)
                            sim.reset()
                            for field_id in range(sim.model.nhfield):
                                viewer.update_hfield(field_id)
                            level = settings["course_level"] = new_level
                            print(f"[sim2sim] 地形等级 L{level}", flush=True)
                    if "esc" in events:
                        reason = "keyboard_exit"
                        break
                changed = previous is None or not np.array_equal(previous, command)
                if changed:
                    previous = command.copy()
                    if len(changes) < 1000:
                        changes.append(command.tolist())
                    print(f"[sim2sim] cmd={command.tolist()} scale={motion.scale:.2f} paused={motion.paused}", flush=True)
                if not motion.paused:
                    sim.step(command)
                    count += 1
                    min_height = min(min_height, float(sim.data.qpos[2]))
                    max_torque_ratio = max(max_torque_ratio,
                                           float(np.max(np.abs(sim.last_torque) / sim.torque_limits)))
                    if count % sim.decimation == 0:
                        matrix = rotation(sim.data.qpos[3:7])
                        velocity = sim.com_velocity()
                        tilt = math.degrees(math.acos(float(np.clip(matrix[2, 2], -1, 1))))
                        stats += [velocity[0], velocity[1], sim.data.qvel[5], sim.data.qpos[2], tilt]
                        samples += 1
                if viewer is not None and (motion.paused or count % sim.decimation == 0):
                    if keyboard is None:
                        with viewer.lock():
                            viewer.cam.lookat[:] = sim.data.qpos[:3]
                    viewer.sync()
                if motion.paused:
                    time.sleep(0.02)
                elif not args.fast:
                    time.sleep(max(0, sim.dt - (time.monotonic() - start)))
    except KeyboardInterrupt:
        reason = "interrupt"
    result = dict(status="completed", reason=reason, policy=str(policy_path), physics=settings,
                  physics_steps=count, policy_steps=sim.policy_calls, simulation_seconds=count * sim.dt,
                  finite_state=True, min_height=min_height, max_torque_ratio=max_torque_ratio,
                  mean_vx_vy_yaw_height_tilt=(stats / max(samples, 1)).tolist(),
                  command_changes=changes, keyboard_events=event_counts, speed_scale=motion.scale,
                  viewer=not args.headless)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("[sim2sim] RESULT " + json.dumps(result, allow_nan=False), flush=True)
    return result


if __name__ == "__main__":
    run(parse_args())
