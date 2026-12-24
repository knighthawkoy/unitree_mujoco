"""
Environment Loader for Unitree G1 Robot Simulator

Usage:
    sim                         List available environments
    sim kitchen                 Launch kitchen (interactive prompt)
    sim kitchen --list          List commands for kitchen
    sim kitchen grab_bottle     Launch kitchen and run a command
"""

import sys
import os
import time
import threading
import importlib.util
import numpy as np
import mujoco
import mujoco.viewer

ENV_DIR = os.path.dirname(os.path.abspath(__file__))
CMD_DIR = os.path.join(ENV_DIR, "commands")

ENVIRONMENTS = {
    "kitchen": {
        "file": "scene_kitchen.xml",
        "description": "Kitchen with counter, sink, fridge, table with bottle, mug, plate",
        "robot_info": "G1 with hands, facing the kitchen table",
        "robot": "g1_hand",
    },
    "tabletop": {
        "file": "scene_tabletop.xml",
        "description": "Table with bottle, soda can, box, ball, cup, and side table",
        "robot_info": "Robot faces the main work table",
        "robot": "g1",
    },
    "livingroom": {
        "file": "scene_livingroom.xml",
        "description": "Living room with couch, coffee table, TV, bookshelf",
        "robot_info": "Robot stands between couch and coffee table",
        "robot": "g1",
    },
    "piano": {
        "file": "scene_piano.xml",
        "description": "Upright piano with 2 octaves of keys (G1 with hands)",
        "robot_info": "G1 with dexterous hands, facing the piano keys",
        "robot": "g1_hand",
    },
}

# ============================================================
# G1 Standing PD Controller
# Keeps the robot balanced upright using joint-level PD control
# ============================================================

# 29 body joint names in canonical order (matches g1_29dof actuator layout)
BODY_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# Target joint positions for standing (indexed by BODY_JOINT_NAMES)
G1_STAND_QPOS = np.array([
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,   # left leg
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,   # right leg
    0.0, 0.0, 0.0,                    # waist
    0.0, 0.2, 0.0, 0.3, 0.0, 0.0, 0.0,   # left arm
    0.0, -0.2, 0.0, 0.3, 0.0, 0.0, 0.0,  # right arm
])

# PD gains per joint
G1_KP = np.array([
    400.0, 400.0, 400.0, 400.0, 400.0, 400.0,  # left leg
    400.0, 400.0, 400.0, 400.0, 400.0, 400.0,  # right leg
    200.0, 200.0, 200.0,                         # waist
    30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0,  # left arm
    30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0,  # right arm
])
G1_KD = G1_KP * 0.05

# Balance correction gains
ANKLE_PITCH_KP = 80.0
ANKLE_PITCH_KD = 5.0
ANKLE_ROLL_KP = 40.0
ANKLE_ROLL_KD = 3.0

NUM_BODY_JOINTS = 29
QPOS_JOINT_START = 7
QVEL_JOINT_START = 6
# Keep old name for backwards compat
NUM_ROBOT_JOINTS = NUM_BODY_JOINTS

# Live target that commands can modify (indexed by BODY_JOINT_NAMES)
g1_target_qpos = G1_STAND_QPOS.copy()
# Hand joint torques (commands set these directly)
g1_hand_ctrl = {}  # keyed by actuator name, e.g. "right_hand_thumb_0_joint": 1.0

# Cached mapping built once per model (actuator_name -> ctrl_index, qpos_index, qvel_index)
_ctrl_map = None


def _build_ctrl_map(model):
    """Build mapping from joint names to actuator/qpos/qvel indices."""
    global _ctrl_map
    _ctrl_map = {}
    for i in range(model.nu):
        act_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        jnt_id = model.actuator_trnid[i][0]
        qpos_adr = model.jnt_qposadr[jnt_id]
        dof_adr = model.jnt_dofadr[jnt_id]
        info = {
            "ctrl_idx": i,
            "qpos_idx": qpos_adr,
            "dof_idx": dof_adr,
            "ctrl_range": model.actuator_ctrlrange[i],
        }
        # Look motors up by actuator name and by joint name, so models that
        # name motors "left_knee" or "left_knee_joint" both work.
        _ctrl_map[act_name] = info
        jnt_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
        if jnt_name:
            _ctrl_map.setdefault(jnt_name, info)


def set_stand_pose(model, data):
    """Put each body joint at its standing angle, matched by joint name
    (works whether or not the model has hands between the arm joints)."""
    for i, jname in enumerate(BODY_JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = G1_STAND_QPOS[i]


def pd_control(model, data, target_qpos=None):
    """Apply PD standing control with ankle-based balance correction.
    Works with both g1_29dof and g1_hand models by mapping actuator names."""
    global _ctrl_map
    if _ctrl_map is None:
        _build_ctrl_map(model)

    if target_qpos is None:
        target_qpos = g1_target_qpos

    # Apply PD torques for each body joint via its actuator
    for i, jname in enumerate(BODY_JOINT_NAMES):
        if jname not in _ctrl_map:
            continue
        info = _ctrl_map[jname]
        q = data.qpos[info["qpos_idx"]]
        dq = data.qvel[info["dof_idx"]]
        torque = G1_KP[i] * (target_qpos[i] - q) - G1_KD[i] * dq
        data.ctrl[info["ctrl_idx"]] = np.clip(torque, info["ctrl_range"][0], info["ctrl_range"][1])

    # Balance correction from torso lean
    qw, qx, qy, qz = data.qpos[3:7]
    pitch = 2.0 * (qw * qy - qz * qx)
    roll = 2.0 * (qw * qx + qy * qz)

    # Ankle pitch correction
    pitch_corr = -ANKLE_PITCH_KP * pitch - ANKLE_PITCH_KD * data.qvel[4]
    for aname in ["left_ankle_pitch_joint", "right_ankle_pitch_joint"]:
        if aname in _ctrl_map:
            info = _ctrl_map[aname]
            data.ctrl[info["ctrl_idx"]] += pitch_corr

    # Ankle roll correction
    roll_corr = -ANKLE_ROLL_KP * roll - ANKLE_ROLL_KD * data.qvel[3]
    for aname in ["left_ankle_roll_joint", "right_ankle_roll_joint"]:
        if aname in _ctrl_map:
            info = _ctrl_map[aname]
            data.ctrl[info["ctrl_idx"]] += roll_corr

    # Apply hand controls
    for act_name, torque_val in g1_hand_ctrl.items():
        if act_name in _ctrl_map:
            info = _ctrl_map[act_name]
            data.ctrl[info["ctrl_idx"]] = np.clip(torque_val, info["ctrl_range"][0], info["ctrl_range"][1])


# ============================================================
# Command system
# ============================================================

def get_commands(env_name):
    """Find all command scripts for an environment."""
    cmd_path = os.path.join(CMD_DIR, env_name)
    if not os.path.isdir(cmd_path):
        return {}

    commands = {}
    for f in sorted(os.listdir(cmd_path)):
        if f.endswith(".py") and not f.startswith("_"):
            name = f[:-3]
            filepath = os.path.join(cmd_path, f)
            desc = ""
            try:
                spec = importlib.util.spec_from_file_location(name, filepath)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                desc = getattr(mod, "DESCRIPTION", "")
            except Exception:
                pass
            commands[name] = {"file": filepath, "description": desc}
    return commands


def load_command_module(env_name, cmd_name):
    """Load and return a command module."""
    commands = get_commands(env_name)
    if cmd_name not in commands:
        return None
    spec = importlib.util.spec_from_file_location(cmd_name, commands[cmd_name]["file"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def print_commands(env_name):
    """Print available commands for an environment."""
    commands = get_commands(env_name)
    if not commands:
        print("  (no commands yet)")
        print(f"  Add scripts to: environments/commands/{env_name}/")
        return
    for name, info in commands.items():
        print(f"    {name:20s} {info['description']}")


# ============================================================
# Interactive prompt (runs in a thread)
# ============================================================

class SimPrompt:
    """Interactive prompt that runs alongside the simulation."""

    def __init__(self, env_name, model, data):
        self.env_name = env_name
        self.model = model
        self.data = data
        self.active_command = None
        self.running = True

    def print_help(self):
        print()
        print("  ╔══════════════════════════════════════════╗")
        print("  ║     G1 Simulator - Command Prompt        ║")
        print("  ╠══════════════════════════════════════════╣")
        print("  ║  list          Show available commands   ║")
        print("  ║  run <cmd>     Run a command             ║")
        print("  ║  stop          Stop current command      ║")
        print("  ║  reset         Reset robot to start      ║")
        print("  ║  status        Show robot status         ║")
        print("  ║  help          Show this menu            ║")
        print("  ║  quit          Exit simulator            ║")
        print("  ╚══════════════════════════════════════════╝")
        print()

    def handle_input(self, line):
        parts = line.strip().split()
        if not parts:
            return

        cmd = parts[0].lower()

        if cmd == "help":
            self.print_help()

        elif cmd == "list":
            print(f"\n  Commands for '{self.env_name}':")
            print_commands(self.env_name)
            print()

        elif cmd == "run":
            if len(parts) < 2:
                print("  Usage: run <command_name>")
                return
            cmd_name = parts[1]
            mod = load_command_module(self.env_name, cmd_name)
            if mod is None:
                print(f"  Unknown command: {cmd_name}")
                print(f"  Type 'list' to see available commands")
                return
            self.active_command = mod
            if hasattr(mod, "run"):
                print(f"  Running: {cmd_name}")
                try:
                    mod.run(self.model, self.data)
                except Exception as e:
                    print(f"  Command error: {e}")
            else:
                print(f"  Command '{cmd_name}' has no run() function")

        elif cmd == "stop":
            self.active_command = None
            print("  Stopped active command")

        elif cmd == "reset":
            if self.model.nkey > 0:
                mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
                set_stand_pose(self.model, self.data)
                mujoco.mj_forward(self.model, self.data)
            g1_target_qpos[:] = G1_STAND_QPOS
            g1_hand_ctrl.clear()
            self.active_command = None
            print("  Robot reset to starting position")

        elif cmd == "status":
            pos = self.data.qpos[:3]
            print(f"\n  Robot position: x={pos[0]:.2f} y={pos[1]:.2f} z={pos[2]:.2f}")
            q = self.data.qpos[QPOS_JOINT_START:QPOS_JOINT_START + NUM_ROBOT_JOINTS]
            print(f"  Joint positions (first 6): {np.round(q[:6], 3)}")
            print()

        elif cmd in ("quit", "exit"):
            self.running = False
            print("  Shutting down...")

        else:
            print(f"  Unknown: '{cmd}'. Type 'help' for commands.")

    def run_prompt(self):
        self.print_help()
        while self.running:
            try:
                line = input(f"  sim:{self.env_name}> ")
                self.handle_input(line)
            except (EOFError, KeyboardInterrupt):
                self.running = False
                break


# ============================================================
# Main
# ============================================================

def list_environments():
    print("\n  Unitree G1 Robot Simulator - Environments\n")
    print("  ENVIRONMENT     DESCRIPTION")
    print("  " + "-" * 60)
    for name, info in ENVIRONMENTS.items():
        print(f"  {name:15s} {info['description']}")
    print()
    print("  Usage:")
    print("    sim <env>              Launch environment (interactive)")
    print("    sim <env> --list       List commands for that environment")
    print("    sim <env> <command>    Launch and run a specific command")
    print()


def list_commands_cli(env_name):
    """CLI: list commands for an environment."""
    print(f"\n  Commands for '{env_name}':\n")
    commands = get_commands(env_name)
    if not commands:
        print("  (no commands yet)")
        print(f"\n  Add scripts to: environments/commands/{env_name}/")
        print("  See: environments/commands/README.md\n")
        return
    print("  COMMAND              DESCRIPTION")
    print("  " + "-" * 55)
    for name, info in commands.items():
        print(f"  {name:20s} {info['description']}")
    print(f"\n  Run with: sim {env_name} <command>\n")


def load_environment(env_name, cmd_name=None):
    if env_name not in ENVIRONMENTS:
        print(f"  Error: Unknown environment '{env_name}'")
        list_environments()
        sys.exit(1)

    env = ENVIRONMENTS[env_name]
    scene_path = os.path.join(ENV_DIR, env["file"])

    if not os.path.exists(scene_path):
        print(f"  Error: Scene file not found: {scene_path}")
        sys.exit(1)

    print(f"\n  Loading: {env_name} - {env['robot_info']}")

    mj_model = mujoco.MjModel.from_xml_path(scene_path)
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.timestep = 0.002

    # Apply keyframe to position robot
    if mj_model.nkey > 0:
        mujoco.mj_resetDataKeyframe(mj_model, mj_data, 0)
        # Set initial joint positions to standing pose
        set_stand_pose(mj_model, mj_data)
        mujoco.mj_forward(mj_model, mj_data)

    print("  Robot stabilized. Launching viewer...\n")

    viewer = mujoco.viewer.launch_passive(mj_model, mj_data)

    # Start interactive prompt
    prompt = SimPrompt(env_name, mj_model, mj_data)

    # If a command was passed via CLI, run it
    if cmd_name:
        mod = load_command_module(env_name, cmd_name)
        if mod is None:
            print(f"  Unknown command: {cmd_name}")
            list_commands_cli(env_name)
            sys.exit(1)
        prompt.active_command = mod
        if hasattr(mod, "run"):
            print(f"  Running: {cmd_name}")
            try:
                mod.run(mj_model, mj_data)
            except Exception as e:
                print(f"  Command error: {e}")

    # Run prompt in a background thread
    prompt_thread = threading.Thread(target=prompt.run_prompt, daemon=True)
    prompt_thread.start()

    # Main physics + render loop with PD balance controller
    while viewer.is_running() and prompt.running:
        step_start = time.perf_counter()

        # PD controller keeps robot standing
        pd_control(mj_model, mj_data)

        # Run active command's step() if it has one (per-timestep control)
        if prompt.active_command and hasattr(prompt.active_command, "step"):
            try:
                prompt.active_command.step(mj_model, mj_data)
            except Exception as e:
                print(f"  Command step error: {e}")
                prompt.active_command = None

        mujoco.mj_step(mj_model, mj_data)
        viewer.sync()

        time_until_next = mj_model.opt.timestep - (time.perf_counter() - step_start)
        if time_until_next > 0:
            time.sleep(time_until_next)

    viewer.close()


if __name__ == "__main__":
    args = sys.argv[1:]

    if not args:
        list_environments()
        sys.exit(0)

    env_name = args[0]

    if len(args) >= 2 and args[1] == "--list":
        list_commands_cli(env_name)
    elif len(args) >= 2:
        load_environment(env_name, args[1])
    else:
        load_environment(env_name)
