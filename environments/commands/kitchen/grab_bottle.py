"""Reach for the water bottle on the kitchen table, grip it, and lift it.

How it works
------------
The right hand moves through a few waypoints around the bottle:

    raise  ->  over the bottle  ->  lower straight down, so the bottle
           ends up between the palm, thumb and fingers
           ->  close the hand  ->  lift  ->  hold

For each point on that path, inverse kinematics (IK) works out the seven
right-arm joint angles that put the wrist in the right place *and* keep it
pointing the right way (fingers forward, palm upright). The balance
controller in load_env.py then drives the arm joints to those angles, and
this script drives the fingers with its own small PD controller and adds
gravity compensation so the arm doesn't sag below its targets.
"""

import numpy as np
import mujoco

DESCRIPTION = "Reach and grab the water bottle on the table"

# Right arm joints sit at these positions in BODY_JOINT_NAMES / g1_target_qpos
RIGHT_ARM = slice(22, 29)

# Where the bottle should sit in the wrist's own frame when gripped
# (x = along the fingers, y = toward the thumb, z = up).
GRIP_POINT = np.array([0.12, 0.075, 0.0])

# Hand poses (joint name -> angle in radians)
HAND_OPEN = {
    "right_hand_thumb_0_joint": 0.0, "right_hand_thumb_1_joint": 0.72,
    "right_hand_thumb_2_joint": 0.0,
    "right_hand_index_0_joint": 0.0, "right_hand_index_1_joint": 0.0,
    "right_hand_middle_0_joint": 0.0, "right_hand_middle_1_joint": 0.0,
}
HAND_CLOSED = {
    "right_hand_thumb_0_joint": 0.0, "right_hand_thumb_1_joint": -0.6,
    "right_hand_thumb_2_joint": -0.9,
    "right_hand_index_0_joint": 1.5, "right_hand_index_1_joint": 1.5,
    "right_hand_middle_0_joint": 1.5, "right_hand_middle_1_joint": 1.5,
}
HAND_KP, HAND_KD, HAND_MAX_TORQUE = 5.0, 0.1, 2.0

DT = 0.002          # physics timestep used by load_env.py
IK_EVERY = 5        # solve IK every few physics steps (it's the slow part)

_s = {}             # all state for the current run


# ------------------------------------------------------------------ helpers

def _ids(model):
    J = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
    from load_env import BODY_JOINT_NAMES
    arm = BODY_JOINT_NAMES[RIGHT_ARM]
    return {
        "wrist": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link"),
        "bottle": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "water_bottle"),
        "pelvis": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"),
        "arm_q": [model.jnt_qposadr[J(n)] for n in arm],
        "arm_v": [model.jnt_dofadr[J(n)] for n in arm],
        "arm_range": np.array([model.jnt_range[J(n)] for n in arm]),
        "hand": {n: (model.jnt_qposadr[J(n)], model.jnt_dofadr[J(n)])
                 for n in HAND_OPEN if J(n) >= 0},
    }


def _smooth(a, b, t):
    """Ease from a to b as t goes 0 -> 1."""
    t = min(max(t, 0.0), 1.0)
    t = t * t * (3 - 2 * t)
    return a + (b - a) * t


def _solve_ik(model, data, target_pos, target_rot, iters=8):
    """Damped least-squares IK for the right arm: position + orientation."""
    ids, ik = _s["ids"], _s["ik_data"]
    ik.qpos[:] = data.qpos
    q = np.array([data.qpos[i] for i in ids["arm_q"]])
    # start from the previous solution so the arm moves smoothly
    if _s.get("q_prev") is not None:
        q = _s["q_prev"].copy()
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iters):
        for k, i in enumerate(ids["arm_q"]):
            ik.qpos[i] = q[k]
        mujoco.mj_kinematics(model, ik)
        mujoco.mj_comPos(model, ik)
        pos = ik.xpos[ids["wrist"]]
        rot = ik.xmat[ids["wrist"]].reshape(3, 3)
        err_p = target_pos - pos
        # orientation error as a rotation vector
        R_err = target_rot @ rot.T
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R_err.flatten())
        err_r = np.zeros(3)
        mujoco.mju_quat2Vel(err_r, quat, 1.0)
        err = np.concatenate([err_p, 0.3 * err_r])
        mujoco.mj_jacBody(model, ik, jacp, jacr, ids["wrist"])
        Jm = np.vstack([jacp[:, ids["arm_v"]], 0.3 * jacr[:, ids["arm_v"]]])
        dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-2 * np.eye(6), err)
        n = np.linalg.norm(dq)
        if n > 0.05:                      # small steps keep the arm calm
            dq *= 0.05 / n
        q = np.clip(q + dq, ids["arm_range"][:, 0], ids["arm_range"][:, 1])
    _s["q_prev"] = q
    return q, float(np.linalg.norm(err_p))


def _drive_hand(data, pose):
    """PD on the finger joints, written into load_env's hand torque table."""
    import load_env
    for name, (qa, va) in _s["ids"]["hand"].items():
        tau = HAND_KP * (pose[name] - data.qpos[qa]) - HAND_KD * data.qvel[va]
        load_env.g1_hand_ctrl[name] = float(np.clip(tau, -HAND_MAX_TORQUE, HAND_MAX_TORQUE))


def _gravity_comp(model, data):
    """Add the torque that holds the right arm up against gravity.

    load_env.py's PD controller only reacts to error, so on its own the arm
    sags a few centimetres below its target. Adding the gravity torque
    (MuJoCo's qfrc_bias) lets the arm hit its waypoints accurately.
    """
    import load_env
    from load_env import BODY_JOINT_NAMES
    for jname, dof in zip(BODY_JOINT_NAMES[RIGHT_ARM], _s["ids"]["arm_v"]):
        info = load_env._ctrl_map.get(jname)
        if info:
            lo, hi = info["ctrl_range"]
            i = info["ctrl_idx"]
            data.ctrl[i] = np.clip(data.ctrl[i] + data.qfrc_bias[dof], lo, hi)


def _blend(a, b, t):
    return {n: _smooth(a[n], b[n], t) for n in a}


# ------------------------------------------------------------------ the task

def run(model, data):
    """Plan the waypoints around the bottle and start the sequence."""
    ids = _ids(model)
    _s.clear()
    _s.update(ids=ids, ik_data=mujoco.MjData(model), t=0.0, step=0, q_prev=None)

    # The wrist should point the way the robot faces, palm upright.
    P = data.xmat[ids["pelvis"]].reshape(3, 3)
    fwd = P[:, 0].copy(); fwd[2] = 0; fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    left = np.cross(up, fwd)
    R = np.column_stack([fwd, left, up])

    bottle = data.xpos[ids["bottle"]].copy()
    grip_wrist = bottle - R @ GRIP_POINT          # wrist position when gripping
    start = data.xpos[ids["wrist"]].copy()

    # The pocket between palm, thumb and fingers is open from above, so the
    # hand moves over the bottle, then comes straight down around it.
    above = grip_wrist + 0.22 * up
    # (name, wrist target, seconds, hand pose at the end of this stage)
    _s["plan"] = [
        ("raise",          np.array([start[0], start[1], above[2]]), 1.5, HAND_OPEN),
        ("over the bottle", above,                     2.0, HAND_OPEN),
        ("lower",          grip_wrist,                 2.5, HAND_OPEN),
        ("grip",           grip_wrist,                 1.5, HAND_CLOSED),
        ("lift",           grip_wrist + 0.15 * up,     2.5, HAND_CLOSED),
        ("hold",           grip_wrist + 0.15 * up,     1e9, HAND_CLOSED),
    ]
    _s.update(R=R, stage=0, stage_t=0.0, from_pos=start, from_hand=HAND_OPEN,
              bottle_z0=bottle[2])
    print(f"  Bottle at: ({bottle[0]:.2f}, {bottle[1]:.2f}, {bottle[2]:.2f})")
    print(f"  Stage 1/{len(_s['plan'])}: raise")


def step(model, data):
    """Called every physics step by load_env.py."""
    if not _s:
        return
    import load_env

    name, target, dur, hand_pose = _s["plan"][_s["stage"]]
    _s["stage_t"] += DT
    t = _s["stage_t"] / dur

    if _s["step"] % IK_EVERY == 0:
        goal = _smooth(_s["from_pos"], target, t)
        q, _ = _solve_ik(model, data, goal, _s["R"])
        load_env.g1_target_qpos[RIGHT_ARM] = q
    _s["step"] += 1

    _drive_hand(data, _blend(_s["from_hand"], hand_pose, t))
    _gravity_comp(model, data)

    # move on once the stage's time is up and the wrist has (nearly) arrived
    err = np.linalg.norm(data.xpos[_s["ids"]["wrist"]] - target)
    arrived = err < 0.025 or _s["stage_t"] > dur + 1.5
    if t >= 1.0 and arrived and _s["stage"] < len(_s["plan"]) - 1:
        _s["from_pos"], _s["from_hand"] = target, hand_pose
        _s["stage"] += 1
        _s["stage_t"] = 0.0
        nxt = _s["plan"][_s["stage"]][0]
        print(f"  Stage {_s['stage'] + 1}/{len(_s['plan'])}: {nxt}")
        if nxt == "hold":
            lifted = data.xpos[_s["ids"]["bottle"]][2] - _s["bottle_z0"]
            print(f"  Bottle lifted {lifted * 100:.0f} cm" if lifted > 0.05
                  else "  The bottle slipped; try 'reset' and run again")
