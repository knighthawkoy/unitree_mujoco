"""Reach for the water bottle on the kitchen table and grip it."""

import numpy as np
import mujoco

DESCRIPTION = "Reach and grab the water bottle on the table"

# State machine
STATE_REACH = 0
STATE_LOWER = 1
STATE_GRIP = 2
STATE_LIFT = 3
STATE_HOLD = 4

# Right arm indices in g1_target_qpos (BODY_JOINT_NAMES order)
# 22=shoulder_pitch, 23=shoulder_roll, 24=shoulder_yaw,
# 25=elbow, 26=wrist_roll, 27=wrist_pitch, 28=wrist_yaw
RIGHT_ARM = slice(22, 29)

# Right arm DOF indices in qvel (for Jacobian)
RIGHT_ARM_DOF = None  # Built at init

# Right hand actuator names
RIGHT_HAND_ACTS = [
    "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
    "right_hand_index_0_joint", "right_hand_index_1_joint",
    "right_hand_middle_0_joint", "right_hand_middle_1_joint",
    "right_hand_ring_0_joint", "right_hand_ring_1_joint",
    "right_hand_pinky_0_joint", "right_hand_pinky_1_joint",
]

_state = STATE_REACH
_timer = 0.0
_dt = 0.002


def _get_body_pos(model, data, name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return data.xpos[bid].copy()


def _build_arm_dof_map(model):
    """Get the qvel DOF indices for the right arm joints."""
    global RIGHT_ARM_DOF
    from load_env import BODY_JOINT_NAMES
    RIGHT_ARM_DOF = []
    for jname in BODY_JOINT_NAMES[22:29]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        RIGHT_ARM_DOF.append(model.jnt_dofadr[jid])


def _ik_toward(model, data, target_pos):
    """Jacobian IK: compute joint deltas to move right wrist toward target."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'right_wrist_yaw_link')
    current = data.xpos[bid].copy()
    error = target_pos - current

    err_norm = np.linalg.norm(error)
    max_err = 0.05
    if err_norm > max_err:
        error = error * (max_err / err_norm)

    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, None, bid)
    J = jacp[:, RIGHT_ARM_DOF]

    lam = 0.05
    dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), error)
    return dq, err_norm


def _set_hand(grip_torque):
    """Set all right hand finger torques."""
    import load_env
    for act_name in RIGHT_HAND_ACTS:
        load_env.g1_hand_ctrl[act_name] = grip_torque


def run(model, data):
    """Initialize the grab sequence."""
    global _state, _timer
    import load_env

    if RIGHT_ARM_DOF is None:
        _build_arm_dof_map(model)

    _state = STATE_REACH
    _timer = 0.0
    _set_hand(0.0)

    bottle_pos = _get_body_pos(model, data, 'water_bottle')
    print(f"  Bottle at: ({bottle_pos[0]:.2f}, {bottle_pos[1]:.2f}, {bottle_pos[2]:.2f})")
    print(f"  Reaching...")


def step(model, data):
    """Called every physics step."""
    global _state, _timer
    _timer += _dt

    import load_env
    from load_env import BODY_JOINT_NAMES

    bottle_pos = _get_body_pos(model, data, 'water_bottle')

    # Get current right arm joint positions
    arm_qpos_indices = []
    for jname in BODY_JOINT_NAMES[22:29]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        arm_qpos_indices.append(model.jnt_qposadr[jid])
    current_arm_q = np.array([data.qpos[idx] for idx in arm_qpos_indices])

    if _state == STATE_REACH:
        target = bottle_pos.copy()
        target[2] += 0.15

        dq, dist = _ik_toward(model, data, target)
        new_arm_q = current_arm_q + dq * 10.0
        load_env.g1_target_qpos[RIGHT_ARM] = new_arm_q
        _set_hand(-0.3)  # open hand

        if dist < 0.08:
            print(f"  [{_timer:.1f}s] Above bottle (dist={dist:.3f}). Lowering...")
            _state = STATE_LOWER
            _timer = 0.0

    elif _state == STATE_LOWER:
        target = bottle_pos.copy()
        target[2] += 0.02

        dq, dist = _ik_toward(model, data, target)
        new_arm_q = current_arm_q + dq * 8.0
        load_env.g1_target_qpos[RIGHT_ARM] = new_arm_q
        _set_hand(-0.3)

        if dist < 0.07:
            print(f"  [{_timer:.1f}s] At bottle (dist={dist:.3f}). Gripping...")
            _state = STATE_GRIP
            _timer = 0.0

    elif _state == STATE_GRIP:
        target = bottle_pos.copy()
        target[2] += 0.01

        dq, dist = _ik_toward(model, data, target)
        new_arm_q = current_arm_q + dq * 5.0
        load_env.g1_target_qpos[RIGHT_ARM] = new_arm_q

        grip = min(_timer / 1.0, 1.0) * 1.4
        _set_hand(grip)

        if _timer > 2.0:
            print(f"  [{_timer:.1f}s] Grip engaged. Lifting...")
            _state = STATE_LIFT
            _timer = 0.0

    elif _state == STATE_LIFT:
        target = bottle_pos.copy()
        target[2] += 0.05 + _timer * 0.03

        dq, dist = _ik_toward(model, data, target)
        new_arm_q = current_arm_q + dq * 5.0
        load_env.g1_target_qpos[RIGHT_ARM] = new_arm_q
        _set_hand(1.4)

        if _timer > 3.0:
            print(f"  Bottle lifted! Holding.")
            _state = STATE_HOLD

    elif _state == STATE_HOLD:
        _set_hand(1.4)
