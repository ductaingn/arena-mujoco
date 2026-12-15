"""World poses of the dynamic prims on /mujoco/object_poses."""

from __future__ import annotations

from dataclasses import dataclass

import geometry_msgs.msg
import mujoco
import numpy as np
import rclpy.publisher
import tf2_msgs.msg

from arena_mujoco import hooks
from arena_mujoco.context import get_scene_store
from arena_mujoco.stamp import make_stamp

TOPIC = '/mujoco/object_poses'
MOVE_M = 1e-4
QUAT_DOT = 1.0 - 1e-7
MIN_PERIOD_S = 0.03
MAX_PERIOD_S = 1.0


@dataclass
class _Sent:
    time: float
    pos: np.ndarray
    quat: np.ndarray


_sent: dict[tuple[int, str], _Sent] = {}
_pub: rclpy.publisher.Publisher | None = None


def _due(last: _Sent | None, sim_time: float, pos: np.ndarray, quat: np.ndarray) -> bool:
    if last is None:
        return True
    elapsed = sim_time - last.time
    if elapsed < 0.0 or elapsed >= MAX_PERIOD_S:
        return True
    if elapsed < MIN_PERIOD_S:
        return False
    return bool(np.linalg.norm(pos - last.pos) > MOVE_M or abs(float(quat @ last.quat)) < QUAT_DOT)


def _pump() -> None:
    global _pub
    store = get_scene_store()
    for env_id in store.env_ids():
        bodies = store.dynamic_bodies(env_id)
        for key in [key for key in _sent if key[0] == env_id and key[1] not in bodies]:
            del _sent[key]
        model = store.get_model(env_id)
        data = store.get_data(env_id)
        if not bodies or model is None or data is None:
            continue
        sim_time = store.get_clock_time(env_id)
        stamp = make_stamp(sim_time)
        transforms = []
        for name, original in bodies.items():
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                continue
            pos = data.xpos[body_id].copy()
            quat = data.xquat[body_id].copy()
            if not _due(_sent.get((env_id, name)), sim_time, pos, quat):
                continue
            _sent[env_id, name] = _Sent(sim_time, pos, quat)
            tf = geometry_msgs.msg.TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = 'world'
            tf.child_frame_id = original
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (float(v) for v in pos)
            tf.transform.rotation.w, tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z = (float(v) for v in quat)
            transforms.append(tf)
        if transforms:
            if _pub is None:
                _pub = hooks.get_node().create_publisher(tf2_msgs.msg.TFMessage, TOPIC, 10)
            _pub.publish(tf2_msgs.msg.TFMessage(transforms=transforms))


hooks.register_pump(_pump)


def setup() -> None:
    """No-op marker; import side-effects handle registration."""


__all__ = ['setup']
