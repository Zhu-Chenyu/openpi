"""Websocket server for the plain pi0.5 baseline on the real Go2Plus data (config pi05_go2real_<task>_lora, LeRobot data from
make_lerobot_go2real.py). Same request as serve_go2real.py (so the same policy_bridge.py drives it), no memory.

    python scripts/mobilebench/serve_pi05_go2real.py --config pi05_go2real_cup_plate_lora --ckpt <ckpt dir>/29999 --port 8795

Reply:
  tcp [H, 3], tcp_rot [H, 3, 3]  TCP targets; row k is in the body frame AT ITS OWN TIME (frame = "current": the bridge sends
                      row k as it is, no odometry re-expression -- the training label is the arm server's tcp_cmd per frame)
  gripper [H]         open fraction 0..1;  base [H, 5]  walking command (vx, vy, yaw rate, height, pitch), clipped as serve_go2real
  slow_readout ""     aff zeros (no memory / affordance heads)
"""

import argparse
import functools
import logging
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mm_labels as L  # noqa: E402

from openpi.policies import policy_config  # noqa: E402
from openpi.serving import websocket_policy_server  # noqa: E402
from openpi.shared import image_tools  # noqa: E402
from openpi.training import config as _config  # noqa: E402
from openpi_client import base_policy  # noqa: E402

BASE_LIMITS = np.array([0.3, 0.2, 0.4])  # as serve_go2real.py
PITCH_LIMIT = 0.20


def state_vector(obs: dict) -> np.ndarray:
    """prep_go2real.py's 20-d state (= serve_go2real.state_vector)."""
    rot = np.asarray(obs["tcp_rot"], np.float64).reshape(3, 3)
    st = np.concatenate([np.asarray(obs["tcp"], np.float64), L.rot6d(rot), [abs(float(obs["gripper_stroke"])) / 2],
                         np.asarray(obs["arm_q"], np.float64), np.asarray(obs["base_vel"], np.float64), [float(obs["height"])]])  # fmt: skip
    return st.astype(np.float32)


def image(x) -> np.ndarray:
    """As prep_go2real.py: JPEG decoded with cv2 -> RGB -> resize_with_pad 224."""
    if isinstance(x, (bytes, bytearray)):
        x = cv2.cvtColor(cv2.imdecode(np.frombuffer(x, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    x = np.asarray(x)[..., :3].astype(np.uint8)
    y = image_tools.resize_with_pad_torch(torch.from_numpy(x[None]), 224, 224).numpy().astype(np.uint8)
    return y[0] if y.ndim == 4 else y  # (it squeezes a batch of one)


def rot6d_to_mat(r6: np.ndarray) -> np.ndarray:
    a, b = r6[..., 0:3], r6[..., 3:6]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], -1)


class Pi05Go2Real(base_policy.BasePolicy):
    def __init__(self, config: str, ckpt: str):
        self.policy = policy_config.create_trained_policy(_config.get_config(config), ckpt)
        # compile now: the first jitted call takes ~1 min, longer than the client's websocket keepalive
        im = np.zeros((224, 224, 3), np.uint8)
        self.policy.infer({"images": {"front": im, "head": im, "wrist": im}, "state": np.zeros(20, np.float32), "prompt": "warm up"})
        self.n = 0

    def infer(self, obs: dict) -> dict:
        t0 = time.monotonic()
        self.n = 1 if obs.get("reset") else self.n + 1
        a = self.policy.infer({"images": {"front": image(obs["front"]), "head": image(obs["body"]), "wrist": image(obs["wrist"])},
                               "state": state_vector(obs), "prompt": str(obs["prompt"])})["actions"]  # fmt: skip
        a = np.asarray(a, np.float64)
        base = a[:, 10:15].copy()
        base[:, :3] = np.clip(base[:, :3], -BASE_LIMITS, BASE_LIMITS)
        base[:, 4] = np.clip(base[:, 4], -PITCH_LIMIT, PITCH_LIMIT)
        gripper = np.clip(1.0 - a[:, 9], 0.0, 1.0)  # label = closed
        logging.info("update %d: %.0f ms base0=%s tcp0=%s open0=%.2f", self.n, (time.monotonic() - t0) * 1e3, np.round(base[0], 2),
                     np.round(a[0, :3], 3), float(gripper[0]))  # fmt: skip
        return {"tcp": a[:, :3].astype(np.float32), "tcp_rot": rot6d_to_mat(a[:, 3:9]).astype(np.float32),
                "gripper": gripper.astype(np.float32), "base": base.astype(np.float32), "frame": "current",
                "slow_readout": "", "aff": np.zeros((2, 3), np.float32)}  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8795)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    policy = Pi05Go2Real(args.config, args.ckpt)
    websocket_policy_server._server.serve = functools.partial(websocket_policy_server._server.serve, ping_interval=None)
    server = websocket_policy_server.WebsocketPolicyServer(policy, host=args.host, port=args.port)
    logging.info("serving %s %s on %s:%d", args.config, args.ckpt, args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
