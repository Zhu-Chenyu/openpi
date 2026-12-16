"""Websocket policy server for MobileBench v1.11 trained on real Go2Plus teleop data (prep_go2real.py).

One call = one policy update = one memory write (the memory lives in this process; reset=True on the first call of an
episode). Call it once per `stride` / 25 s (1 s for the go2real runs) and execute the returned 2 s chunk until the
next reply (as training: one update per second, 50 rows at 25 Hz).

    python scripts/mobilebench/serve_go2real.py --ckpt <out>/<exp>/<step> --weights <pi05_base>/model.safetensors \
        --host 0.0.0.0 --port 8794

Request (raw robot values, the recorder's conventions):
  front, body, wrist  HxWx3 uint8 RGB, or JPEG bytes (the recorder's): Go2 front camera, body D435i, Piper wrist D435
  tcp [3], tcp_rot [3, 3] (or [9])  measured TCP in the go2_base frame (quest_arm.kinematics, 0.14 m past link6)
  arm_q [6]           Piper joint positions; gripper_stroke  finger opening (m, both fingers)
  base_quat [4]       IMU (w, x, y, z); height  the walking policy's height estimate
  odom_xy [2]         planar position from integrating the executed (vx, vy) in the IMU yaw (as prep_go2real.py)
  base_vel [3]        executed command (vx, vy) and gyro yaw rate
  prompt, reset
Reply:
  tcp [H, 3], tcp_rot [H, 3, 3]  TCP targets in the go2_base frame OF THIS UPDATE (re-express them in the current body
                      frame with the odometry while the chunk runs)
  gripper [H]         open fraction 0..1 (the recorder's gripper_cmd; 0 = closed)
  base [H, 5]         walking command (vx, vy, yaw rate, height, pitch)
  slow_readout, aff   nearest slow-memory sentence, NAV / OBJ points (body frame), for logging
  side                v5 (--mirror runs): 0 until the side is latched, then +1 target left / -1 target right of the other
                      candidate.  The side is latched from the mean goal direction of the first latch_n updates the goal head
                      calls valid; from the next update on a -1 episode is run mirrored (inputs reflected y -> -y, outputs
                      reflected back), so the action heads always see the target on the left, as in training.
                      Request key force_side (+1 / -1, optional) overrides the latched side (probe only).
"""

import argparse
import functools
import json
import logging
import os
import sys

import numpy as np
import safetensors.torch
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mm_episodes  # noqa: E402
import mm_labels as L  # noqa: E402
import train_rmbench  # noqa: E402

from openpi.models import model as _model  # noqa: E402
from openpi.models_pytorch.mobilebench.v111 import V111Config  # noqa: E402
from openpi.serving import websocket_policy_server  # noqa: E402
from openpi.shared import image_tools  # noqa: E402
from openpi_client import base_policy  # noqa: E402

BASE_LIMITS = np.array([0.3, 0.2, 0.4])  # |vx|, |vy|, |wz| clip: ~1.5x the demonstrations' maxima (0.19, 0.09, 0.24)
PITCH_LIMIT = 0.20  # rad, the teleop's stick + assist range


def state_vector(obs: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """prep_go2real.py's state of one frame: (state [20], base pos, yaw)."""
    yaw = float(L.yaw_of(np.asarray(obs["base_quat"], np.float64)))
    pos = np.array([*np.asarray(obs["odom_xy"], np.float64)[:2], float(obs["height"])])
    rot = np.asarray(obs["tcp_rot"], np.float64).reshape(3, 3)
    st = np.concatenate([np.asarray(obs["tcp"], np.float64), L.rot6d(rot), [abs(float(obs["gripper_stroke"])) / 2],
                         np.asarray(obs["arm_q"], np.float64), np.asarray(obs["base_vel"], np.float64), pos[2:3]])  # fmt: skip
    return st.astype(np.float32), pos, yaw


class Go2RealPolicy(base_policy.BasePolicy):
    def __init__(self, ckpt: str, weights: str, num_steps: int = 10):
        exp_dir = os.path.dirname(ckpt.rstrip("/"))
        self.cfg = V111Config(**json.load(open(f"{exp_dir}/{train_rmbench.CONFIG_FILES['v1.11']}")))
        targs = json.load(open(f"{exp_dir}/train_args.json"))
        pt = np.load(f"{exp_dir}/phase_texts.npz")
        self.phase_texts, self.phase_emb = [str(t) for t in pt["texts"]], torch.as_tensor(pt["text_emb"]).float()
        self.desc = np.load(f"{exp_dir}/mm_base_desc.npy").astype(np.float32)
        self.lib = mm_episodes.Library.load(f"{exp_dir}/library.npz")
        self.dev = torch.device("cuda")
        self.model = train_rmbench.build_model(
            weights, self.cfg, self.dev, vlm_lora=targs.get("vlm_lora", False), expert_lora=targs.get("expert_lora", False)
        )
        state = safetensors.torch.load_file(f"{ckpt}/trainable.safetensors", device="cuda")
        _, unexpected = self.model.load_state_dict(state, strict=False)
        missing = sorted({k for k, p in self.model.named_parameters() if p.requires_grad} - set(state))
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
        self.model.eval()
        self.tf, self.stats = mm_episodes.frame_transform(f"{exp_dir}/assets")
        n_base = len(np.asarray(self.stats["actions"].q01)) - mm_episodes.UPPER_DIMS
        self.base_mask = torch.zeros(1, self.model.action_dim, dtype=torch.bool, device=self.dev)
        self.base_mask[:, :n_base] = True
        self.num_steps, self.dt = num_steps, targs["stride"] / 25.0
        self.mirror, self.latch_n = bool(targs.get("mirror", False)), int(targs.get("latch_n", 3))
        self.lib_m = self.lib.mirrored() if self.mirror else None
        self.memory, self.prev, self.updates = None, None, 0
        self.side, self.side_dir, self.valid_dirs = None, None, []

    @staticmethod
    def _image(x) -> np.ndarray:
        if isinstance(x, (bytes, bytearray)):  # a JPEG as recorded: decoded as prep_go2real.py reads the episode's jpg files
            import cv2

            x = cv2.cvtColor(cv2.imdecode(np.frombuffer(x, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        x = np.asarray(x)[..., :3].astype(np.uint8)
        y = image_tools.resize_with_pad_torch(torch.from_numpy(x[None]), 224, 224).numpy().astype(np.uint8)
        return y[0] if y.ndim == 4 else y

    @torch.no_grad()
    def infer(self, obs: dict) -> dict:
        import time

        t_start = time.monotonic()
        if obs.get("reset") or self.memory is None:
            self.memory, self.prev, self.updates = self.model.init_memory(1, self.dev), None, 0
            self.side, self.side_dir, self.valid_dirs = None, None, []
        raw, pos, yaw = state_vector(obs)
        imgs = {"front": self._image(obs["front"]), "head": self._image(obs["body"]), "wrist": self._image(obs["wrist"])}
        flip = self.mirror and self.side is not None and self.side < 0
        raw_in, pos_in, yaw_in, prev_in, lib = raw, pos, yaw, self.prev, self.lib
        if flip:  # goal frame: the world reflected y -> -y (mm_episodes, --mirror)
            imgs = {k: mm_episodes.mirror_image(v) for k, v in imgs.items()}
            raw_in, pos_in, yaw_in = mm_episodes.mirror_pose(raw, pos, yaw)
            prev_in = None if self.prev is None else mm_episodes.mirror_pose(*self.prev)
            lib = self.lib_m
        d = self.tf({**imgs, "state": raw_in, "prompt": str(obs["prompt"])})
        batch = {k: (v[None] if not isinstance(v, dict) else {kk: vv[None] for kk, vv in v.items()}) for k, v in d.items()}
        batch = train_rmbench.to_device(
            {k: (torch.from_numpy(np.asarray(v)) if not isinstance(v, dict)
                 else {kk: torch.from_numpy(np.asarray(vv)) for kk, vv in v.items()}) for k, v in batch.items()},
            self.dev,
        )  # fmt: skip
        observation = _model.Observation.from_dict(batch)
        st = mm_episodes.step_inputs(raw_in, pos_in, yaw_in, prev_in, self.dt, lib, np.asarray(d["state"]), self.cfg, self.desc)
        if self.mirror and self.side is not None:  # after the latch: goal token = the latched direction in the goal frame, valid
            st["goal_tf"] = np.array([self.side_dir[0], abs(self.side_dir[1]), 1.0], np.float32)
            st["goal_tf_on"] = np.True_
        st = {k: torch.as_tensor(np.asarray(v))[None].to(self.dev) for k, v in st.items()}
        torch.cuda.synchronize()
        t_pre = time.monotonic()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            act_u, act_b, out = self.model.infer(observation, st, self.memory, num_steps=self.num_steps, base_dim_mask=self.base_mask)
        torch.cuda.synchronize()
        t_model = time.monotonic()
        self.memory, self.prev = out.memory, (raw, pos, yaw)
        self.updates += 1
        upper, base = mm_episodes.unnormalize_actions(act_u[0].float().cpu().numpy(), act_b[0].float().cpu().numpy(), self.stats)
        base = base.copy()
        if flip:  # back to the real body frame
            upper = upper * mm_episodes.UPPER_MIRROR
            base = base * mm_episodes.BASE_MIRROR[: base.shape[1]]
        base[:, :3] = np.clip(base[:, :3], -BASE_LIMITS, BASE_LIMITS)
        if base.shape[1] > 4:
            base[:, 4] = np.clip(base[:, 4], -PITCH_LIMIT, PITCH_LIMIT)
        rot = mm_episodes.rot6d_to_mat(upper[:, 3:9])
        gripper = np.clip(1.0 - upper[:, 9], 0.0, 1.0)  # training label = 1 - open fraction
        readout = self.phase_texts[int((out.phase_z[0].float().cpu() @ self.phase_emb.T).argmax())]
        aff = out.aff_points[0].float().cpu().numpy()
        if flip:
            aff = aff.copy()
            aff[..., 1] *= -1
        goal = None
        if out.goal_point is not None:  # v3 goal head: target in the body frame + P(ahead)
            goal = np.concatenate([out.goal_point[0].float().cpu().numpy(), [float(torch.sigmoid(out.goal_logit[0].float()))]])
            if flip:
                goal[1] *= -1
            logging.info("update %d: goal xy=(%.2f, %.2f) p_valid=%.2f", self.updates, goal[0], goal[1], goal[3])
        goal_dir = None
        if getattr(out, "goal_dir", None) is not None:  # v4: direction other candidate -> target (body frame, y = left)
            goal_dir = out.goal_dir[0].float().cpu().numpy().copy()
            if flip:
                goal_dir[1] *= -1
            logging.info("update %d: goal_dir=(%.2f, %.2f)", self.updates, goal_dir[0], goal_dir[1])
        if self.mirror and self.side is None and goal is not None and goal_dir is not None and goal[3] > 0.5:
            self.valid_dirs.append(goal_dir)
            if len(self.valid_dirs) >= self.latch_n:
                mean = np.mean(self.valid_dirs, 0)
                self.side = float(obs.get("force_side") or (1.0 if mean[1] >= 0 else -1.0))
                self.side_dir = mean / max(float(np.linalg.norm(mean)), 1e-6)
                logging.info("update %d: SIDE LATCHED %+d (mean goal_dir %s over %d valid updates%s)", self.updates, self.side,
                             np.round(mean, 2), len(self.valid_dirs), ", forced" if obs.get("force_side") else "")  # fmt: skip
        logging.info("update %d: pre %.0f ms, model %.0f ms", self.updates, (t_pre - t_start) * 1e3, (t_model - t_pre) * 1e3)
        logging.info("update %d: slow_written=%s nav=%s obj=%s base0=%s tcp0=%s open0=%.2f | %s", self.updates,
                     bool(out.slow_written[0]), np.round(aff[0], 2), np.round(aff[1], 2), np.round(base[0], 2),
                     np.round(upper[0, 0:3], 3), float(gripper[0]), readout)  # fmt: skip
        return {"tcp": upper[:, 0:3].astype(np.float32), "tcp_rot": rot.astype(np.float32), "gripper": gripper.astype(np.float32),
                "base": base.astype(np.float32), "slow_readout": readout, "aff": aff.astype(np.float32),
                "side": float(self.side or 0.0), **({"goal": goal.astype(np.float32)} if goal is not None else {}),
                **({"goal_dir": goal_dir.astype(np.float32)} if goal_dir is not None else {})}  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", required=True, help="pi05_base PyTorch model.safetensors")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8794)
    ap.add_argument("--num_steps", type=int, default=10, help="flow-matching denoising steps")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    policy = Go2RealPolicy(args.ckpt, args.weights, num_steps=args.num_steps)
    websocket_policy_server._server.serve = functools.partial(websocket_policy_server._server.serve, ping_interval=None)
    server = websocket_policy_server.WebsocketPolicyServer(policy, host=args.host, port=args.port)
    logging.info("serving %s on %s:%d", args.ckpt, args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
