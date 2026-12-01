"""Websocket policy server for MobileBench v1.11 on MagicSim Go2Plus (go2_arm) mobile manipulation, closed loop.

Serves a checkpoint trained on prlq/mobilemanipbench-data (prep_mmbench_hf.py): head + wrist cameras, 25 fps rows,
one policy update per `stride` rows. Like serve_magicsim_nav.py the memory lives in this process: one call = one
update = one memory write; the client sets `reset=True` on the first call of every episode.

    python scripts/mobilebench/serve_magicsim_mm.py --ckpt <out>/<exp>/<step> --weights <pi05_base>/model.safetensors \
        --host 127.0.0.1 --port 8793

Request (all raw simulator values, the world = the env frame the recorder logged):
  head, wrist     HxWx3 uint8 camera frames (640x480 in collect mode)
  joint_pos [24]  Go2Plus joint positions (robot_state["joint_pos"], as sim_info logs them: arm joints at
                  mm_labels.ARM_Q, fingers at 18:20)
  base_pos [3], base_quat [4] (wxyz), eef_pos [3], eef_quat [4] (wxyz)
  base_vel [3]    measured (vx, vy, yaw rate) in the body frame
  prompt          the task instruction; reset: bool
Reply:
  actions [H, 12] the MagicSim go2_arm L3 rows of the next H data frames (25 fps): base (vx, vy, wz, body height),
                  EEF target position + wxyz quaternion in the world frame, gripper (1 = closed)
  slow_readout    nearest slow-memory sentence; aff [2, 3] predicted NAV / OBJ points (body frame), for logging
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

COMMAND_LIMITS = np.array([1.0, 0.4, 1.0])  # |vx|, |vy|, |wz| of the go2_arm base action


def mat_to_quat(r: np.ndarray) -> np.ndarray:
    """[3, 3] rotation -> (w, x, y, z), w >= 0."""
    t = np.trace(r)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
        q = np.zeros(4)
        q[0] = (r[k, j] - r[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (r[j, i] + r[i, j]) / s
        q[1 + k] = (r[k, i] + r[i, k]) / s
    q = np.asarray(q, np.float64)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def state_vector(obs: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """mm_labels.state_vector of one frame: (state [20], base pos, yaw)."""
    pos = np.asarray(obs["base_pos"], np.float64)
    yaw = float(L.yaw_of(np.asarray(obs["base_quat"], np.float64)))
    rt = L.yaw_mat(yaw)
    p = rt.T @ (np.asarray(obs["eef_pos"], np.float64) - pos)
    r = rt.T @ L.quat_to_mat(np.asarray(obs["eef_quat"], np.float64))
    q = np.asarray(obs["joint_pos"], np.float64)
    # training: |observation.state[24:26]|, which the recorder fills with the finger joints = joint_pos[18:20] of sim_info
    grip = np.abs(q[18:20]).mean()
    st = np.concatenate([p, L.rot6d(r), [grip], q[L.ARM_Q], np.asarray(obs["base_vel"], np.float64), pos[2:3]])
    return st.astype(np.float32), pos, yaw


class MMMemoryPolicy(base_policy.BasePolicy):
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
        self.base_mask = torch.zeros(1, self.model.action_dim, dtype=torch.bool, device=self.dev)
        self.base_mask[:, : mm_episodes.BASE_DIMS] = True
        self.num_steps, self.dt = num_steps, targs["stride"] / 25.0
        self.memory, self.prev, self.updates = None, None, 0

    @staticmethod
    def _image(x) -> np.ndarray:
        x = np.asarray(x)[..., :3].astype(np.uint8)
        y = image_tools.resize_with_pad_torch(torch.from_numpy(x[None]), 224, 224).numpy().astype(np.uint8)
        return y[0] if y.ndim == 4 else y  # the helper drops a batch dim of 1

    @torch.no_grad()
    def infer(self, obs: dict) -> dict:
        if obs.get("reset") or self.memory is None:
            self.memory, self.prev, self.updates = self.model.init_memory(1, self.dev), None, 0
        raw, pos, yaw = state_vector(obs)
        d = self.tf({"head": self._image(obs["head"]), "wrist": self._image(obs["wrist"]), "state": raw, "prompt": str(obs["prompt"])})
        batch = {k: (v[None] if not isinstance(v, dict) else {kk: vv[None] for kk, vv in v.items()}) for k, v in d.items()}
        batch = train_rmbench.to_device(
            {k: (torch.from_numpy(np.asarray(v)) if not isinstance(v, dict)
                 else {kk: torch.from_numpy(np.asarray(vv)) for kk, vv in v.items()}) for k, v in batch.items()},
            self.dev,
        )  # fmt: skip
        observation = _model.Observation.from_dict(batch)
        st = mm_episodes.step_inputs(raw, pos, yaw, self.prev, self.dt, self.lib, np.asarray(d["state"]), self.cfg, self.desc)
        st = {k: torch.as_tensor(np.asarray(v))[None].to(self.dev) for k, v in st.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            act_u, act_b, out = self.model.infer(observation, st, self.memory, num_steps=self.num_steps, base_dim_mask=self.base_mask)
        self.memory, self.prev = out.memory, (raw, pos, yaw)
        self.updates += 1
        upper, base = mm_episodes.unnormalize_actions(act_u[0].float().cpu().numpy(), act_b[0].float().cpu().numpy(), self.stats)
        rt = L.yaw_mat(yaw)
        p_w = pos + upper[:, 0:3] @ rt.T  # body frame of this update -> world
        r_w = rt @ mm_episodes.rot6d_to_mat(upper[:, 3:9])
        quat = np.stack([mat_to_quat(r) for r in r_w])
        base = base.copy()
        base[:, :3] = np.clip(base[:, :3], -COMMAND_LIMITS, COMMAND_LIMITS)
        grip = (upper[:, 9:10] > 0.5).astype(np.float64)
        actions = np.concatenate([base, p_w, quat, grip], 1).astype(np.float32)
        readout = self.phase_texts[int((out.phase_z[0].float().cpu() @ self.phase_emb.T).argmax())]
        aff = out.aff_points[0].float().cpu().numpy()
        logging.info("update %d: slow_written=%s nav=%s obj=%s base0=%s eef0=%s grip0=%.2f | %s", self.updates,
                     bool(out.slow_written[0]), np.round(aff[0], 2), np.round(aff[1], 2), np.round(base[0], 2),
                     np.round(p_w[0], 3), float(upper[0, 9]), readout)  # fmt: skip
        return {"actions": actions, "slow_readout": readout, "aff": aff.astype(np.float32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", required=True, help="pi05_base PyTorch model.safetensors")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8793)
    ap.add_argument("--num_steps", type=int, default=10, help="flow-matching denoising steps")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    policy = MMMemoryPolicy(args.ckpt, args.weights, num_steps=args.num_steps)
    # The client blocks in Isaac Sim between calls (one call per simulated second): no keepalive pings.
    websocket_policy_server._server.serve = functools.partial(websocket_policy_server._server.serve, ping_interval=None)
    server = websocket_policy_server.WebsocketPolicyServer(policy, host=args.host, port=args.port)
    logging.info("serving %s on %s:%d", args.ckpt, args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
