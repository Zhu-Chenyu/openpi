"""Episode-sequence dataset for MobileBench v1.11 on MagicSim Go2Plus mobile manipulation (prep_magicsim_mm.py).

Same item layout as rmbench_episodes / nav_episodes (collate / training / serving share it):
one item = one whole episode as policy updates every `stride` frames from a random offset
(a multiple of img_every, the frames with a stored image). Per update:

  images       Go2 front camera -> base_0_rgb, head D435 -> left_wrist_0_rgb, Piper wrist D435 ->
               right_wrist_0_rgb (one arm; the slot names are openpi's); data without a front camera
               (prep_mmbench_hf.py): head -> base_0_rgb, left_wrist_0_rgb masked
  prompt       meta prompt, or per episode prompts[ep_prompt] when the data has several tasks
  state        mm_labels.state_vector, quantile-normalised, in the prompt
  actions      UPPER head dims 0-9: commanded EEF position + rot6d + gripper of the next 50 frames
               in the body frame of the update; BASE head dims 0-3: commanded (vx, vy, yaw rate,
               body height)
  motion       executed motion since the previous update: EEF position / rotation change in the
               body frame (0:3, 3:6), base (dx, dy, dyaw) in the previous body frame (6:9),
               gripper change (12), dt (14), first-update flag (15)
  kinematics   reachable-pose library sampled from the demonstrated arm configurations (EEF pose in
               the body frame, as Library in rmbench_episodes but without an FK model: the simulator
               logged the pose of every configuration); Piper parallel gripper; legged base with
               the demonstrations' command limits
  affordance   [NAV, OBJ] in the current body frame (mm_labels.affordance)
  goal         (real Go2Plus v3 data, prep_go2real.py) task target in the current body frame + validity; fm_weight =
               decision_weight on the decision updates, 1 elsewhere (no goal columns: zeros / invalid / 1)
  slow text    frame_phase from phase_labels.npz; group = pen held (logged as an accuracy)
  card swap    (v4 data, prep_go2real.py ep_dir) with probability swap_prob the card frames (< ep_card_until) come from an
               other-colour episode of the same layout: goal_dir (other candidate -> target) is negated, the slow-text labels
               name the other colour, the goal point is not supervised. Teacher forcing: step goal_tf = the episode's TRUE
               [goal_dir, goal_valid] (the recorded actions' target), used instead of the prediction in the goal token on
               swapped episodes and on a tf_prob share of the others (goal_tf_on)
"""

import dataclasses
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rmbench_episodes import collate  # noqa: E402, F401  (same batch format)
from rmbench_episodes import rotvec  # noqa: E402

from openpi.models import pi0_config  # noqa: E402
from openpi.shared import normalize as _normalize  # noqa: E402
from openpi.training import config as _config  # noqa: E402
import openpi.transforms as _transforms  # noqa: E402

UPPER_DIMS = 10  # EEF pos (3) + rot6d (6) + gripper (1)
BASE_DIMS = 4  # vx, vy, yaw rate, body height
STATE_DIMS = 20
ARM_Q = slice(10, 16)  # arm joints in the state vector
QDOT_MAX = 1.0  # rad/s, coarse joint speed for the library cost (as rmbench_episodes)
# [parallel jaw, TCP bias, max opening (m), end effectors, 0...]: Piper gripper, 2 x 35 mm fingers
GRIPPER_DESC = np.array([1.0, 0.0, 0.07, 1, 0, 0, 0, 0], np.float32)


def rot6d_to_mat(x: np.ndarray) -> np.ndarray:
    a, b = x[..., 0:3], x[..., 3:6]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)


def yaw_mat(yaw) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    o, z = np.ones_like(c), np.zeros_like(c)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


# Left/right mirror (v5, real Go2Plus): reflection y -> -y of the body frame.  A rotation R becomes M R M (M = diag(1, -1, 1)),
# so its rot6d columns (a, b) become (a0, -a1, a2, -b0, b1, -b2); Piper joints 1, 4 and 6 change sign (checked with arm_ik's
# FK: the mirrored joints give the mirrored link6 pose to < 0.01 mm); body vy and yaw rate change sign.
ROT6D_MIRROR = np.array([1, -1, 1, -1, 1, -1], np.float32)
STATE_MIRROR = np.concatenate([[1, -1, 1], ROT6D_MIRROR, [1], [-1, 1, 1, -1, 1, -1], [1, -1, -1], [1]]).astype(np.float32)
UPPER_MIRROR = np.concatenate([[1, -1, 1], ROT6D_MIRROR, [1]]).astype(np.float32)
BASE_MIRROR = np.array([1, -1, -1, 1, 1], np.float32)  # vx, vy, yaw rate, height, pitch
Q_MIRROR = STATE_MIRROR[10:16]


def mirror_pose(state, pos, yaw):
    """Mirrored (state [20], world base position, yaw): the world is reflected about its x axis."""
    return state * STATE_MIRROR, np.asarray(pos) * np.array([1.0, -1.0, 1.0])[: len(pos)], -float(yaw)


def mirror_image(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x)[:, ::-1])


@dataclasses.dataclass
class Library:
    """Fixed reachable-pose library: demonstrated arm configurations and their body-frame EEF poses."""

    q: np.ndarray  # [N_W, 6]
    pos: np.ndarray  # [N_W, 3]
    rot: np.ndarray  # [N_W, 3, 3]
    margin: np.ndarray  # [N_W]
    q_lo: np.ndarray  # [6]
    q_hi: np.ndarray

    @classmethod
    def build(cls, state: np.ndarray, n: int = 64, seed: int = 0) -> "Library":
        q_all = state[:, ARM_Q]
        q_lo, q_hi = q_all.min(0), q_all.max(0)
        idx = np.random.default_rng(seed).choice(len(state), n, replace=False)
        q = q_all[idx]
        margin = np.clip((np.minimum(q - q_lo, q_hi - q) / np.maximum(q_hi - q_lo, 1e-6)).min(-1) * 2, 0, 1)
        return cls(q, state[idx, 0:3], rot6d_to_mat(state[idx, 3:9]), margin, q_lo, q_hi)

    def mirrored(self) -> "Library":
        lo, hi = self.q_lo * Q_MIRROR, self.q_hi * Q_MIRROR
        return Library(self.q * Q_MIRROR, self.pos * np.array([1.0, -1.0, 1.0]), self.rot * np.array([1.0, -1.0, 1.0])[:, None] *
                       np.array([1.0, -1.0, 1.0])[None, :], self.margin, np.minimum(lo, hi), np.maximum(lo, hi))  # fmt: skip

    def cost(self, state: np.ndarray) -> np.ndarray:
        return np.abs(self.q - state[ARM_Q]).max(-1) / QDOT_MAX

    def save(self, path: str):
        np.savez(path, **dataclasses.asdict(self))

    @classmethod
    def load(cls, path: str) -> "Library":
        d = np.load(path)
        return cls(**{f.name: d[f.name] for f in dataclasses.fields(cls)})


class MMInputs(_transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        if "front" in data:
            image = {"base_0_rgb": data["front"], "left_wrist_0_rgb": data["head"], "right_wrist_0_rgb": data["wrist"]}
            mask = {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.True_}
        else:  # head + wrist only
            image = {"base_0_rgb": data["head"], "left_wrist_0_rgb": np.zeros_like(data["head"]), "right_wrist_0_rgb": data["wrist"]}
            mask = {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.False_, "right_wrist_0_rgb": np.True_}
        out = {
            "image": image,
            "image_mask": mask,
            "state": np.asarray(data["state"], np.float32),
            "prompt": data["prompt"],
        }
        if "actions" in data:
            out["actions"] = np.asarray(data["actions"], np.float32)
        return out


def frame_transform(assets_dir: str):
    stats = _normalize.load(assets_dir)
    model_tf = _config.ModelTransformFactory()(pi0_config.Pi0Config(pi05=True))
    return _transforms.compose([MMInputs(), _transforms.Normalize(stats, use_quantiles=True), *model_tf.inputs]), stats


def unnormalize_actions(upper: np.ndarray, base: np.ndarray, stats) -> tuple[np.ndarray, np.ndarray]:
    """Head outputs (normalised) -> raw upper [H, 10] and base [H, 4]."""
    q01, q99 = np.asarray(stats["actions"].q01), np.asarray(stats["actions"].q99)
    nb = len(q01) - UPPER_DIMS  # 4 (sim) or 5 (real Go2Plus: + pitch, prep_go2real.py)
    x = np.concatenate([np.asarray(upper)[:, :UPPER_DIMS], np.asarray(base)[:, :nb]], 1)
    x = (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
    return x[:, :UPPER_DIMS], x[:, UPPER_DIMS:]


def base_desc(base_cmd: np.ndarray) -> np.ndarray:
    lim = np.abs(base_cmd[:, :3]).max(0)
    return np.array([0.0, 1.0, 1.0, 1.0, lim[0], lim[1], lim[2], 1.0], np.float32)


def upper_chunk(m: dict, s0: int, n: int, t: int, horizon: int) -> np.ndarray:
    """Commanded EEF pose + gripper of frames t..t+H-1 in the body frame of frame t (episode-local t)."""
    k = s0 + np.clip(np.arange(t, t + horizon), 0, n - 1)
    rt = yaw_mat(float(m["yaw"][s0 + t]))
    p = (m["eef_cmd_pos"][k] - m["pos"][s0 + t]) @ rt
    r = rt.T @ rot6d_to_mat(m["eef_cmd_rot6d"][k])
    return np.concatenate([p, r[..., :, 0], r[..., :, 1], m["grip_cmd"][k, None]], 1).astype(np.float32)


def step_inputs(state, base_pos, base_yaw, prev, dt: float, lib: Library, state_norm, cfg, desc) -> dict:
    """Online inputs of ONE update. state: raw state vector; prev: (state, pos, yaw) of the previous update or None."""
    xi = np.zeros(cfg.exec_dim, np.float32)
    if prev is not None:
        ps, ppos, pyaw = prev
        xi[0:3] = state[0:3] - ps[0:3]
        xi[3:6] = rotvec(rot6d_to_mat(ps[3:9]).T @ rot6d_to_mat(state[3:9]))
        c, s = np.cos(pyaw), np.sin(pyaw)
        d = np.asarray(base_pos[:2]) - np.asarray(ppos[:2])
        xi[6:8] = [c * d[0] + s * d[1], -s * d[0] + c * d[1]]
        xi[8] = (base_yaw - pyaw + np.pi) % (2 * np.pi) - np.pi
        xi[12] = state[9] - ps[9]
        xi[14] = dt
    else:
        xi[15] = 1.0
    state_mask = np.zeros(cfg.state_dim, bool)
    state_mask[:STATE_DIMS] = True
    return {
        "state": state_norm[: cfg.state_dim].astype(np.float32),
        "state_mask": state_mask,
        "exec_increment": xi,
        "exec_mask": np.ones(cfg.exec_dim, bool),
        "dt": np.float32(dt if prev is not None else 0.0),
        "gripper_desc": GRIPPER_DESC,
        "base_desc": desc,
        "eef_pos": state[None, 0:3].astype(np.float32),
        "eef_rot": rot6d_to_mat(state[3:9])[None].astype(np.float32),
        "lib_pos": lib.pos.astype(np.float32),
        "lib_rot": lib.rot.astype(np.float32),
        "lib_cost": lib.cost(state).astype(np.float32),
        "lib_margin": lib.margin.astype(np.float32),
        "ws_mask": np.ones(len(lib.q), bool),
        "lib_ee": np.zeros(len(lib.q), np.int64),
        "ee_mask": np.ones(1, bool),
        "new_episode": np.bool_(prev is None),
    }


class MMEpisodeSequences(torch.utils.data.Dataset):
    def __init__(self, data_dir: str, frame_transform, cfg, lib: Library, *, stride: int = 50, horizon: int = 50,
                 train: bool = True, decision_weight: float = 1.0, swap_prob: float = 0.0, tf_prob: float = 0.0,
                 mirror: bool = False, latch_n: int = 3):  # fmt: skip
        self.dir = data_dir
        self.meta = dict(np.load(f"{data_dir}/meta.npz"))
        self.tf, self.cfg, self.lib = frame_transform, cfg, lib
        self.stride, self.horizon, self.train = stride, horizon, train
        self.decision_weight = decision_weight
        self.img_every = int(self.meta["img_every"])
        if stride % self.img_every:
            raise ValueError(f"stride {stride} is not a multiple of the stored image interval {self.img_every}")
        self.prompt = str(self.meta["prompt"])
        self.ep_prompt = ([str(self.meta["prompts"][j]) for j in self.meta["ep_prompt"]] if "ep_prompt" in self.meta
                          else [self.prompt] * len(self.meta["ep_index"]))  # fmt: skip
        self.ep_task = [str(t) for t in self.meta["ep_task"]] if "ep_task" in self.meta else ["magicsim_mm"] * len(self.meta["ep_index"])
        self.cams = [k for k in ("front", "wrist", "head") if os.path.exists(f"{data_dir}/images_{k}.npy")]
        self.dt = stride / float(self.meta["fps"])
        self.desc = base_desc(self.meta["base_cmd"])
        self.base_dims = int(self.meta["base_cmd"].shape[1])  # BASE_DIMS, or 5 for real data (+ pitch)
        pl = np.load(f"{data_dir}/phase_labels.npz")
        self.phase_frame, self.phase_text = pl["frame_phase"], pl["text_emb"]
        self.phase_texts = [str(t) for t in pl["texts"]]
        self.phase_group = pl["group"]
        self.swap_id = pl["swap_id"] if "swap_id" in pl else None
        self.swap_prob, self.tf_prob = swap_prob, tf_prob
        self.mirror, self.latch_n = mirror, latch_n
        self.lib_m = lib.mirrored() if mirror else None
        if mirror and "ep_dir" not in self.meta:
            raise ValueError(f"mirror needs prep_go2real.py v4 data (ep_dir): {data_dir}")
        m = self.meta
        self.donors = [[] for _ in range(len(m["ep_index"]))]
        if "ep_dir" in m and self.swap_id is not None:
            for i in range(len(m["ep_index"])):
                if not m["ep_dir_known"][i]:
                    continue
                other = [j for j in range(len(m["ep_index"])) if m["ep_card"][j] != m["ep_card"][i]]
                same = [j for j in other if m["ep_layout"][j] == m["ep_layout"][i]]
                self.donors[i] = same or [j for j in other if str(m["source"][j]).split("/")[0] == str(m["source"][i]).split("/")[0]]
        elif swap_prob > 0:
            raise ValueError(f"swap_prob > 0 needs prep_go2real.py v4 data (ep_dir, swap_id): {data_dir}")
        self._img = None

    def __len__(self):
        return len(self.meta["ep_index"])

    def __getitem__(self, i: int) -> dict:
        m = self.meta
        s0, n = int(m["ep_start"][i]), int(m["ep_len"][i])
        if self._img is None:  # opened lazily so every DataLoader worker has its own handle
            self._img = {k: np.load(f"{self.dir}/images_{k}.npy", mmap_mode="r") for k in self.cams}
        off = self.img_every * np.random.randint(self.stride // self.img_every) if self.train else 0
        frames = np.arange(off, n, self.stride)
        donor = None
        if self.train and self.donors[i] and np.random.rand() < self.swap_prob:
            donor = int(np.random.choice(self.donors[i]))
            d0, dn, du = int(m["ep_start"][donor]), int(m["ep_len"][donor]), int(m["ep_card_until"][donor])
        tf_on = donor is not None or (self.train and np.random.rand() < self.tf_prob)
        # v5 goal frame: from the update after the latch_n-th valid one, episodes whose target is on the RIGHT of the other
        # candidate are mirrored (images, state, motion, actions, points), so after the latch the target is always on the left;
        # the server latches the side from the goal head's first latch_n valid updates and mirrors the same way
        side, j0 = 0.0, len(frames)
        if self.mirror and m["ep_dir_known"][i] and abs(float(m["ep_dir"][i][1])) > 0.3:
            side = float(np.sign(m["ep_dir"][i][1]))
            vidx = np.flatnonzero(m["goal_valid"][s0 + frames])
            if len(vidx) >= self.latch_n:
                j0 = int(vidx[self.latch_n - 1]) + 1
        active = np.arange(len(frames)) >= j0
        flip = active & (side < 0)
        obs, steps, base = [], [], []
        prev = None
        for j, t in enumerate(frames):
            row = int(m["img_row"][s0 + t])
            if donor is not None and t < int(m["ep_card_until"][i]):  # card swap: the other colour's card frames
                td = min(int(t), du - 1, dn - 1) // self.img_every * self.img_every
                row = int(m["img_row"][d0 + td])
            chunk = np.clip(np.arange(t, t + self.horizon), 0, n - 1)
            acts = np.concatenate([upper_chunk(m, s0, n, int(t), self.horizon), m["base_cmd"][s0 + chunk]], 1)
            raw = m["state"][s0 + t]
            pos, yaw = m["pos"][s0 + t], float(m["yaw"][s0 + t])
            imgs = {k: v[row] for k, v in self._img.items()}
            raw_in, pos_in, yaw_in, prev_in, lib = raw, pos, yaw, prev, self.lib
            if flip[j]:
                imgs = {k: mirror_image(v) for k, v in imgs.items()}
                acts = acts.copy()
                acts[:, :UPPER_DIMS] *= UPPER_MIRROR
                acts[:, UPPER_DIMS:] *= BASE_MIRROR[: acts.shape[1] - UPPER_DIMS]
                raw_in, pos_in, yaw_in = mirror_pose(raw, pos, yaw)
                prev_in = None if prev is None else mirror_pose(*prev)
                lib = self.lib_m
            d = self.tf({**imgs, "state": raw_in, "actions": acts, "prompt": self.ep_prompt[i]})
            b = np.zeros_like(d["actions"])
            b[:, : self.base_dims] = d["actions"][:, UPPER_DIMS : UPPER_DIMS + self.base_dims]
            d["actions"][:, UPPER_DIMS:] = 0.0
            base.append(b)
            obs.append(d)
            steps.append(step_inputs(raw_in, pos_in, yaw_in, prev_in, self.dt, lib, np.asarray(d["state"]), self.cfg, self.desc))
            if "ep_dir" in m:  # teacher-forced goal token: the TRUE target of the recorded actions
                gv = float(m["goal_valid"][s0 + t])
                steps[-1]["goal_tf"] = np.array([*(m["ep_dir"][i] * m["ep_dir_known"][i]), gv], np.float32)
                steps[-1]["goal_tf_on"] = np.bool_(tf_on)
                if active[j]:  # after the latch: the latched direction in the goal frame (target on the left), valid
                    dx, dy = (float(v) for v in m["ep_dir"][i])
                    steps[-1]["goal_tf"] = np.array([dx, abs(dy), 1.0], np.float32)
                    steps[-1]["goal_tf_on"] = np.True_
            prev = (raw, pos, yaw)
        u = len(frames)
        ph = self.phase_frame[s0 + frames]
        if donor is not None:
            ph = np.where(ph >= 0, self.swap_id[np.maximum(ph, 0)], ph)
        aff = m["aff_point"][s0 + frames].astype(np.float32)
        aff[flip, ..., 1] *= -1
        labels = {
            "aff_point": aff,
            "aff_present": np.ones((u, 2), bool),
            "aff_use_valid": m["aff_use_valid"][s0 + frames],
            "aff_obs_valid": m["aff_use_valid"][s0 + frames],  # unused by v1.11 (layout parity)
            "phase_id": np.maximum(ph, 0),
            "phase_present": ph >= 0,
        }
        if "goal_point" in m:
            labels["goal_point"] = m["goal_point"][s0 + frames].astype(np.float32)
            labels["goal_point"][flip, 1] *= -1
            labels["goal_valid"] = m["goal_valid"][s0 + frames].astype(bool)
            labels["fm_weight"] = np.where(m["decision"][s0 + frames], self.decision_weight, 1.0).astype(np.float32)
            labels["goal_pt_mask"] = labels["goal_valid"] & (donor is None)
        else:
            labels["goal_point"] = np.zeros((u, 3), np.float32)
            labels["goal_valid"] = np.zeros(u, bool)
            labels["fm_weight"] = np.ones(u, np.float32)
            labels["goal_pt_mask"] = np.zeros(u, bool)
        if "ep_dir" in m:
            sign = -1.0 if donor is not None else 1.0
            labels["goal_dir"] = np.tile(sign * m["ep_dir"][i], (u, 1)).astype(np.float32)
            labels["goal_dir_known"] = labels["goal_valid"] & bool(m["ep_dir_known"][i]) & ~active  # decided: no loss after the latch
            labels["swapped"] = np.full(u, donor is not None)
            labels["mirrored"] = flip
        return {
            "obs": obs,
            "base_actions": np.stack(base),
            "step": {k: np.stack([s[k] for s in steps]) for k in steps[0]},
            "labels": labels,
            "episode": int(m["ep_index"][i]),
            "task": self.ep_task[i],
        }
