"""Labels for Go2Plus (go2_arm) episodes of prlq/mobilemanipbench-data: any task of the benchmark.

Same MagicSim recorder and robot as C2-05 (mm_labels), with these differences:
  - lerobot rows are 25 fps = every 2nd control step; sim_info has every control step and is matched
    to the rows by sim_step_idx
  - head + wrist cameras only
  - any number of grasps, and the episode may end while holding (tool use, pulling a cord, ...)
  - the objects are whatever the task scene logs as obj__object_pose.*

Per frame:
  holds        commanded-gripper-closed segments [t_grasp, t_end) (t_end = the release, or the episode end)
  hold object  the obj__object_pose body that moves most while held; none moving 5 cm (a knob, a cord
               handle, ...) -> "handle", located at the EEF
  phase        from the planner stage (NavTo or arm motion), the holds and their order -- logged state:
                 observe   before the last NavTo ahead of the first grasp (memory tasks watch the scene there)
                 walk_to   NavTo towards the next grasp       reach    arm motion towards the next grasp
                 carry     NavTo while holding                handle   arm motion while holding
                 finish    after the last release
  text         one canonical sentence per (phase, object, completed holds), so phases that look alike
               on camera differ in what the slow memory must carry
  NAV / OBJ    NAV = base position at the next grasp, then at the end of the current hold (the stance
               where the held object is released or used), invalid after the last release; OBJ = the
               next object to grasp until it is grasped, then where it is at the end of the hold
"""

import json
import os

import numpy as np
import pyarrow.parquet as pq

import mm_labels as L

FPS = 25
ARM_Q = L.ARM_Q
COLORS = {"red", "blue", "green", "orange", "yellow", "white", "black", "purple", "pink", "gray", "grey", "brown"}
MIN_MOVE = 0.05  # m an object must move while held to count as the held object
GROUP = {"observe": 0, "walk_to": 0, "reach": 0, "carry": 1, "handle": 1, "finish": 0}  # 1 = holding


def noun(key: str) -> str:
    """obj__object_pose.tray_red -> 'red tray'; pen_s0 -> 'pen s0'."""
    w = key.split(".", 1)[1].split("_")
    if len(w) > 1 and w[-1].lower() in COLORS:
        w = [w[-1], *w[:-1]]
    return " ".join(w).lower()


def find_episodes(roots: list[str], robot: str = "go2_arm") -> list[tuple[str, int, int]]:
    """(run dir, lerobot episode index, trajectory id) of every completed episode of `robot`, sorted."""
    out = []
    for root in roots:
        for dirpath, dirnames, _ in os.walk(root):
            if "lerobot_v21" not in dirnames or f"/{robot}/" not in f"{dirpath}/":
                continue
            lr = f"{dirpath}/lerobot_v21"
            if not os.path.exists(f"{lr}/meta/episodes.jsonl"):  # partial download
                continue
            for line in open(f"{lr}/meta/episodes.jsonl"):
                e = json.loads(line)["episode_index"]
                extra = f"{lr}/meta/extra/episode_{e:06d}.json"
                if not os.path.exists(extra):
                    continue
                tid = json.load(open(extra))["trajectory_id"]
                if os.path.exists(f"{dirpath}/completed/{tid}.json"):
                    out.append((dirpath, e, tid))
    return sorted(out)


def load(run: str, episode_index: int, tid: int) -> dict:
    lr = f"{run}/lerobot_v21"
    d = pq.read_table(f"{lr}/data/chunk-000/episode_{episode_index:06d}.parquet").to_pydict()
    s = np.load(f"{run}/sim_info/{tid}/sim_states.npz", allow_pickle=True)
    step = np.asarray(d["sim_step_idx"]).ravel()
    k = np.searchsorted(s["sim_step_idx"], step)
    m = len(s["sim_step_idx"])
    if (k >= m).any() or (s["sim_step_idx"][np.minimum(k, m - 1)] != step).any():
        raise ValueError("lerobot sim_step_idx not all in sim_info")
    n = len(step)
    act = np.array(d["action"], np.float32)
    state = np.array(d["observation.state"], np.float32)
    if not (np.isfinite(act).all() and np.isfinite(state).all()):
        raise ValueError("non-finite action / state")
    stages, last = [], ""
    for c in d["collect_info"]:
        g = (json.loads(c) if c else {}).get("global_planner_info") or {}
        last = g.get("type") or last
        stages.append(last)
    tasks = {json.loads(x)["task_index"]: json.loads(x)["task"] for x in open(f"{lr}/meta/tasks.jsonl")}
    base_q = s["robot__Go2Plus__base_quat"][k]
    return {
        "n": n,
        "pos": s["robot__Go2Plus__base_pos"][k].astype(np.float64),
        "yaw": L.yaw_of(base_q),
        "eef_pos": s["robot__Go2Plus__eef_pos"][k].astype(np.float64),
        "eef_rot": L.quat_to_mat(s["robot__Go2Plus__eef_quat"][k].astype(np.float64)),
        "arm_q": s["robot__Go2Plus__joint_pos"][k][:, ARM_Q].astype(np.float32),
        "grip": np.abs(state[:, 24:26]).mean(1),  # finger opening; this recorder logs it negative
        "base_cmd": act[:, :4],
        "eef_cmd_pos": act[:, 4:7].astype(np.float64),
        "eef_cmd_rot": L.quat_to_mat(act[:, 7:11].astype(np.float64)),
        "grip_cmd": act[:, 11],
        "objects": {key: s[key][k, :3].astype(np.float64) for key in s.keys() if key.startswith("obj__object_pose.")},
        "stage": np.array(stages),
        "prompt": tasks[int(np.asarray(d["task_index"]).ravel()[0])],
    }


def holds(ep: dict) -> list[tuple[int, int, str | None]]:
    """[(t_grasp, t_end, object key or None)] of the commanded-closed gripper segments."""
    g = ep["grip_cmd"] > 0.5
    edges = np.flatnonzero(np.diff(np.r_[0, g.astype(int), 0]))
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        moved = {key: float(np.linalg.norm(p[b - 1] - p[a])) for key, p in ep["objects"].items()}
        key = max(moved, key=moved.get) if moved else None
        out.append((int(a), int(b), key if key is not None and moved[key] >= MIN_MOVE else None))
    if not out:
        raise ValueError("the gripper never closes")
    return out


def _name(key: str | None) -> str:
    return noun(key) if key else "handle"


def phases(ep: dict) -> tuple[list[str], list[str]]:
    """Per-frame phase name and canonical text."""
    n, hs = ep["n"], holds(ep)
    nav = ep["stage"] == "NavTo"
    t0 = hs[0][0]
    # start of the last NavTo run before the first grasp: earlier blocks are for looking at the scene
    nav_before = np.flatnonzero(nav[:t0])
    obs_end = 0
    if len(nav_before):
        obs_end = int(nav_before[-1])
        while obs_end > 0 and nav[obs_end - 1]:
            obs_end -= 1
    names, texts = [], []
    for t in range(n):
        done = [h for h in hs if h[1] <= t]
        hist = ", ".join(f"used the {_name(h[2])}" for h in done) or "nothing"
        cur = next((h for h in hs if h[0] <= t < h[1]), None)
        nxt = next((h for h in hs if h[0] > t), None)
        if cur is not None:
            o = _name(cur[2])
            p, x = ("carry", f"Carrying the {o} in the gripper") if nav[t] else ("handle", f"Holding the {o} and working with it")
        elif nxt is not None:
            o = _name(nxt[2])
            if not done and t < obs_end:
                p, x = "observe", "Looking at the scene before acting; the gripper is empty"
            elif nav[t]:
                p, x = "walk_to", f"Walking to the {o}; the gripper is empty"
            else:
                p, x = "reach", f"Reaching for the {o}; the gripper is empty"
        else:
            p, x = "finish", f"Released the {_name(done[-1][2])}; the gripper is empty"
        names.append(p)
        texts.append(f"{x}; done so far: {hist}.")
    return names, texts


def affordance(ep: dict) -> tuple[np.ndarray, np.ndarray]:
    """NAV / OBJ points in the body frame [n, 2, 3] and use-validity [n, 2]."""
    n, hs = ep["n"], holds(ep)

    def where(h, t):  # position of a hold's object at frame t (the EEF for a fixture handle)
        return ep["objects"][h[2]][t] if h[2] else ep["eef_pos"][t]

    nav_w, obj_w, valid = np.zeros((n, 3)), np.zeros((n, 3)), np.ones((n, 2), bool)
    for t in range(n):
        cur = next((h for h in hs if h[0] <= t < h[1]), None)
        nxt = next((h for h in hs if h[0] > t), None)
        if cur is not None:
            nav_w[t], obj_w[t] = ep["pos"][cur[1] - 1], where(cur, cur[1] - 1)
        elif nxt is not None:
            nav_w[t], obj_w[t] = ep["pos"][nxt[0]], where(nxt, t)
        else:
            last = hs[-1]
            nav_w[t], obj_w[t], valid[t, 0] = ep["pos"][t], where(last, last[1] - 1), False
    nav_w[:, 2] = ep["pos"][:, 2]  # a stop point on the floor plane of the base
    pts = np.stack([L.to_body(ep["pos"], ep["yaw"], nav_w), L.to_body(ep["pos"], ep["yaw"], obj_w)], 1)
    return pts.astype(np.float32), valid


def body_velocity(ep: dict) -> np.ndarray:
    v = np.gradient(ep["pos"][:, :2], axis=0) * FPS
    w = np.gradient(np.unwrap(ep["yaw"])) * FPS
    c, s = np.cos(ep["yaw"]), np.sin(ep["yaw"])
    return np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], w], 1).astype(np.float32)


def state_vector(ep: dict) -> np.ndarray:
    """As mm_labels.state_vector (same 20 dims), with the body velocity at this data's frame rate."""
    t = np.arange(ep["n"])
    p, r = L.eef_body(ep, ep["eef_pos"], ep["eef_rot"], t)
    return np.concatenate([p, L.rot6d(r), ep["grip"][:, None], ep["arm_q"], body_velocity(ep), ep["pos"][:, 2:3]], 1).astype(np.float32)
