"""LeRobot v2.0 dataset for the plain pi0.5 baseline on the real Go2Plus data, from a prep_go2real.py dir (same episodes, same
held-out split, same 224x224 images as the MobileBench runs).

    python make_lerobot_go2real.py <prep dir> <out root> [--ffmpeg ffmpeg]

Per 25 Hz frame:
  observation.state  [20]  prep_go2real's state (gripper point + rot6d + gripper stroke, arm q, cmd vx / vy + gyro z, height)
  action             [15]  commanded gripper point [3] + rot6d [6] in the CURRENT body frame (= the arm server's tcp_cmd), gripper
                           command (1 = closed), base command [vx, vy, yaw rate, height, pitch]
  observation.images.{front,head,wrist}  the prep's 224x224 rows (Go2 front camera, body D435i, wrist D435), one row per 5 frames
                           (5 Hz, as the MobileBench runs see them), held for the frames in between; h264 at 25 fps
openpi's chunk = action[t : t + 50] (2 s): unlike MobileBench (all rows in the body frame of the update), each row is in the
body frame of its own time -- a standard per-frame action, executed directly by the robot's arm server.
"""

import argparse
import json
import os
import subprocess

import numpy as np
import pandas as pd

CAMS = {"front": "observation.images.front", "head": "observation.images.head", "wrist": "observation.images.wrist"}
STATE_NAMES = ["tcp_x", "tcp_y", "tcp_z", *[f"tcp_rot6d_{i}" for i in range(6)], "gripper_stroke_half", *[f"arm_q{i}" for i in range(6)],
               "cmd_vx", "cmd_vy", "gyro_z", "height"]  # fmt: skip
ACTION_NAMES = ["tcp_cmd_x", "tcp_cmd_y", "tcp_cmd_z", *[f"tcp_cmd_rot6d_{i}" for i in range(6)], "grip_closed",
                "base_vx", "base_vy", "base_yaw_rate", "base_height", "base_pitch"]  # fmt: skip


def yaw_mat(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    o, z = np.ones_like(c), np.zeros_like(c)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def rot6d_to_mat(r6):
    a, b = r6[..., 0:3], r6[..., 3:6]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], -1)


def encode(frames, path, fps, ffmpeg):
    n, h, w, _ = frames.shape
    cmd = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "2", "-crf", "18", path]  # fmt: skip
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)


def stats(x):
    return {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "min": x.min(0).tolist(), "max": x.max(0).tolist(),
            "q01": np.quantile(x, 0.01, 0).tolist(), "q99": np.quantile(x, 0.99, 0).tolist()}  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prep")
    ap.add_argument("out")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()
    m = np.load(f"{a.prep}/meta.npz")
    fps, task = int(m["fps"]), str(m["prompt"])
    # actions in the body frame of each frame
    rz = yaw_mat(m["yaw"].astype(np.float64))
    tcp_cmd = np.einsum("nji,nj->ni", rz, m["eef_cmd_pos"] - m["pos"])
    rot = np.transpose(rz, (0, 2, 1)) @ rot6d_to_mat(m["eef_cmd_rot6d"].astype(np.float64))
    rot6d = np.concatenate([rot[..., :, 0], rot[..., :, 1]], -1)
    action = np.concatenate([tcp_cmd, rot6d, m["grip_cmd"][:, None], m["base_cmd"]], 1).astype(np.float32)
    state = m["state"].astype(np.float32)
    # sanity: the commanded point in the current body frame stays near the measured one (state[:, :3]) on average
    print(f"|tcp_cmd - tcp| median {np.median(np.linalg.norm(tcp_cmd - state[:, :3], axis=1)) * 100:.1f} cm", flush=True)
    imgs = {c: np.load(f"{a.prep}/images_{c}.npy", mmap_mode="r") for c in CAMS}

    data_dir = f"{a.out}/data/chunk-000"
    vid_dirs = {c: f"{a.out}/videos/chunk-000/{k}" for c, k in CAMS.items()}
    for d in [data_dir, *vid_dirs.values(), f"{a.out}/meta"]:
        os.makedirs(d, exist_ok=True)
    episodes, index = [], 0
    for ep, (s0, n) in enumerate(zip(m["ep_start"], m["ep_len"])):
        s0, n = int(s0), int(n)
        sl = slice(s0, s0 + n)
        pd.DataFrame({
            "observation.state": list(state[sl]), "action": list(action[sl]),
            "timestamp": (np.arange(n) / fps).astype(np.float32), "frame_index": np.arange(n, dtype=np.int64),
            "episode_index": np.full(n, ep, np.int64), "index": np.arange(index, index + n, dtype=np.int64),
            "task_index": np.zeros(n, np.int64),
        }).to_parquet(f"{data_dir}/episode_{ep:06d}.parquet")  # fmt: skip
        rows = m["img_row"][sl]
        for c in CAMS:
            encode(np.asarray(imgs[c][rows]), f"{vid_dirs[c]}/episode_{ep:06d}.mp4", fps, a.ffmpeg)
        episodes.append({"episode_index": ep, "tasks": [task], "length": n})
        index += n
        print(f"episode {ep + 1}/{len(m['ep_len'])}: {n} frames", flush=True)

    vid = {"dtype": "video", "shape": [224, 224, 3], "names": ["height", "width", "channel"],
           "info": {"video.fps": float(fps), "video.height": 224, "video.width": 224, "video.channels": 3, "video.codec": "h264",
                    "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}}  # fmt: skip
    one = lambda dt: {"dtype": dt, "shape": [1], "names": None}  # noqa: E731
    info = {"codebase_version": "v2.0", "robot_type": "go2plus_piper", "total_episodes": len(episodes), "total_frames": index,
            "total_tasks": 1, "total_videos": len(episodes) * len(CAMS), "total_chunks": 1, "chunks_size": 1000, "fps": fps,
            "splits": {"train": f"0:{len(episodes)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": {"observation.state": {"dtype": "float32", "shape": [20], "names": STATE_NAMES},
                         "action": {"dtype": "float32", "shape": [15], "names": ACTION_NAMES},
                         **{k: vid for k in CAMS.values()}, "timestamp": one("float32"), "frame_index": one("int64"),
                         "episode_index": one("int64"), "index": one("int64"), "task_index": one("int64")}}  # fmt: skip
    json.dump(info, open(f"{a.out}/meta/info.json", "w"), indent=4)
    with open(f"{a.out}/meta/episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in episodes)
    with open(f"{a.out}/meta/tasks.jsonl", "w") as f:
        f.write(json.dumps({"task_index": 0, "task": task}) + "\n")
    ts = np.concatenate([np.arange(e["length"]) / fps for e in episodes])[:, None]
    json.dump({"action": stats(action), "observation.state": stats(state), "timestamp": stats(ts)}, open(f"{a.out}/meta/stats.json", "w"))
    print(f"{a.out}: {len(episodes)} episodes, {index} frames, task {task!r}")


if __name__ == "__main__":
    main()
