"""Copy a few episodes of a prepared MobileBench data dir (prep_mmbench_hf.py layout) into a small dir of the same layout.

    python subset_mm.py <src dir> <dst dir> --tasks N051,N052,N053,N058 --per_task 10
"""

import argparse
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--per_task", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    m = dict(np.load(f"{args.src}/meta.npz"))
    pl = dict(np.load(f"{args.src}/phase_labels.npz"))
    task = np.array([str(t) for t in m["ep_task"]])
    eps = np.concatenate([np.where(task == t)[0][: args.per_task] for t in args.tasks.split(",")])
    n_frames = len(m["state"])
    frames = np.concatenate([np.arange(m["ep_start"][e], m["ep_start"][e] + m["ep_len"][e]) for e in eps])
    every = int(m["img_every"])
    # image rows of the kept episodes, in order: every `every`-th frame of each episode
    rows = np.concatenate([m["img_row"][m["ep_start"][e] + np.arange(0, m["ep_len"][e], every)] for e in eps])
    out = {}
    for k, v in m.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n_frames:
            out[k] = v[frames]
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(task):
            out[k] = v[eps]
        else:
            out[k] = v
    lens = m["ep_len"][eps]
    out["ep_start"] = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(m["ep_start"].dtype)
    out["ep_index"] = np.arange(len(eps))
    out["src_ep"] = eps
    # new image row of every kept frame: rows were written per episode at its every-th frames
    img_row, r0 = [], 0
    for n in lens:
        row = np.full(n, -1)
        keep = np.arange(0, n, every)
        row[keep] = r0 + np.arange(len(keep))
        img_row.append(row)
        r0 += len(keep)
    out["img_row"] = np.concatenate(img_row).astype(m["img_row"].dtype)
    np.savez(f"{args.dst}/meta.npz", **out)
    pl_out = {k: (v[frames] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n_frames else v) for k, v in pl.items()}
    np.savez(f"{args.dst}/phase_labels.npz", **pl_out)
    for cam in ("head", "wrist", "front"):
        if os.path.exists(f"{args.src}/images_{cam}.npy"):
            src = np.load(f"{args.src}/images_{cam}.npy", mmap_mode="r")
            np.save(f"{args.dst}/images_{cam}.npy", np.ascontiguousarray(src[rows]))
    if os.path.isdir(f"{args.src}/assets"):
        shutil.copytree(f"{args.src}/assets", f"{args.dst}/assets", dirs_exist_ok=True)
    print(f"{len(eps)} episodes, {len(frames)} frames, {len(rows)} image rows -> {args.dst}")


if __name__ == "__main__":
    main()
