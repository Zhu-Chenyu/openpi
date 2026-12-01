"""Prepare prlq/mobilemanipbench-data Go2Plus episodes (all tasks) for MobileBench v1.11 training.

    python scripts/mobilebench/prep_mmbench_hf.py <out dir> <dataset root> [--robot go2_arm] [--procs 16]

Every completed lerobot_v21 run of the robot below the root is used (mmbench_labels.find_episodes).
Same output layout as prep_magicsim_mm.py (mm_episodes reads both), except:
  images_{head,wrist}.npy  uint8 [M, 224, 224, 3], every IMG_EVERY-th 25 fps frame (no front camera)
  meta.npz                 also prompts (the task instructions), ep_prompt [episodes] into prompts,
                           ep_task [episodes] (benchmark task id, e.g. N021); fps = 25
  phase_labels.npz         texts = the distinct mmbench_labels sentences; group = holding

Pass 1 labels every episode (parquet + sim_info) and drops those that fail; pass 2 decodes the videos
straight into the preallocated image arrays at each episode's rows.
"""

import argparse
import collections
import multiprocessing as mp
import os
import sys

import av
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate_phases  # noqa: E402
import mm_labels  # noqa: E402
import mmbench_labels as L  # noqa: E402

from openpi.shared import image_tools  # noqa: E402
from openpi.shared import normalize as _normalize  # noqa: E402

CAMS = ("head", "wrist")
IMG_EVERY = 5  # images at 5 Hz; training strides are multiples of this
HORIZON = 50


def label(job):
    run, e, tid = job
    try:
        for cam in CAMS:  # a partial download can lack a video
            if not os.path.exists(f"{run}/lerobot_v21/videos/chunk-000/observation.images.{cam}/episode_{e:06d}.mp4"):
                raise ValueError(f"no {cam} video")
        ep = L.load(run, e, tid)
        names, texts = L.phases(ep)
        pts, valid = L.affordance(ep)
        hs = L.holds(ep)
    except (ValueError, KeyError) as err:
        return job, f"{type(err).__name__}: {err}"
    n = ep["n"]
    keep = np.arange(0, n, IMG_EVERY)
    chunks = [np.concatenate([mm_labels.upper_chunk(ep, int(t), HORIZON), ep["base_cmd"][np.clip(np.arange(t, t + HORIZON), 0, n - 1)]], 1)
              for t in keep]  # fmt: skip
    cols = {
        "state": L.state_vector(ep), "base_cmd": ep["base_cmd"], "eef_cmd_pos": ep["eef_cmd_pos"].astype(np.float32),
        "eef_cmd_rot6d": mm_labels.rot6d(ep["eef_cmd_rot"]).astype(np.float32), "grip_cmd": ep["grip_cmd"],
        "pos": ep["pos"].astype(np.float32), "yaw": ep["yaw"].astype(np.float32), "aff_point": pts, "aff_use_valid": valid,
    }  # fmt: skip
    return job, {"n": n, "cols": cols, "names": names, "texts": texts, "prompt": ep["prompt"], "chunks": np.stack(chunks),
                 "holds": [(a, b, L._name(k)) for a, b, k in hs]}  # fmt: skip


def decode(path: str, keep: np.ndarray) -> np.ndarray:
    """Frames `keep` of a video, resized with padding to 224x224 (as prep_magicsim_mm.decode)."""
    want, frames = set(keep.tolist()), {}
    with av.open(path) as con:
        for i, fr in enumerate(con.decode(video=0)):
            if i in want:
                frames[i] = fr.to_ndarray(format="rgb24")
    last = frames[max(frames)]
    x = np.stack([frames.get(i, last) for i in keep])  # hold the last frame if the video is short
    return image_tools.resize_with_pad_torch(torch.from_numpy(x), 224, 224).numpy().astype(np.uint8)


def fill(args):
    out, (run, e, _), n, row0 = args
    torch.set_num_threads(1)
    keep = np.arange(0, n, IMG_EVERY)
    for cam in CAMS:
        img = np.load(f"{out}/images_{cam}.npy", mmap_mode="r+")
        img[row0 : row0 + len(keep)] = decode(f"{run}/lerobot_v21/videos/chunk-000/observation.images.{cam}/episode_{e:06d}.mp4", keep)
        img.flush()
        del img
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("root", nargs="+")
    ap.add_argument("--robot", default="go2_arm")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--texts_from", default=None,
                    help="phase_labels.npz of another prepared dir: reuse its sentence table (ids, embeddings, groups) so both dirs can train together")
    ap.add_argument("--task_suffix", default="", help="appended to ep_task (e.g. 'r' -> N051r), so --task_shares can weight this dir apart")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    eps = L.find_episodes(args.root, args.robot)
    print(f"{len(eps)} completed {args.robot} episodes", flush=True)

    with mp.Pool(args.procs) as pool:
        res = pool.map(label, eps, chunksize=4)
    kept = []
    for job, r in res:
        if isinstance(r, str):
            print(f"skip {job[0]} #{job[1]}: {r}", flush=True)
        else:
            kept.append((job, r))
    lens = np.array([r["n"] for _, r in kept])
    n_keep = [len(range(0, n, IMG_EVERY)) for n in lens]
    row0 = np.concatenate([[0], np.cumsum(n_keep)[:-1]]).astype(int)
    n_img = int(sum(n_keep))
    print(f"{len(kept)} labelled episodes, {lens.sum()} frames, {n_img} image rows", flush=True)

    for cam in CAMS:
        np.lib.format.open_memmap(f"{args.out}/images_{cam}.npy", "w+", np.uint8, (n_img, 224, 224, 3)).flush()
    with mp.Pool(args.procs) as pool:
        for i, _ in enumerate(pool.imap_unordered(fill, [(args.out, job, int(r["n"]), int(row0[j])) for j, (job, r) in enumerate(kept)])):
            if i % 50 == 0:
                print(f"images: {i + 1}/{len(kept)} episodes", flush=True)

    keys = ("state", "base_cmd", "eef_cmd_pos", "eef_cmd_rot6d", "grip_cmd", "pos", "yaw", "aff_point", "aff_use_valid")
    meta = {k: np.concatenate([r["cols"][k] for _, r in kept]) for k in keys}
    img_row = []
    for (_, r), r0 in zip(kept, row0):
        row = np.full(r["n"], -1)
        keep = np.arange(0, r["n"], IMG_EVERY)
        row[keep] = r0 + np.arange(len(keep))
        img_row.append(row)
    meta["img_row"] = np.concatenate(img_row)
    prompts = sorted({r["prompt"] for _, r in kept})
    ep_task = np.array([os.path.relpath(job[0], args.root[0]).split(os.sep)[0] + args.task_suffix for job, _ in kept])
    np.savez(
        f"{args.out}/meta.npz", **meta, ep_index=np.arange(len(kept)), ep_start=np.concatenate([[0], np.cumsum(lens)[:-1]]),
        ep_len=lens, fps=L.FPS, img_every=IMG_EVERY, prompt=prompts[0], prompts=np.array(prompts),
        ep_prompt=np.array([prompts.index(r["prompt"]) for _, r in kept]), ep_task=ep_task,
        source=np.array([f"{job[0]}#{job[1]}" for job, _ in kept]),
    )  # fmt: skip

    texts = [x for _, r in kept for x in r["texts"]]
    names = [x for _, r in kept for x in r["names"]]
    if args.texts_from:
        ref = dict(np.load(args.texts_from))
        table = [str(t) for t in ref["texts"]]
        new = sorted(set(texts) - set(table))
        if new:
            raise RuntimeError(f"{len(new)} phase sentences are not in {args.texts_from}, e.g. {new[:3]}")
        index = {x: i for i, x in enumerate(table)}
        frame_phase = np.array([index[x] for x in texts])
        np.savez(f"{args.out}/phase_labels.npz", **{k: v for k, v in ref.items() if k != "frame_phase"}, frame_phase=frame_phase)
    else:
        table = sorted(set(texts))
        group_of = {}
        for x, p in zip(texts, names):
            group_of[x] = L.GROUP[p]
        index = {x: i for i, x in enumerate(table)}
        frame_phase = np.array([index[x] for x in texts])
        np.savez(
            f"{args.out}/phase_labels.npz", frame_phase=frame_phase, texts=np.array(table), text_emb=annotate_phases.embed(table),
            text_model=annotate_phases.TEXT_MODEL, group=np.array([group_of[x] for x in table]), group_name="holding",
        )  # fmt: skip

    acts = np.concatenate([r["chunks"].reshape(-1, r["chunks"].shape[-1]) for _, r in kept]).astype(np.float64)
    st = meta["state"].astype(np.float64)
    stats = {
        "state": _normalize.NormStats(mean=st.mean(0), std=st.std(0), q01=np.quantile(st, 0.01, 0), q99=np.quantile(st, 0.99, 0)),
        "actions": _normalize.NormStats(mean=acts.mean(0), std=acts.std(0), q01=np.quantile(acts, 0.01, 0), q99=np.quantile(acts, 0.99, 0)),
    }  # fmt: skip
    _normalize.save(f"{args.out}/assets", stats)

    print(f"{len(kept)} episodes ({len(eps) - len(kept)} skipped), {lens.sum()} frames, {n_img} image rows, {len(table)} phase texts")
    for t, c in sorted(collections.Counter(ep_task).items()):
        hs = [r["holds"] for (job, r), task in zip(kept, ep_task) if task == t]
        print(f"  {t}: {c} episodes, holds per episode {collections.Counter(len(h) for h in hs)}, e.g. {hs[0]}")
    counts = collections.Counter(names)
    print("phases:", dict(counts))


if __name__ == "__main__":
    main()
