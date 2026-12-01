"""Prepare real Go2Plus teleop episodes (code/scripts/go2_sim2real/quest/quest_recorder.py) for MobileBench v1.11.

    python scripts/mobilebench/prep_go2real.py <out dir> <raw root> --task card_cube|cup_plate [--procs 8]

<raw root> holds go2plus_data's episode folders (G_final_layout_3cam/..., I_nov20_new/..., J_nov20_cup_plate/...),
episodes.csv, _analysis/nov20/{cup_quality.csv, jpeg_scan_*.json}. Output = the prep_magicsim_mm.py layout
(mm_episodes reads it), with a 5-dim base command:

  timeline   25 Hz grid over the overlap of the base and arm logs (Orin monotonic t_rx), nearest row
  images     front = Go2 front camera (head_color), head = body D435i (body_color), wrist = Piper wrist D435;
             every IMG_EVERY-th frame, nearest image in time; damaged JPEGs (jpeg_scan) -> the previous good one
  pos, yaw   yaw from the IMU quaternion (unwrapped); x, y = the commanded (vx, vy) integrated in that yaw
             (no leg odometry yet); z = the walking policy's height estimate
  eef        arm tcp / tcp_cmd (body frame, 0.14 m past link6) lifted to the world with (pos, yaw)
  grip       state = finger opening (stroke / 2, m, as the sim data); grip_cmd = 1 - open fraction (1 = closed)
  base_cmd   the executed walking command [vx, vy, yaw rate, height, pitch] (stick + arm posture assist)
  phases     card colour + gripper events -> one sentence per frame (group = holding)
  affordance NAV = base position at the next grasp / release, OBJ = EEF at that event
  goal       (v3, 2026-11-26) the task's target in the current body frame: the release point (cup -> plate) / the grasp point
             (card -> cube), valid from the first frame it is ahead (|bearing| < GOAL_FOV, closer than GOAL_RANGE) to the event
  decision   frames around the decision (cup: onset of the sideways carry; card: end of the turn to the table), up-weighted in
             the flow loss (train_rmbench --decision_weight)
  card swap  (v4, 2026-11-30) per episode: ep_dir = unit direction (body frame, x forward / y left) from the OTHER candidate to
             the target -- cup: the target plate's side (0, +-1); card: the target cube relative to the other cube in the head
             camera shortly before the grasp (unknown when the cubes are < DIR_MIN_PX apart); ep_card_until = the frames that
             show the indicator card (walk start + CARD_WINDOW_S); ep_layout = donor group for the card-swap augmentation
             (mm_episodes: the card frames come from an other-colour episode of the same layout, ep_dir is negated);
             phase_labels.npz swap_id maps every sentence to the same sentence with the other colour
"""

import argparse
import csv
import glob
import json
import multiprocessing as mp
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate_phases  # noqa: E402
import mm_labels as L  # noqa: E402

from openpi.shared import image_tools  # noqa: E402
from openpi.shared import normalize as _normalize  # noqa: E402

FPS = 25
IMG_EVERY = 5
HORIZON = 50
GOAL_FOV = np.radians(40)  # my choices (v3): goal "ahead" cone and range, decision window, carry onset, turn-end tolerance
GOAL_RANGE = 2.5
DECISION_WINDOW = (-50, 12)  # frames around t_dec (2 s before, 0.5 s after)
CARRY_ONSET = 0.05  # m sideways from the grasp
TURN_END = np.radians(10)  # heading within this of the heading at the grasp
CARD_WINDOW_S = 5.0  # my choices (v4): the card is in the head view until ~4-5 s after the walk starts (checked by eye)
DIR_MIN_PX = 30  # cube centroids closer than this (480 px wide head image) -> direction unknown (cubes one behind the other)
CAMS = {"front": "head", "head": "body", "wrist": "wrist"}  # training name -> recorder folder prefix
TASKS = {
    "card_cube": dict(dirs=("G_final_layout_3cam", "I_nov20_new"), colours=("red", "yellow"),
                      prompt="pick up the cube with the same colour as the indicator card"),
    "cup_plate": dict(dirs=("J_nov20_cup_plate", "K_nov25_new"), colours=("blue", "red"),
                      prompt="put the cup into the plate with the same colour as the indicator card"),
}  # fmt: skip


def texts(task: str, c: str) -> dict:
    """Every phase names the card's colour (v2, 2026-11-23): v1's colour-free walk / reach sentences let the slow memory drop the
    colour between the card and the decision (real eval: card read right, plate chosen from the view)."""
    if task == "card_cube":
        return {"start": f"look at the {c} indicator card", "walk": f"turn to the table, the card was {c}",
                "reach": f"reach for the {c} cube", "hold": f"lift the {c} cube", "done": f"holding the {c} cube"}
    return {"start": f"look at the {c} indicator card", "walk": f"walk to the table, the card was {c}",
            "reach": f"reach for the cup, then the {c} plate", "hold": f"carry the cup to the {c} plate",
            "done": f"the cup is in the {c} plate"}  # fmt: skip


def other_colour(task: str, c: str) -> str:
    a, b = TASKS[task]["colours"]
    return b if c == a else a


def swap_text(task: str, x: str) -> str:
    """The same phase sentence with the other card colour."""
    a, b = TASKS[task]["colours"]
    return " ".join(b if w == a else a if w == b else w for w in x.split(" "))


HUE = {"red": [(0, 8), (170, 180)], "yellow": [(18, 35)], "blue": [(95, 125)]}


def _blob(img_hsv: np.ndarray, colour: str):
    m = np.zeros(img_hsv.shape[:2], bool)
    for lo, hi in HUE[colour]:
        m |= (img_hsv[..., 0] >= lo) & (img_hsv[..., 0] <= hi)
    m &= (img_hsv[..., 1] >= 100) & (img_hsv[..., 2] >= 60)
    m[:120] = False  # walls / window: the cubes are on the table in the lower part
    n, _, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n <= 1:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return cen[k] if st[k, cv2.CC_STAT_AREA] >= 40 else None


def cube_offset(d: str, fr, colour: str, other: str, t_grasp: float):
    """Card task: (dx, dy) pixels of the target cube minus the other cube in the head camera (480 x 270) a few s before the grasp
    (robot stopped in front of the table), None if both are not found."""
    files = sorted(os.listdir(f"{d}/head_color"))
    for dt in (-4, -3, -5, -6, -2.5, -7):
        j = int(np.argmin(np.abs(fr["head_color_t"] - (t_grasp + dt))))
        im = cv2.imread(f"{d}/head_color/{files[j]}")
        if im is None:
            continue
        hsv = cv2.cvtColor(cv2.resize(im, (480, 270)), cv2.COLOR_BGR2HSV)
        p, q = _blob(hsv, colour), _blob(hsv, other)
        if p is not None and q is not None:
            return p - q
    return None


def holdout(eps: list, cc: dict, task: str, per_group: int, side: dict) -> list:
    """Held-out episodes for the memory test: per_group per (card colour, layout) group, seeded.  Layout = the cup set's target
    plate side (measured, label(): the layout changes every ~5 episodes); the cube set's source directory."""

    def group(r):
        if task == "cup_plate":
            return cc[r], side[r]
        return cc[r], r.split("/")[0]

    rng = np.random.default_rng(0)
    out = []
    for g in sorted({group(r) for r in eps}):
        members = sorted(r for r in eps if group(r) == g)
        k = min(per_group, max(0, len(members) - 2))
        out += [members[i] for i in sorted(rng.choice(len(members), k, replace=False))]
    return sorted(out)


def card_colours(root: str) -> dict:
    out = {}
    for r in csv.DictReader(open(f"{root}/episodes.csv")):
        if r["usable_final"] == "YES":
            out[r["folder"]] = r["indicator"]
    for r in csv.DictReader(open(f"{root}/_analysis/nov20/cup_quality.csv")):
        if r["usable"] == "yes":
            out[f"J_nov20_cup_plate/{r['folder']}"] = r["card"]
    for e in range(104, 114):  # checked by eye 2026-11-20: ep104-108 red, ep109-113 yellow
        for f in glob.glob(f"{root}/I_nov20_new/*_ep{e:03d}"):
            out[os.path.relpath(f, root)] = "red" if e < 109 else "yellow"
    for e in range(168, 178):  # checked by eye 2026-11-25: ep168-173 blue, ep174-177 red (all to the right plate)
        for f in glob.glob(f"{root}/K_nov25_new/*_ep{e:03d}"):
            out[os.path.relpath(f, root)] = "blue" if e < 174 else "red"
    return out


def bad_jpegs(root: str) -> dict:
    bad = {}
    for f in glob.glob(f"{root}/_analysis/nov20/jpeg_scan_*.json"):
        for k, v in json.load(open(f)).items():
            ep, cam = k.rsplit("/", 1)
            bad.setdefault((ep, cam), set()).update(v.get("files", {}))
    return bad


def nearest(t_src: np.ndarray, t: np.ndarray) -> np.ndarray:
    i = np.clip(np.searchsorted(t_src, t), 1, len(t_src) - 1)
    return np.where(np.abs(t_src[i - 1] - t) <= np.abs(t_src[i] - t), i - 1, i)


def label(job):
    root, rel, colour, task = job
    d = f"{root}/{rel}"
    b, a, fr = np.load(f"{d}/base.npz"), np.load(f"{d}/arm.npz"), np.load(f"{d}/frames.npz")
    t0, t1 = max(b["t_rx"][0], a["t_rx"][0]), min(b["t_rx"][-1], a["t_rx"][-1])
    tg = np.arange(t0, t1, 1.0 / FPS)
    n = len(tg)
    ib, ia = nearest(b["t_rx"], tg), nearest(a["t_rx"], tg)

    # odometry: IMU yaw, commanded planar velocity integrated at the 50 Hz base rate
    yaw50 = np.unwrap(L.yaw_of(b["quat"]))
    dt50 = np.diff(b["t_rx"], prepend=b["t_rx"][0])
    c, s = np.cos(yaw50), np.sin(yaw50)
    vx, vy = b["command"][:, 0], b["command"][:, 1]
    xy50 = np.cumsum(np.stack([c * vx - s * vy, s * vx + c * vy], 1) * dt50[:, None], 0)
    yaw = yaw50[ib]
    pos = np.concatenate([xy50[ib], b["height_est"][ib, None]], 1)
    rz = L.yaw_mat(yaw)

    tcp, tcp_cmd = a["tcp"][ia], a["tcp_cmd"][ia]
    rot, rot_cmd = a["tcp_rot"][ia].reshape(-1, 3, 3), a["tcp_rot_cmd"][ia].reshape(-1, 3, 3)
    eef_pos = pos + np.einsum("nij,nj->ni", rz, tcp)
    eef_cmd_pos = pos + np.einsum("nij,nj->ni", rz, tcp_cmd)
    eef_cmd_rot = rz @ rot_cmd
    open_frac = a["gripper_cmd"][ia]
    grip_cmd = (1.0 - open_frac).astype(np.float32)
    grip = (np.abs(a["gripper_stroke"][ia]) / 2).astype(np.float32)
    base_cmd = b["command"][ib][:, [0, 1, 2, 3, 5]].astype(np.float32)
    vel = np.stack([b["command"][ib, 0], b["command"][ib, 1], b["gyro"][ib, 2]], 1)  # no measured planar velocity
    state = np.concatenate([tcp, L.rot6d(rot), grip[:, None], a["q"][ia], vel, pos[:, 2:3]], 1).astype(np.float32)

    # events: arm start, grasp = last close (before the release for the cup), release = last opening after it
    walking = np.abs(base_cmd[:, :3]).max(1) > 0.02
    # arm start = the first clutch / preset (READY unfold) after 2 s of walking (ep167 pressed HOME at 0.9 s, folded)
    act = ((a["clutch"][ia] > 0) | (a["moving_preset"][ia] > 0)) & (np.cumsum(walking) >= 2 * FPS)
    closed = open_frac < 0.05  # ep127 released with a small opening (0.06-0.3)
    t_arm = int(np.argmax(act)) if act.any() else n
    closes = np.flatnonzero(np.diff(closed.astype(int)) == 1) + 1
    opens = np.flatnonzero(np.diff(closed.astype(int)) == -1) + 1
    if task == "cup_plate":
        rel_ = opens[opens > t_arm]
        t_rel = int(rel_[-1]) if len(rel_) else n
        g = closes[(closes > t_arm) & (closes < t_rel)]
    else:
        t_rel = n
        g = closes[closes > t_arm]
    if not len(g):
        return job, "no grasp found"
    t_grasp = int(g[-1])
    t_walk = int(np.argmax(walking)) if walking[:t_arm].any() else t_arm
    tx = texts(task, colour)
    names = np.full(n, "reach", dtype=object)
    names[:t_walk], names[t_walk:t_arm] = "start", "walk"
    names[t_grasp:t_rel], names[t_rel:] = "hold", "done"
    holding = np.isin(names, ["hold"]).astype(int)

    # affordance (as mmbench_labels.affordance with one hold [t_grasp, t_rel))
    nav_w, obj_w, valid = np.zeros((n, 3)), np.zeros((n, 3)), np.ones((n, 2), bool)
    end = min(t_rel, n) - 1
    nav_w[:t_grasp], obj_w[:t_grasp] = pos[t_grasp], eef_pos[t_grasp]
    nav_w[t_grasp : end + 1], obj_w[t_grasp : end + 1] = pos[end], eef_pos[end]
    if t_rel < n:
        nav_w[t_rel:], obj_w[t_rel:], valid[t_rel:, 0] = pos[t_rel:], eef_pos[end], False
    nav_w[:, 2] = pos[:, 2]
    pts = np.stack([L.to_body(pos, yaw, nav_w), L.to_body(pos, yaw, obj_w)], 1).astype(np.float32)

    # goal (v3): the target in the current body frame, valid from the first frame it is ahead until the event
    t_evt = end if task == "cup_plate" else t_grasp
    goal = L.to_body(pos, yaw, eef_pos[t_evt]).astype(np.float32)
    ahead = (np.abs(np.arctan2(goal[:, 1], goal[:, 0])) < GOAL_FOV) & (np.hypot(goal[:, 0], goal[:, 1]) < GOAL_RANGE)
    ahead[t_evt + 1 :] = False
    goal_valid = np.zeros(n, bool)
    if ahead.any():
        goal_valid[int(np.argmax(ahead)) : t_evt + 1] = True
    # decision time: cup = onset of the sideways carry (grasp-time body frame); card = end of the turn to the table
    lat = L.to_body(pos[t_grasp], yaw[t_grasp], eef_pos[t_grasp : end + 1])[:, 1]
    lat = lat - lat[0]
    side = "left" if lat[-1] > 0 else "right"
    if task == "cup_plate":
        far = np.abs(lat) > CARRY_ONSET
        t_dec = t_grasp + int(np.argmax(far)) if far.any() else t_grasp
    else:
        off = np.abs((yaw[:t_grasp] - yaw[t_grasp] + np.pi) % (2 * np.pi) - np.pi) > TURN_END
        t_dec = int(np.flatnonzero(off)[-1]) + 1 if off.any() else t_walk
    decision = np.zeros(n, bool)
    decision[max(0, t_dec + DECISION_WINDOW[0]) : t_dec + DECISION_WINDOW[1] + 1] = True

    # card swap (v4): direction other candidate -> target, card frames, donor layout group
    other = other_colour(task, colour)
    if task == "cup_plate":
        ep_dir, dir_known = np.array([0.0, 1.0 if side == "left" else -1.0]), True
        layout = f"{colour if side == 'left' else other}-L"
    else:
        off = cube_offset(d, fr, colour, other, float(tg[t_grasp]))
        v = np.zeros(2) if off is None else np.array([-off[1], -off[0]])  # image down = nearer (-x), image right = -y
        dir_known = bool(np.hypot(*v) >= DIR_MIN_PX)
        ep_dir = v / np.hypot(*v) if dir_known else np.zeros(2)
        layout = rel.split("/")[0]
    card_until = min(n, t_walk + int(CARD_WINDOW_S * FPS))

    keep = np.arange(0, n, IMG_EVERY)
    img_idx = {k: nearest(fr[f"{cam}_color_t"], tg[keep]) for k, cam in CAMS.items()}
    cols = {"state": state, "base_cmd": base_cmd, "eef_cmd_pos": eef_cmd_pos.astype(np.float32),
            "eef_cmd_rot6d": L.rot6d(eef_cmd_rot).astype(np.float32), "grip_cmd": grip_cmd, "pos": pos.astype(np.float32),
            "yaw": yaw.astype(np.float32), "aff_point": pts, "aff_use_valid": valid, "goal_point": goal,
            "goal_valid": goal_valid, "decision": decision}  # fmt: skip
    chunks = []
    for t in keep:
        k = np.clip(np.arange(t, t + HORIZON), 0, n - 1)
        p = np.einsum("ji,nj->ni", rz[t], eef_cmd_pos[k] - pos[t])
        r = rz[t].T @ eef_cmd_rot[k]
        chunks.append(np.concatenate([p, r[..., :, 0], r[..., :, 1], grip_cmd[k, None], base_cmd[k]], 1))
    return job, {"n": n, "cols": cols, "names": [tx[x] for x in names], "groups": holding, "img_idx": img_idx,
                 "chunks": np.stack(chunks), "events": (t_walk, t_arm, t_grasp, t_rel), "t_dec": t_dec, "side": side,
                 "goal_from": int(np.argmax(goal_valid)) if goal_valid.any() else -1, "dir": ep_dir.astype(np.float32),
                 "dir_known": dir_known, "card_until": card_until, "layout": layout}  # fmt: skip


def fill(args):
    out, root, rel, n_rows, row0, img_idx, bad = args
    torch.set_num_threads(1)
    for k, cam in CAMS.items():
        files = sorted(os.listdir(f"{root}/{rel}/{cam}_color"))
        skip = bad.get((os.path.basename(rel), cam), set())
        good = [i for i, f in enumerate(files) if f not in skip]
        x = []
        for i in img_idx[k]:
            j = good[max(0, np.searchsorted(good, i, side="right") - 1)]  # this frame or the previous good one
            x.append(cv2.cvtColor(cv2.imread(f"{root}/{rel}/{cam}_color/{files[j]}"), cv2.COLOR_BGR2RGB))
        x = image_tools.resize_with_pad_torch(torch.from_numpy(np.stack(x)), 224, 224).numpy().astype(np.uint8)
        img = np.load(f"{out}/images_{k}.npy", mmap_mode="r+")
        img[row0 : row0 + n_rows] = x
        img.flush()
        del img
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("root")
    ap.add_argument("--task", choices=tuple(TASKS), required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--holdout_per_group", type=int, default=0, help="episodes left out per (colour, layout) group -> holdout.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cc = card_colours(args.root)
    eps = sorted(r for r in cc if r.split("/")[0] in TASKS[args.task]["dirs"] and os.path.isdir(f"{args.root}/{r}"))
    jobs = [(args.root, r, cc[r], args.task) for r in eps]
    print(f"{len(jobs)} {args.task} episodes", flush=True)
    with mp.Pool(args.procs) as pool:
        res = pool.map(label, jobs)
    kept = []
    for job, r in res:
        if isinstance(r, str):
            print(f"skip {job[1]}: {r}", flush=True)
        else:
            kept.append((job, r))
            print(f"{job[1]} {job[2]} n={r['n']} events(walk,arm,grasp,release)={r['events']} decision={r['t_dec']} "
                  f"goal_from={r['goal_from']} side={r['side']} dir={np.round(r['dir'], 2)} known={r['dir_known']} "
                  f"card_until={r['card_until']} layout={r['layout']}", flush=True)  # fmt: skip
    side = {job[1]: r["side"] for job, r in kept}
    held = holdout(sorted(side), cc, args.task, args.holdout_per_group, side) if args.holdout_per_group else []
    json.dump({"holdout": held, "card": {r: cc[r] for r in held}, "side": {r: side[r] for r in held}},
              open(f"{args.out}/holdout.json", "w"), indent=1)  # fmt: skip
    kept = [(job, r) for job, r in kept if job[1] not in held]
    print(f"held out {len(held)}: {held}", flush=True)
    print("train groups:", {f"{c}/{s}": sum(cc[j[1]] == c and r["side"] == s for j, r in kept)
                            for c in sorted(set(cc.values())) for s in ("left", "right")}, flush=True)  # fmt: skip
    lens = np.array([r["n"] for _, r in kept])
    n_keep = [len(range(0, n, IMG_EVERY)) for n in lens]
    row0 = np.concatenate([[0], np.cumsum(n_keep)[:-1]]).astype(int)
    for k in CAMS:
        np.lib.format.open_memmap(f"{args.out}/images_{k}.npy", "w+", np.uint8, (int(sum(n_keep)), 224, 224, 3)).flush()
    bad = bad_jpegs(args.root)
    with mp.Pool(args.procs) as pool:
        work = [(args.out, args.root, job[1], n_keep[j], int(row0[j]), r["img_idx"], bad) for j, (job, r) in enumerate(kept)]
        for i, _ in enumerate(pool.imap_unordered(fill, work)):
            if i % 10 == 0:
                print(f"images: {i + 1}/{len(kept)}", flush=True)

    keys = ("state", "base_cmd", "eef_cmd_pos", "eef_cmd_rot6d", "grip_cmd", "pos", "yaw", "aff_point", "aff_use_valid",
            "goal_point", "goal_valid", "decision")
    meta = {k: np.concatenate([r["cols"][k] for _, r in kept]) for k in keys}
    img_row = []
    for (_, r), r0 in zip(kept, row0):
        row = np.full(r["n"], -1)
        keep = np.arange(0, r["n"], IMG_EVERY)
        row[keep] = r0 + np.arange(len(keep))
        img_row.append(row)
    meta["img_row"] = np.concatenate(img_row)
    prompt = TASKS[args.task]["prompt"]
    np.savez(f"{args.out}/meta.npz", **meta, ep_index=np.arange(len(kept)), ep_start=np.concatenate([[0], np.cumsum(lens)[:-1]]),
             ep_len=lens, fps=FPS, img_every=IMG_EVERY, prompt=prompt, prompts=np.array([prompt]),
             ep_prompt=np.zeros(len(kept), int), ep_task=np.array([args.task] * len(kept)),
             ep_card=np.array([job[2] for job, _ in kept]), source=np.array([job[1] for job, _ in kept]),
             ep_dir=np.stack([r["dir"] for _, r in kept]), ep_dir_known=np.array([r["dir_known"] for _, r in kept]),
             ep_card_until=np.array([r["card_until"] for _, r in kept]), ep_layout=np.array([r["layout"] for _, r in kept]))  # fmt: skip
    print("swap groups (layout: colour -> episodes, direction known):", {
        g: {c: (sum(r["layout"] == g and j[2] == c for j, r in kept), sum(r["layout"] == g and j[2] == c and r["dir_known"] for j, r in kept))
            for c in TASKS[args.task]["colours"]} for g in sorted({r["layout"] for _, r in kept})}, flush=True)  # fmt: skip

    all_texts = [x for _, r in kept for x in r["names"]]
    groups = np.concatenate([r["groups"] for _, r in kept])
    group_of = dict(zip(all_texts, groups.tolist()))
    group_of.update({swap_text(args.task, x): g for x, g in list(group_of.items())})
    table = sorted(group_of)
    index = {x: i for i, x in enumerate(table)}
    np.savez(f"{args.out}/phase_labels.npz", frame_phase=np.array([index[x] for x in all_texts]), texts=np.array(table),
             text_emb=annotate_phases.embed(table), text_model=annotate_phases.TEXT_MODEL,
             group=np.array([group_of[x] for x in table]), group_name="holding",
             swap_id=np.array([index[swap_text(args.task, x)] for x in table]))  # fmt: skip

    acts = np.concatenate([r["chunks"].reshape(-1, r["chunks"].shape[-1]) for _, r in kept]).astype(np.float64)
    st = meta["state"].astype(np.float64)
    _normalize.save(f"{args.out}/assets", {
        "state": _normalize.NormStats(mean=st.mean(0), std=st.std(0), q01=np.quantile(st, 0.01, 0), q99=np.quantile(st, 0.99, 0)),
        "actions": _normalize.NormStats(mean=acts.mean(0), std=acts.std(0), q01=np.quantile(acts, 0.01, 0), q99=np.quantile(acts, 0.99, 0)),
    })  # fmt: skip
    print(f"{len(kept)} episodes ({len(jobs) - len(kept) - len(held)} skipped, {len(held)} held out), {lens.sum()} frames, {sum(n_keep)} image rows, "
          f"{len(table)} phase texts: {table}")  # fmt: skip


if __name__ == "__main__":
    main()
