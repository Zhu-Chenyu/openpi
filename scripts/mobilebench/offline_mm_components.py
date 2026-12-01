"""Offline, per-component evaluation of a MobileBench v1.11 Go2Plus checkpoint on recorded demos (teacher forcing).

Every episode is rolled through the model exactly as serve_magicsim_mm.py does in closed loop (one update per
`stride` rows, memory carried over the whole episode, recorded head/wrist images and state as input), but the inputs
are the demo's, so each output can be scored against the demo's labels separately:

  memory    slow readout (nearest phase sentence) vs the frame's phase label: sentence accuracy, activity accuracy
            (Looking / Walking / Reaching / Holding / Carrying / Released) and TARGET accuracy (the object the
            sentence names: red vs blue tray, pen s0 vs s1, ...) -- the remembered decision
  affordance NAV / OBJ point error (m)
  arm       upper chunk (EEF pose in the body frame + gripper) vs the demo's commanded chunk over the executed rows
  base      base command (vx, vy, wz) error over the executed rows

`--ablate` repeats every episode with the memory cleared before every update (new_episode each step): if the
outputs do not get worse, the policy does not use its memory.

    python offline_mm_components.py --ckpt <exp>/<step> --weights <pi05_base>/model.safetensors --data <dir> \
        --out report.json [--ablate]
"""

import argparse
import collections
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mm_episodes  # noqa: E402
import serve_magicsim_mm  # noqa: E402
import train_rmbench  # noqa: E402

from openpi.models import model as _model  # noqa: E402

EXEC = 25  # rows executed per update in closed loop


def parse(text: str) -> tuple[str, str]:
    """(activity, target object) of a phase sentence."""
    act = text.split()[0]
    m = re.search(r"the ([a-z0-9 ]+?)(?:;| and | in )", text)
    return act, (m.group(1) if m else "")


def run_episode(pol: serve_magicsim_mm.MMMemoryPolicy, m, pl, imgs, e, prompt, stride, ablate):
    s0, n = int(m["ep_start"][e]), int(m["ep_len"][e])
    dt = stride / float(m["fps"])
    prev, mem, rows = None, pol.model.init_memory(1, pol.dev), []
    for u, t in enumerate(range(0, n, stride)):
        torch.manual_seed(1000 * e + u)
        r = int(m["img_row"][s0 + t])
        raw, pos, yaw = m["state"][s0 + t], m["pos"][s0 + t], float(m["yaw"][s0 + t])
        d = pol.tf({"head": imgs["head"][r], "wrist": imgs["wrist"][r], "state": raw, "prompt": prompt})
        d.pop("actions", None)
        batch = {k: (v[None] if not isinstance(v, dict) else {kk: vv[None] for kk, vv in v.items()}) for k, v in d.items()}
        batch = train_rmbench.to_device(
            {k: (torch.from_numpy(np.asarray(v)) if not isinstance(v, dict)
                 else {kk: torch.from_numpy(np.asarray(vv)) for kk, vv in v.items()}) for k, v in batch.items()},
            pol.dev,
        )  # fmt: skip
        obs = _model.Observation.from_dict(batch)
        st = mm_episodes.step_inputs(raw, pos, yaw, prev, dt, pol.lib, np.asarray(d["state"]), pol.cfg, pol.desc)
        if ablate:
            st["new_episode"] = np.bool_(True)
        st = {k: torch.as_tensor(np.asarray(v))[None].to(pol.dev) for k, v in st.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            act_u, act_b, out = pol.model.infer(obs, st, mem, num_steps=pol.num_steps, base_dim_mask=pol.base_mask)
        mem, prev = out.memory, (raw, pos, yaw)
        up, base = mm_episodes.unnormalize_actions(act_u[0].float().cpu().numpy(), act_b[0].float().cpu().numpy(), pol.stats)
        gt_u = mm_episodes.upper_chunk(m, s0, n, t, 50)
        k = s0 + np.clip(np.arange(t, t + 50), 0, n - 1)
        gt_b = m["base_cmd"][k]
        ph = int(pl["frame_phase"][s0 + t])
        pred_ph = int((out.phase_z[0].float().cpu() @ pol.phase_emb.T).argmax())
        aff = out.aff_points[0].float().cpu().numpy()
        rows.append({
            "u": u, "t": t, "phase": ph, "pred_phase": pred_ph,
            "pos_err": float(np.linalg.norm(up[:EXEC, :3] - gt_u[:EXEC, :3], axis=1).mean()),
            "pos_err_end": float(np.linalg.norm(up[EXEC - 1, :3] - gt_u[EXEC - 1, :3])),
            "grip_pred": float((up[:EXEC, 9] > 0.5).mean()), "grip_gt": float((gt_u[:EXEC, 9] > 0.5).mean()),
            "base_err": np.abs(base[:EXEC, :3] - gt_b[:EXEC, :3]).mean(0).tolist(),
            "base_gt_speed": float(np.abs(gt_b[:EXEC, :3]).mean()),
            "nav_err": float(np.linalg.norm(aff[0] - m["aff_point"][s0 + t][0])),
            "obj_err": float(np.linalg.norm(aff[1] - m["aff_point"][s0 + t][1])),
            "aff_valid": np.asarray(m["aff_use_valid"][s0 + t]).tolist(),
        })  # fmt: skip
    return rows


def summarize(rows, texts):
    s = collections.defaultdict(list)
    for r in rows:
        if r["phase"] >= 0:
            (ga, go), (pa, po) = parse(texts[r["phase"]]), parse(texts[r["pred_phase"]])
            s["sentence_acc"].append(r["phase"] == r["pred_phase"])
            s["activity_acc"].append(ga == pa)
            if go:  # the label names a target object (after the cue was watched)
                s["target_acc"].append(go == po)
            s[f"pos_err[{ga}]"].append(r["pos_err"])
            s[f"grip_agree[{ga}]"].append(1.0 - abs(r["grip_pred"] - r["grip_gt"]))
        s["pos_err"].append(r["pos_err"])
        s["pos_err_end"].append(r["pos_err_end"])
        s["grip_agree"].append(1.0 - abs(r["grip_pred"] - r["grip_gt"]))
        if r["base_gt_speed"] > 0.05:
            s["base_err_moving"].append(float(np.mean(r["base_err"])))
        s["base_err"].append(float(np.mean(r["base_err"])))
        if r["aff_valid"][0]:
            s["nav_err"].append(r["nav_err"])
        if r["aff_valid"][1]:
            s["obj_err"].append(r["obj_err"])
    return {k: round(float(np.mean(v)), 4) for k, v in sorted(s.items())} | {"n_updates": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--max_eps", type=int, default=0)
    args = ap.parse_args()
    pol = serve_magicsim_mm.MMMemoryPolicy(args.ckpt, args.weights)
    m = dict(np.load(f"{args.data}/meta.npz"))
    pl = dict(np.load(f"{args.data}/phase_labels.npz"))
    texts = [str(t) for t in pl["texts"]]
    if texts != pol.phase_texts:
        raise RuntimeError("phase sentences of the data and the checkpoint differ")
    imgs = {k: np.load(f"{args.data}/images_{k}.npy", mmap_mode="r") for k in ("head", "wrist")}
    eps = range(len(m["ep_index"]))[: args.max_eps or None]
    report = {"ckpt": args.ckpt, "modes": {}}
    for mode in (["normal", "no_memory"] if args.ablate else ["normal"]):
        per_task, episodes = collections.defaultdict(list), []
        for e in eps:
            task, prompt = str(m["ep_task"][e]), str(m["prompts"][m["ep_prompt"][e]])
            rows = run_episode(pol, m, pl, imgs, e, prompt, args.stride, mode == "no_memory")
            per_task[task] += rows
            seq = [texts[r["pred_phase"]] for r in rows]
            episodes.append({"ep": e, "task": task, "summary": summarize(rows, texts),
                             "readout": [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]],
                             "label": [texts[r["phase"]] for i, r in enumerate(rows) if r["phase"] >= 0 and
                                       (i == 0 or r["phase"] != rows[i - 1]["phase"])]})  # fmt: skip
            print(f"[{mode}] ep {e} {task}: {summarize(rows, texts)}", flush=True)
        report["modes"][mode] = {"per_task": {t: summarize(r, texts) for t, r in sorted(per_task.items())}, "episodes": episodes}
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
    for mode, r in report["modes"].items():
        print(f"== {mode}")
        for t, sm in r["per_task"].items():
            print(t, {k: v for k, v in sm.items() if "[" not in k})


if __name__ == "__main__":
    main()
