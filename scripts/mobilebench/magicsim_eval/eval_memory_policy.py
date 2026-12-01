"""Closed-loop evaluation of a served MobileBench policy on the MagicSim MemoryStation tasks (N051-N053), go2_arm.

Runs inside the MagicSim (Isaac Sim) environment of the mobile-ready branch. The scene is built exactly as
``memory_runner`` builds it for data collection (go2_arm overlay, level, seed, spawn jitter, collect-mode head + wrist
cameras with visual DR off), but the task env is stepped directly with L3 robot actions from the policy instead of
the scripted Collect chain (``direct_robot_action``, as the Inference replay entries do). The policy server
(openpi scripts/mobilebench/serve_magicsim_mm.py) is called once per second of sim time (``--stride`` 25 data rows of
2 control ticks each) and answers with 50 rows; each row is held for 2 ticks (the data's 25 fps).

    MEMORY_ROBOT=go2_arm PYTHONPATH=$PWD/src:$PWD/chenyu_eval python chenyu_eval/eval_memory_policy.py \
        --task N051 --seed 9001 --host 172.17.0.1 --port 8793 --report out/N051_9001.json --video out/N051_9001.mp4

Scoring: the task env's own judge (``manipulation_success``) and station order (``mobile_success``). The env's
``full_success`` also needs the expert's self-reported cue decisions (``record_decision``, ledger
``protocol_valid``), which a policy does not make, so it is reported but not used; ``success`` here =
manipulation_success and mobile_success.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

# the prompts of the training data (prlq/mobilemanipbench-data tasks.jsonl); instructions.tsv was reworded later (D-253)
PROMPTS = {
    "N051": "Look at how the cords move the trays, then go around the partition and pull the cord that brings the {tray} tray to your side.",
    "N052": "Watch the two items being weighed, then go to the other side and put the lighter one on the delivery pad.",
    "N053": "Watch which pen touches the red zone, then go around the partition and touch the target pad with the pen that did not touch it.",
    "N058": "Watch the order in which the two pads light up, fetch the mallet from the rack, and tap the pads in that same order.",
}
STATION_MEMORY = {"N058": "n058_temporal_order_go2.yaml"}  # StationMemory family (compose() configs); the rest are MemoryStation
TICKS_PER_ROW = 2  # data rows at 25 fps, control at 50 Hz


def build_cfg(args):
    """The collection runner's config path for go2_arm + collect mode (visual DR off): memory_runner.main (N051-N053) or
    StationMemory runner.main (N058: compose() of the go2 yaml, level block, seed; its Easy draw is the task variation)."""
    from omegaconf import OmegaConf

    from magicsim.Task.MobileBench import collect_mode

    if args.task in STATION_MEMORY:
        from magicsim.Task.StationMemory.compose import compose

        conf = Path(args.magicsim) / "src/magicsim/Collect/Task/StationMemory/Conf" / STATION_MEMORY[args.task]
        cfg = compose(conf, level=args.level, seed=args.seed)
        return collect_mode.apply(cfg, "go2_arm", args.task, False)

    root = Path(args.magicsim) / "src/magicsim/Collect/Task/MemoryStation"
    cfg = OmegaConf.load(root / "Conf" / f"memory_{args.task.lower()}_{args.level}.yaml")
    OmegaConf.set_struct(cfg, False)
    overlay = OmegaConf.load(root / "Conf" / "robots" / "go2_arm.yaml")
    cfg.env.robot = overlay.env.robot
    if "nav" in overlay.env:
        cfg.env.nav = OmegaConf.merge(cfg.env.nav, overlay.env.nav)
    if "task" in overlay:
        cfg = OmegaConf.merge(cfg, {"task": overlay.task})
        OmegaConf.set_struct(cfg, False)
    if "collect" in overlay and "global_planner" in overlay.collect:
        cfg.collect.global_planner = OmegaConf.merge(cfg.collect.global_planner, overlay.collect.global_planner)
    cfg.task.embodiment = "go2_arm"
    cfg.task.level = args.level
    cfg.env.sim.seed = args.seed
    if args.spawn_jitter > 0:  # memory_runner's Gate-3 DR, same draw
        import numpy as np

        rng = np.random.default_rng(args.seed * 7919 + 13)
        j = float(args.spawn_jitter)
        dx, dy, dyaw = (float(v) for v in rng.uniform(-j, j, 3))
        sx, sy, syaw = (float(v) for v in cfg.task.station.layout.start)
        new = [round(sx + dx, 4), round(sy + dy, 4), round(syaw + dyaw, 4)]
        robot = next(iter(cfg.env.robot.values()))
        z = float(robot.common.pos[0][2])
        cfg.task.station.layout.start = new
        robot.common.pos = [[new[0], new[1], z], [new[0], new[1], z]]
        robot.common.ori = [[0, 0, math.degrees(new[2])], [0, 0, math.degrees(new[2])]]
    cfg = collect_mode.apply(cfg, "go2_arm", args.task, False)
    return cfg


def frame(cam) -> "np.ndarray":
    import numpy as np

    px = cam["rgb"][0]
    if isinstance(px, dict):
        px = px["data"]
    if hasattr(px, "detach"):
        px = px.detach().cpu().numpy()
    return np.asarray(px)[..., :3].astype(np.uint8)


class MemoryStationTask:
    """N051-N053: the env's own per-tick judge (``bench_report``)."""

    def __init__(self, env, task: str):
        self.env, self.task = env, task

    def t(self) -> float:
        return float(self.env._ep[0]["t"])

    def station(self) -> str:
        return self.env._ep[0]["station"]

    def prompt(self) -> str:
        return PROMPTS[self.task].format(tray=self.env._ep[0]["truth"].get("goal_tray", ""))

    def truth(self) -> dict:
        return self.env._ep[0]["truth"]

    def after_tick(self) -> None:
        pass

    def finished(self) -> bool:
        return False

    def score(self) -> dict:
        rep = self.env.bench_report(0)
        return {
            "success": bool(rep["manipulation_success"] and rep["mobile_success"]),
            "manipulation_success": bool(rep["manipulation_success"]), "mobile_success": bool(rep["mobile_success"]),
            "full_success": bool(rep["full_success"]), "failure_reason": rep["failure_reason"],
            "station_order": rep["station_transition_order"], "bench": rep,
        }  # fmt: skip


class StationMemoryTask:
    """N058: the env scores only after the expert Command asks for it (``request_task_completion``) and reads the route
    from the Command's stage names, so the evaluation scores from simulation state itself: the tap sequence the env
    detects (mallet head on a pad, ``truth["touches"]``) against the demonstrated one (the env's ``order.sequence_ok``),
    the route of the base (stand points A -> B -> A, within 1 m as the env's own ``near_a``), no contact with the
    demonstrator. The episode ends when as many taps as demonstrated were made (or the env ends it)."""

    def __init__(self, env, task: str):
        self.env, self.task, self.route = env, task, []

    def _ep(self):
        return self.env.episode(0)

    def t(self) -> float:
        return float(self.env.now_s(0))

    def station(self) -> str:
        return self.route[-1] if self.route else "S"

    def prompt(self) -> str:
        return PROMPTS[self.task]

    def truth(self) -> dict:
        return {"sequence": list(self._ep().truth["spec"].sequence)}

    def after_tick(self) -> None:
        import math as _m

        base, _yaw = self.env._base_xy_yaw(0)
        best = None
        for name in self.env.layout.stations:
            p = self.env.layout.station(name).point(0.0, -self.env.standoff)
            d = _m.hypot(float(base[0]) - float(p[0]), float(base[1]) - float(p[1]))
            if d <= 1.0 and (best is None or d < best[0]):
                best = (d, name)
        if best is not None and (not self.route or self.route[-1] != best[1]):
            self.route.append(best[1])

    def finished(self) -> bool:
        ep = self._ep()
        return bool(ep.done) or len(ep.truth["touches"].sequence) >= len(ep.truth["spec"].sequence)

    def score(self) -> dict:
        from magicsim.Task.StationMemory.logic import order as O

        ep = self._ep()
        touched, seq = list(ep.truth["touches"].sequence), list(ep.truth["spec"].sequence)
        order_ok = O.sequence_ok(touched, seq)
        route_ok = [s for s in self.route if s in ("A", "B")][:3] == ["A", "B", "A"]
        contacts = list(ep.truth["contacts"])
        reason = None if order_ok else ("wrong_tap_order" if touched else "no_tap")
        if reason is None and not route_ok:
            reason = "route_incomplete"
        if reason is None and contacts:
            reason = "human_contact"
        if ep.done and ep.failures:
            reason = reason or ep.failures[-1]
        return {
            "success": bool(order_ok and route_ok and not contacts), "manipulation_success": bool(order_ok),
            "mobile_success": bool(route_ok), "full_success": False, "failure_reason": reason, "station_order": self.route,
            "bench": {"sequence": seq, "touched": touched, "touch_events": list(ep.truth["touches"].events),
                      "contacts": contacts, "cue_t0": ep.truth.get("cue_t0"), "env_failures": list(ep.failures)},
        }  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=sorted(PROMPTS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--level", default="easy")
    ap.add_argument("--spawn-jitter", type=float, default=0.3, help="as the data collection (0.3)")
    ap.add_argument("--host", default="172.17.0.1")
    ap.add_argument("--port", type=int, default=8793)
    ap.add_argument("--stride", type=int, default=25, help="data rows executed per policy call (training stride)")
    ap.add_argument("--max-s", type=float, default=240.0, help="sim-time cap (the task's own timeout is 480 s)")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--video", type=Path, default=None, help="head|wrist mp4 at 12.5 fps")
    ap.add_argument("--magicsim", default=os.getcwd())
    ap.add_argument("--replay", type=Path, default=None,
                    help="open-loop replay of a recorded run dir (lerobot_v21 + sim_info) instead of a policy server")
    ap.add_argument("--replay-hold", action="store_true",
                    help="restore the recorded NaN (=hold) entries (action_is_hold) instead of the filled `action` values")
    ap.add_argument("--replay-track", type=float, default=0.0,
                    help="replay: steer the base onto the recorded base path (feedforward command + this P gain on the "
                         "position / yaw error 2 rows ahead); 0 = open loop. The arm / gripper columns are replayed as recorded")
    ap.add_argument("--policy-arm", action="store_true",
                    help="with --replay and --replay-track: the base follows the recorded path (oracle navigation) while "
                         "the served policy commands the arm and gripper -- isolates the manipulation part of the policy")
    args, launcher_args = ap.parse_known_args()
    sys.argv = [sys.argv[0], *launcher_args]
    os.environ.setdefault("HEADLESS", "1")
    os.environ.setdefault("MAGICSIM_SKIP_PLANNER", "1")  # direct L3 actions: no planner is consulted
    from magicsim.Task.MobileBench import collect_mode

    collect_mode.set_env(args.task, False)  # before any robot module import (MMB_REAL_ROBOT_LOOK etc.)
    cfg = build_cfg(args)

    import gymnasium as gym
    import numpy as np
    import torch
    from loguru import logger as log

    import magicsim.StardardEnv.Robot  # noqa: F401
    from magicsim.Env.Utils.file import Logger

    if args.task in STATION_MEMORY:
        from magicsim.Task.StationMemory.register import register_all

        register_all()
        Adapter = StationMemoryTask
    else:
        import magicsim.Task.MemoryStation.Env  # noqa: F401  (registers MemoryN05xEnv-V0)

        Adapter = MemoryStationTask
    from openpi_client import websocket_client_policy

    result = {"task": args.task, "seed": args.seed, "level": args.level, "success": False, "updates": []}
    started = time.monotonic()
    env = None
    writer = None
    try:
        # --host none: no server, hold still (base 0, EEF where it is, gripper open) -- a smoke test of the harness
        replay = demo = None
        if args.replay is not None:  # the rows the policy is trained on (`action`), optionally with the hold mask back
            import pyarrow.parquet as pq

            d = pq.read_table(str(args.replay / "lerobot_v21/data/chunk-000/episode_000000.parquet")).to_pydict()
            replay = np.array(d["action"], np.float32)
            if args.replay_hold:
                replay[np.array(d["action_is_hold"], bool)] = np.nan
            s = np.load(args.replay / "sim_info/0/sim_states.npz", allow_pickle=True)
            k = np.searchsorted(s["sim_step_idx"], np.asarray(d["sim_step_idx"]).ravel())
            bq = s["robot__Go2Plus__base_quat"][k].astype(np.float64)
            demo = {"base": s["robot__Go2Plus__base_pos"][k], "eef": s["robot__Go2Plus__eef_pos"][k],
                    "yaw": np.arctan2(2 * (bq[:, 0] * bq[:, 3] + bq[:, 1] * bq[:, 2]), 1 - 2 * (bq[:, 2] ** 2 + bq[:, 3] ** 2))}
            if not args.policy_arm:
                args.host = "none"
        client = None if args.host == "none" else websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
        env = gym.make(cfg.env_string, config=cfg, cli_args=None, logger=Logger("MemoryEval", log)).unwrapped
        env.auto_reset = False
        env.scene.direct_robot_action = True
        env.reset()
        env.scene.sim.sim_step()  # render once: a randomized reset leaves the cameras empty (InferenceEnv._obs_after_reset)
        obs = env.get_obs()
        task = Adapter(env, args.task)
        prompt = task.prompt()
        result.update(prompt=prompt, truth=json.loads(json.dumps(task.truth(), default=str)))
        print(f"[eval] {args.task} seed {args.seed}: {prompt}", flush=True)
        if args.video is not None:
            import imageio.v2 as imageio

            args.video.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(args.video), fps=12.5, macro_block_size=8)

        robot_name = next(iter(env.scene.robot_manager.robots))

        def robot():
            rs = env.scene.robot_manager.get_robot_state(noise_flag=False)[0][robot_name]
            return {k: rs[k][0].detach().cpu().numpy().astype(np.float64) for k in ("joint_pos", "base_pos", "base_quat", "eef_pos", "eef_quat")}

        def yaw(q):
            w, x, y, z = q
            return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

        prev = robot()
        if demo is not None:
            result["replay_start"] = {"sim_base": prev["base_pos"].round(3).tolist(), "demo_base": np.round(demo["base"][0], 3).tolist()}
            print(f"[eval] replay {args.replay} hold={args.replay_hold}: {result['replay_start']}", flush=True)
        tick, done, rows, row0 = 0, False, None, 0
        term = trunc = False
        dt = env.step_dt * TICKS_PER_ROW  # one data row
        while not done:
            now = robot()
            c, s = math.cos(yaw(now["base_quat"])), math.sin(yaw(now["base_quat"]))
            d = (now["base_pos"][:2] - prev["base_pos"][:2]) / dt
            wz = ((yaw(now["base_quat"]) - yaw(prev["base_quat"]) + math.pi) % (2 * math.pi) - math.pi) / dt
            cams = obs["policy_obs"]["camera_info"]
            req = {"head": frame(cams[0]), "wrist": frame(cams[1]), **{k: v for k, v in now.items()},
                   "base_vel": np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], wz]), "prompt": prompt,
                   "reset": rows is None}  # fmt: skip
            t0 = time.monotonic()
            if replay is not None and not args.policy_arm:
                if row0 >= len(replay):
                    break
                j = min(row0, len(replay) - 1)
                out = {"actions": replay[row0 : row0 + args.stride], "slow_readout": "(replay)",
                       "track": {"base_err": round(float(np.linalg.norm(now["base_pos"][:2] - demo["base"][j][:2])), 3),
                                 "eef_err": round(float(np.linalg.norm(now["eef_pos"] - demo["eef"][j])), 3)}}  # fmt: skip
                row0 += args.stride
            elif client is None:
                hold = np.concatenate([[0, 0, 0, 0.35], now["eef_pos"], now["eef_quat"], [0]])  # 0.35 m: the data's body height command
                out = {"actions": np.tile(hold, (50, 1)), "slow_readout": "(hold)"}
            else:
                out = client.infer(req)
                if replay is not None:  # --policy-arm: the base index advances with the policy's rows
                    j = min(row0, len(replay) - 1)
                    out["track"] = {"base_err": round(float(np.linalg.norm(now["base_pos"][:2] - demo["base"][j][:2])), 3)}
                    row0 += args.stride
            rows = np.asarray(out["actions"], np.float32)
            result["updates"].append({"t": round(task.t(), 2), "infer_s": round(time.monotonic() - t0, 3), "readout": out.get("slow_readout"),
                                      "base": [round(float(v), 3) for v in now["base_pos"][:2]], "station": task.station(),
                                      **({"track": out["track"]} if "track" in out else {})})  # fmt: skip
            print(f"[eval] t={task.t():.1f}s station={task.station()} base=({now['base_pos'][0]:.2f},{now['base_pos'][1]:.2f}) "
                  f"cmd0={np.round(rows[0, :4], 2).tolist()} grip0={rows[0, 11]:.0f} | {out.get('slow_readout')} {out.get('track', '')}", flush=True)  # fmt: skip
            for r in range(args.stride):
                row = rows[min(r, len(rows) - 1)].copy()
                if replay is not None and args.replay_track > 0:
                    j = min(row0 - args.stride + r + 2, len(replay) - 1)
                    cur = robot()
                    yw = yaw(cur["base_quat"])
                    e = demo["base"][j][:2] - cur["base_pos"][:2]
                    i = min(row0 - args.stride + r, len(replay) - 1)
                    src = replay[i] if args.policy_arm else row  # the recorded base command is the feedforward
                    ff = np.nan_to_num(src[:3].astype(np.float64))  # a NaN (hold) base column: the P term alone
                    vb = np.array([math.cos(yw) * e[0] + math.sin(yw) * e[1], -math.sin(yw) * e[0] + math.cos(yw) * e[1]])
                    ey = (demo["yaw"][j] - yw + math.pi) % (2 * math.pi) - math.pi
                    cmd = np.asarray(ff, np.float64) + args.replay_track * np.array([vb[0], vb[1], ey])
                    row[:3] = np.clip(cmd, [-1.0, -0.4, -1.0], [1.0, 0.4, 1.0])
                    row[3] = src[3]
                    if np.isnan(row[3]):
                        row[3] = 0.34
                act = torch.as_tensor(row[None], device=env.device)
                for _ in range(TICKS_PER_ROW):
                    prev_tick = robot() if _ == 0 else prev_tick
                    obs, _rew, terminated, truncated, info, _pending = env.step(act)
                    tick += 1
                    task.after_tick()
                    term, trunc = bool(terminated[0]), bool(truncated[0])
                    if term or trunc or task.finished() or task.t() >= args.max_s:
                        done = True
                        break
                prev = prev_tick
                if writer is not None and r % 2 == 0:
                    cams = obs["policy_obs"]["camera_info"]
                    writer.append_data(np.concatenate([frame(cams[0]), frame(cams[1])], 1))
                if done:
                    break
        sc = task.score()
        result.update(json.loads(json.dumps(sc, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))
        result.update(env_terminated=term, env_truncated=trunc, sim_time_s=round(task.t(), 2), ticks=tick)
        print(f"[eval] done: success={result['success']} manip={result['manipulation_success']} mobile={result['mobile_success']} "
              f"reason={result['failure_reason']!r} order={result['station_order']} t={task.t():.1f}s", flush=True)  # fmt: skip
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        if writer is not None:
            writer.close()
        result["wall_s"] = round(time.monotonic() - started, 1)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=1) + "\n")
        print("EVAL_RESULT " + json.dumps({k: v for k, v in result.items() if k not in ("updates", "bench", "truth")}), flush=True)
        if env is not None:
            try:
                env.scene.close()
            except Exception as exc:  # noqa: BLE001
                print(f"[eval] close failed: {exc!r}", flush=True)
        os._exit(0 if result.get("success") else 1)


if __name__ == "__main__":
    main()
