"""Run a MagicSim collection runner with DART-style noise on the EXECUTED base command (recovery data).

The recorder stores the L3 robot_action (the planner's clean command) before RobotManager.step, so the
label stays the planner's command while the robot executes command + noise. DWB re-plans from the
robot's actual pose every tick, so the labels after a push are the planner's corrections.

Noise = bursts: only on ticks where the GlobalPlanner NavTo walk is stepping, the base is more than NEAR m
(default 0.6) from that walk's goal (the arrival and the arm skills after it stay clean: pushes there broke
N051's cord pull and N058's mallet pick), and the clean base command is moving (finite and |v| > 0.03 m/s or
|wz| > 0.05), a burst
starts with probability P_START per control tick, lasts U(DUR) s and adds a constant body-frame
(vx, vy, wz) offset drawn from U(-VX, VX) x U(-VY, VY) x U(-WZ, WZ); mode=override executes that vector
INSTEAD of the planner's command (larger excursions: the planner cannot correct during the burst). It ends early when the clean
command stops (no pushes during holds / manipulation). Per-tick noise goes to $CHENYU_NOISE_LOG (jsonl).

    CHENYU_NOISE="p=0.0067,dur=0.4:1.2,vx=0.25,vy=0.2,wz=0.6,seed=50001" CHENYU_NOISE_LOG=out/noise.jsonl \
        python noisy_collect.py magicsim.Collect.Task.MemoryStation.Env.TestMemoryN051 <runner args>
"""

import importlib.abc
import importlib.util
import json
import os
import runpy
import sys

TARGET = "magicsim.Env.Robot.RobotManager"
NAV_TARGET = "magicsim.Collect.GlobalPlanner.NavTo"
NAV = {"tick": -1, "dist": float("inf"), "calls": 0}  # last robot tick a NavTo walk stepped, its distance to goal
TICK = {"n": 0}
DT = 0.02  # 50 Hz control


def parse(spec: str) -> dict:
    out = {"p": 1 / 150, "dur": (0.4, 1.2), "vx": 0.25, "vy": 0.2, "wz": 0.6, "seed": 0, "mode": "add", "near": 0.6}
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("=")
        out[k] = (tuple(float(x) for x in v.split(":")) if k == "dur" else int(v) if k == "seed" else v if k == "mode"
                  else float(v))  # fmt: skip
    return out


def install(cls, cfg: dict, log_path: str | None):
    import numpy as np
    import torch

    rng = np.random.default_rng(cfg["seed"])
    state = {"left": 0, "off": np.zeros(3), "tick": 0, "bursts": 0}
    log = open(log_path, "a") if log_path else None
    orig = cls._apply_action_noise

    def apply(self, actions_flat):
        import faulthandler

        faulthandler.dump_traceback_later(600, exit=False)  # re-armed every tick: a 10 min stall dumps all stacks
        out = orig(self, actions_flat).clone()
        s = self._robot_slices[0][0]
        clean = out[0, s : s + 3].detach().cpu().double().numpy()
        moving = np.isfinite(clean).all() and (np.hypot(clean[0], clean[1]) > 0.03 or abs(clean[2]) > 0.05)
        walking = NAV["tick"] == TICK["n"] and NAV["dist"] > cfg["near"]
        state["tick"] += 1
        TICK["n"] += 1
        if state["tick"] % 500 == 0:
            print(f"[noisy_collect] tick {state['tick']} navto_calls={NAV['calls']} bursts={state['bursts']}", flush=True)
        if not (moving and walking):
            state["left"] = 0
            return out
        if state["left"] == 0 and rng.random() < cfg["p"]:
            state["left"] = int(rng.uniform(*cfg["dur"]) / DT)
            state["off"] = rng.uniform(-1, 1, 3) * np.array([cfg["vx"], cfg["vy"], cfg["wz"]])
            state["bursts"] += 1
        if state["left"] > 0:
            state["left"] -= 1
            off = torch.as_tensor(state["off"], dtype=out.dtype, device=out.device)
            if cfg["mode"] == "override":  # the robot executes the random velocity, not the planner's
                out[:, s : s + 3] = off
            else:
                out[:, s : s + 3] += off
            if log:
                log.write(json.dumps({"tick": state["tick"], "burst": state["bursts"], "clean": clean.tolist(),
                                      "noise": state["off"].tolist(), "goal_dist": NAV["dist"]}) + "\n")  # fmt: skip
                log.flush()
        return out

    cls._apply_action_noise = apply
    print(f"[noisy_collect] base burst noise installed: {cfg}", flush=True)


def install_nav(cls):
    import torch

    orig = cls.step

    def step(self, *a, **k):
        out = orig(self, *a, **k)
        try:
            pos, _ = self._get_robot_pose()
            NAV["dist"] = float(torch.linalg.norm(pos[:2].float().cpu() - self.current_target[:2].float().cpu()))
        except Exception:  # noqa: BLE001
            NAV["dist"] = float("inf")
        NAV["tick"], NAV["calls"] = TICK["n"], NAV["calls"] + 1
        return out

    cls.step = step
    print("[noisy_collect] NavTo walk gate installed", flush=True)


class Hook(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, cfg, log_path):
        self.cfg, self.log_path, self.inner, self.busy = cfg, log_path, {}, set()

    def find_spec(self, name, path, target=None):
        if name not in (TARGET, NAV_TARGET):
            return None
        self.busy = getattr(self, "busy", set())
        if name in self.busy:
            return None
        self.busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy.discard(name)
        loader = spec.loader
        self.inner = getattr(self, "inner", None) or {}
        self.inner[name] = loader
        spec.loader = self
        return spec

    def create_module(self, spec):
        return self.inner[spec.name].create_module(spec)

    def exec_module(self, module):
        self.inner[module.__name__].exec_module(module)
        if module.__name__ == TARGET:
            install(module.RobotManager, self.cfg, self.log_path)
        else:
            install_nav(module.NavTo)


def main():
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid>: every thread's stack to stderr (hang debugging)
    faulthandler.dump_traceback_later(900, exit=False)  # startup stall (re-armed per control tick once stepping)
    module, sys.argv = sys.argv[1], [sys.argv[1]] + sys.argv[2:]
    if os.environ.get("CHENYU_NOISE_OFF", "0") != "1":  # 1 = the plain runner (control runs)
        sys.meta_path.insert(0, Hook(parse(os.environ.get("CHENYU_NOISE", "")), os.environ.get("CHENYU_NOISE_LOG")))
    else:
        print("[noisy_collect] noise OFF", flush=True)
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
