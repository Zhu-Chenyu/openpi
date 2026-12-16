"""CPU smoke test of v5 (goal-frame mirror after the side latch) on real v4 data.

    cd repos/openpi-go2real-v5 && PYTHONPATH=src:packages/openpi-client/src python smoke_v5.py <data dir>
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "scripts/mobilebench")
import mm_episodes as E  # noqa: E402
from rmbench_episodes import collate, slice_item  # noqa: E402

from openpi.models import pi0_config  # noqa: E402
import openpi.models.gemma as G  # noqa: E402
from openpi.models_pytorch.mobilebench.v111 import LossWeightsV111, MobileBenchV111, V111Config  # noqa: E402
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch  # noqa: E402

data = sys.argv[1]
width = G.get_config("dummy").width
cfg = V111Config(vlm_width=width, goal=True, goal_dir=True)
tf, stats = E.frame_transform(f"{data}/assets")
lib = E.Library.build(np.load(f"{data}/meta.npz")["state"])
ds0 = E.MMEpisodeSequences(data, tf, cfg, lib, stride=25, train=False)
dsm = E.MMEpisodeSequences(data, tf, cfg, lib, stride=25, train=False, mirror=True, latch_n=3)
m = ds0.meta

# library mirror: mirrored joints <-> mirrored poses (FK-free check: the same entries, reflected)
lm = lib.mirrored()
assert np.allclose(lm.pos[:, 1], -lib.pos[:, 1]) and np.allclose(lm.q[:, 0], -lib.q[:, 0]) and (lm.q_lo <= lm.q_hi).all()

n_flip = n_left = 0
lead, out_of_range = [], []
for i in range(len(ds0)):
    a, b = ds0[i], dsm[i]
    fl = b["labels"]["mirrored"]
    side = np.sign(m["ep_dir"][i][1]) if m["ep_dir_known"][i] and abs(m["ep_dir"][i][1]) > 0.3 else 0
    act = b["step"]["goal_tf_on"].astype(bool) & (b["step"]["goal_tf"][:, 2] == 1) & ~b["labels"]["goal_dir_known"]
    if side < 0:
        assert fl.any(), i
        n_flip += 1
    elif side > 0:
        assert not fl.any()
        n_left += 1
    for j in range(len(a["obs"])):
        xa, xb = a["obs"][j], b["obs"][j]
        if fl[j]:
            assert np.array_equal(xb["image"]["base_0_rgb"], xa["image"]["base_0_rgb"][:, ::-1])
            ua, ba = E.unnormalize_actions(np.asarray(xa["actions"]), a["base_actions"][j], stats)
            ub, bb = E.unnormalize_actions(np.asarray(xb["actions"]), b["base_actions"][j], stats)
            assert np.allclose(ub, ua * E.UPPER_MIRROR, atol=1e-4), (i, j, np.abs(ub - ua * E.UPPER_MIRROR).max())
            assert np.allclose(bb[:, :5], ba[:, :5] * E.BASE_MIRROR, atol=1e-4)
            assert np.allclose(b["step"]["exec_increment"][j][[1, 7, 8]], -a["step"]["exec_increment"][j][[1, 7, 8]], atol=1e-5)
            out_of_range.append(float((np.abs(np.asarray(xb["actions"])[:, :10]) > 1.05).mean()))
        else:
            assert np.array_equal(xb["image"]["base_0_rgb"], xa["image"]["base_0_rgb"])
            assert np.allclose(np.asarray(xb["actions"]), np.asarray(xa["actions"]))
    if side != 0:
        j0 = int(np.argmax(act)) if act.any() else len(act)
        gr = np.flatnonzero(m["decision"][m["ep_start"][i] + np.arange(len(a["obs"])) * 25])
        lead.append(((gr[0] if len(gr) else len(act)) - j0))
        assert (b["step"]["goal_tf"][act][:, 1] > 0).all()
print(f"episodes {len(ds0)}: mirrored {n_flip}, target-left {n_left}; updates from latch to first decision update: "
      f"median {np.median(lead):.0f}, min {min(lead)}; mirrored actions |norm| > 1.05: {np.mean(out_of_range):.1%}")

# model: loss/backward on a mirrored batch, inference with the latched token (as the server passes it)
pc = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", pytorch_compile_mode=None)
i = next(k for k in range(len(dsm)) if dsm[k]["labels"]["mirrored"].any())
it = dsm[i]
j0 = int(np.argmax(it["labels"]["mirrored"]))
u = 6
batch = collate([slice_item(it, max(j0 - 3, 0), u), slice_item(ds0[i], 0, u)])
model = MobileBenchV111(PI0Pytorch(pc), cfg)
n = batch["actions"].shape[0]
model.embed_observation = lambda obs, train: (torch.randn(n, 12, width, dtype=torch.bfloat16), torch.ones(n, 12, dtype=torch.bool))
am = torch.zeros(n, 32, dtype=torch.bool); am[:, :10] = True
bm = torch.zeros(n, 32, dtype=torch.bool); bm[:, :5] = True
batch.update(observation=None, action_mask=am, base_mask=bm)
pt = torch.nn.functional.normalize(torch.as_tensor(ds0.phase_text, dtype=torch.float32), dim=-1)
loss, logs, _ = model.episode_loss(batch, LossWeightsV111(), pt, phase_group=("holding", torch.as_tensor(ds0.phase_group)))
loss.backward()
print("loss ok", round(float(loss), 3))
st = {k: v[:, 0] for k, v in batch["step"].items()}
with torch.no_grad():
    model.embed_observation = lambda obs, train: (torch.randn(2, 12, width, dtype=torch.bfloat16), torch.ones(2, 12, dtype=torch.bool))
    au, ab, out = model.infer(None, st, model.init_memory(2), num_steps=2, base_dim_mask=bm[:2])
print("infer with latched token", tuple(au.shape))
print("SMOKE V5 OK")
