"""Plain pi0.5 baseline on the real Go2Plus data (scripts/mobilebench/make_lerobot_go2real.py): three cameras, 20-d state,
15-d action (gripper point + rot6d in the current body frame, gripper closed, base [vx, vy, yaw rate, height, pitch]),
absolute (no delta actions)."""

import dataclasses

import einops
import numpy as np

from openpi import transforms

ACTION_DIM = 15


def _image(img) -> np.ndarray:
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    if img.shape[0] == 3:
        img = einops.rearrange(img, "c h w -> h w c")
    return img


@dataclasses.dataclass(frozen=True)
class Go2RealInputs(transforms.DataTransformFn):
    """images {front, head, wrist} -> base_0_rgb (Go2 front camera), left_wrist_0_rgb (body D435i), right_wrist_0_rgb (wrist)."""

    def __call__(self, data: dict) -> dict:
        im = data["images"]
        inputs = {
            "image": {"base_0_rgb": _image(im["front"]), "left_wrist_0_rgb": _image(im["head"]), "right_wrist_0_rgb": _image(im["wrist"])},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.True_},
            "state": np.asarray(data["state"]),
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class Go2RealOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ACTION_DIM])}
