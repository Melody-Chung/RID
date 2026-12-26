"""pi0.5 fine-tuned on visual D3IL Avoiding (yunfeixie/best-k-policy-checkpoints, E008, openpi format).

The training config is not public. Known from the checkpoint: norm stats at assets/e008/d3il_avoiding (state 4 =
[desired xy, current xy], actions 2 = next desired xy - desired xy, quantile normalisation for pi0.5). Unknown and
therefore options here: the prompt, whether the state goes into the prompt as discrete tokens, the action horizon,
and what fills the wrist-camera slot. A smoke sweep over these picks the variant that actually solves the task.
"""

import dataclasses
import pathlib

import numpy as np

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.policies import policy_config
from openpi.training import config as _config

ASSET_ID = "e008/d3il_avoiding"


@dataclasses.dataclass(frozen=True)
class D3ILInputs(_transforms.DataTransformFn):
    wrist: str = "zeros"          # zeros (masked) | zeros_unmasked | same (copy of the scene camera)

    def __call__(self, data: dict) -> dict:
        img = np.asarray(data["observation/image"])
        wrist = img if self.wrist == "same" else np.zeros_like(img)
        out = {"state": np.asarray(data["observation/state"], np.float32),
               "image": {"base_0_rgb": img, "left_wrist_0_rgb": wrist, "right_wrist_0_rgb": np.zeros_like(img)},
               "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.bool_(self.wrist != "zeros"),
                              "right_wrist_0_rgb": np.False_}}
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class D3ILOutputs(_transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :2])}


@dataclasses.dataclass(frozen=True)
class D3ILDataConfig(_config.DataConfigFactory):
    wrist: str = "zeros"

    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=_transforms.Group(),
            data_transforms=_transforms.Group(inputs=[D3ILInputs(self.wrist)], outputs=[D3ILOutputs()]),
            model_transforms=_config.ModelTransformFactory()(model_config))


def load(checkpoint, horizon=10, discrete_state=True, wrist="zeros", num_steps=10):
    cfg = _config.TrainConfig(
        name="d3il_avoiding_pi05",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=horizon, discrete_state_input=discrete_state),
        data=D3ILDataConfig(repo_id=ASSET_ID, wrist=wrist, base_config=_config.DataConfig(prompt_from_task=True)))
    pol = policy_config.create_trained_policy(cfg, checkpoint, sample_kwargs={"num_steps": num_steps})
    return pol, cfg
