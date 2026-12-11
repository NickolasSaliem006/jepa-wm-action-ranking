"""Frozen scorer for the Meta-World release of facebookresearch/jepa-wms."""

from pathlib import Path
import hashlib
import subprocess
import sys

import torch


UPSTREAM_COMMIT = "13cf1d9c7e476f53c17714d2e0f1dc239a883ce0"
CHECKPOINT_SHA256 = "c3297772c7af4e84c28bd0c0937e22398a888848305014bb3ab3f1508a310bd8"
RELEASE_CONFIG = (
    "configs/evals/simu_env_planning/mw/jepa-wm/"
    "reach-wall_L2_cem_sourcexp_H6_nas3_ctxt2_r256_alpha0.1_ep48_decode.yaml"
)
PRIMITIVE_DIM = 4
ACTIONS_PER_MODEL_STEP = 5


def load_scorer(upstream, checkpoint, device, batch_size):
    """Load the released predictor and its DINOv2 encoder for latent-only inference."""
    import yaml

    upstream = Path(upstream).resolve(strict=True)
    checkpoint = Path(checkpoint).resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError(f"expected JEPA-WMs commit {UPSTREAM_COMMIT}, found {revision}")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("checkpoint SHA-256 differs from the released Meta-World weights")

    # The release imports app.* and src.* from its checkout. Both projects use
    # a namespace package at src/, so their distinct subpackages can coexist.
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from app.plan_common.datasets import get_data_stats
    from app.plan_common.datasets.preprocessor import Preprocessor
    from app.plan_common.datasets.transforms import make_transforms
    from app.vjepa_wm.modelcustom.simu_env_planning.vit_enc_preds import init_module

    with (upstream / RELEASE_CONFIG).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)["model_kwargs"]
    stats = get_data_stats("metaworld")
    transform = make_transforms(
        img_size=cfg["data"]["img_size"], normalize=cfg["data_aug"]["normalize"],
        random_horizontal_flip=False, random_resize_scale=(1.0, 1.0),
        random_resize_aspect_ratio=(1.0, 1.0),
    )
    stats_keys = ("action_mean", "action_std", "state_mean", "state_std", "proprio_mean", "proprio_std")
    preprocessor = Preprocessor(**{k: torch.tensor(stats[k]) for k in stats_keys}, transform=transform)
    # Goal costs use predicted features. Loading an image decoder adds a separate checkpoint.
    cfg["pretrain_kwargs"].pop("heads_cfg", None)
    model = init_module(
        folder=checkpoint.parent, checkpoint=checkpoint.name, model_kwargs=cfg["pretrain_kwargs"],
        device=torch.device(device), action_dim=stats["action_dim"], proprio_dim=stats["proprio_dim"],
        preprocessor=preprocessor, cfgs_data=cfg["data"], wrapper_kwargs=cfg["wrapper_kwargs"],
    )
    return FrozenJepaScorer(model, preprocessor, batch_size=batch_size)


class FrozenJepaScorer:
    """Score raw action blocks against a fixed goal using the release's terminal objective.

    The environment supplies fresh observation objects and a fixed goal object per
    episode. This lets CEM reuse encoded inputs across its proposal rounds.
    """

    def __init__(self, model, preprocessor, batch_size=16):
        if batch_size < 1:
            raise ValueError("inference batch size must be positive")
        if model.action_dim != ACTIONS_PER_MODEL_STEP * PRIMITIVE_DIM:
            raise ValueError("expected a Meta-World predictor with 20 action inputs")
        self.model = model.eval().requires_grad_(False)
        self.preprocessor = preprocessor
        self.batch_size = batch_size
        self._observation = self._goal = None

    def _encode(self, frame):
        visual = torch.as_tensor(frame["visual"])
        proprio = torch.as_tensor(frame["proprio"], dtype=torch.float32)
        if visual.dtype != torch.uint8 or visual.shape != (3, 224, 224) or proprio.shape != (4,):
            raise ValueError("expected CHW uint8 RGB (3,224,224) and raw (4,) proprioception")
        return self.model.encode({"visual": visual[None, None], "proprio": proprio[None, None]})

    def _terminal_error(self, trajectory, key):
        # unroll is time-major, including the initial state. The encoded
        # goal has singleton batch and time axes.
        delta = trajectory[key][-1] - self._target[key][0, 0]
        return delta.square().flatten(start_dim=1).mean(dim=1)

    @torch.inference_mode()
    def __call__(self, observation, goal, candidates):
        blocks = torch.as_tensor(candidates, dtype=torch.float32, device="cpu")
        if blocks.ndim != 3 or min(blocks.shape) < 1 or blocks.shape[-1] != self.model.action_dim:
            raise ValueError("expected candidates with shape (N,H,20)")
        if goal is not self._goal:
            self._target = self._encode(goal)
            self._goal = goal
        if observation is not self._observation:
            self._context = self._encode(observation)
            self._observation = observation

        costs = []
        for batch in blocks.split(self.batch_size):
            physical = batch.reshape(*batch.shape[:2], ACTIONS_PER_MODEL_STEP, PRIMITIVE_DIM)
            normalized = self.preprocessor.normalize_actions(physical).reshape_as(batch)
            actions = normalized.transpose(0, 1).contiguous().to(self.model.device)
            trajectory = self.model.unroll(self._context, actions)
            cost = self._terminal_error(trajectory, "visual") + 0.1 * self._terminal_error(trajectory, "proprio")
            costs.append(cost.cpu())
            del trajectory
        return torch.cat(costs).numpy()
