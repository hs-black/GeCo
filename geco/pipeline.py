"""High level helpers for training and evaluating the GeCO policy."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gym
import numpy as np
import pytorch_lightning as L
import torch
from cleandiffuser.dataset.libero_dataset import LiberoDataset
from cleandiffuser.nn_diffusion import DiT1dWithACICrossAttention
from cleandiffuser.utils import set_seed
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, ListConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from termcolor import cprint
from transformers import T5Config

from policy.observation import build_observation_transforms, process_observation
from policy.vision_language import GeCOVisionLanguageCondition
from utils import DatasetWrapper, T5LanguageEncoder

from .model import GeCOModel


def _resolve_inference_task_ids(cfg: DictConfig) -> List[int]:
    task_ids_cfg = cfg.inference.get("task_ids", None)

    if task_ids_cfg is None:
        return [int(cfg.task_id)]

    if isinstance(task_ids_cfg, str):
        if task_ids_cfg.lower() != "all":
            raise ValueError(
                "inference.task_ids must be a list of integers, 'all', or null"
            )
        try:
            from libero.libero import benchmark  # type: ignore[import]
        except ImportError as exc:  # pragma: no cover - depends on external package
            raise ImportError(
                "Evaluating all tasks requires the 'libero' package to be installed"
            ) from exc

        benchmark_dict = benchmark.get_benchmark_dict()
        if cfg.task_suite not in benchmark_dict:
            raise ValueError(
                f"Unknown task suite '{cfg.task_suite}' when resolving task ids"
            )

        suite = benchmark_dict[cfg.task_suite]()
        num_tasks = getattr(suite, "num_tasks", None)
        if num_tasks is None:
            if hasattr(suite, "get_task_names"):
                num_tasks = len(suite.get_task_names())
            else:
                raise AttributeError(
                    "Unable to determine the number of tasks for the selected suite"
                )

        return [int(task_id) for task_id in range(int(num_tasks))]

    if isinstance(task_ids_cfg, ListConfig):
        task_ids_cfg = list(task_ids_cfg)

    if isinstance(task_ids_cfg, (list, tuple)):
        return [int(task_id) for task_id in task_ids_cfg]

    raise TypeError(
        "inference.task_ids must be null, a string, or a sequence of integers"
    )


def resolve_paths(cfg: DictConfig) -> Tuple[Path, Path, str]:
    dataset_path = Path(to_absolute_path(cfg.paths.dataset_root)) / f"{cfg.task_suite}.zarr"
    default_root_dir = Path(to_absolute_path(cfg.paths.save_root)) / cfg.task_suite
    env_name = cfg.task_suite.replace("_", "-") + "-v0"
    return dataset_path, default_root_dir, env_name


def create_dataset(cfg: DictConfig, dataset_path: Path, To: int, Ta: int) -> LiberoDataset:
    return LiberoDataset(
        data_path=dataset_path,
        observation_meta=["color", "color_ego"],
        To=To,
        Ta=Ta,
    )


def create_dataloaders(
    cfg: DictConfig,
    dataset: LiberoDataset,
    devices: Tuple[int, ...],
) -> Tuple[torch.utils.data.DataLoader, Optional[torch.utils.data.DataLoader]]:
    dataloader_kwargs = {
        "batch_size": cfg.training.dataloader.batch_size // max(len(devices), 1),
        "shuffle": cfg.training.dataloader.shuffle,
        "num_workers": cfg.training.dataloader.num_workers,
    }
    if cfg.training.dataloader.num_workers > 0:
        dataloader_kwargs["persistent_workers"] = cfg.training.dataloader.persistent_workers

    wrapped_dataset = DatasetWrapper(dataset)
    dataset_length = len(wrapped_dataset)

    # if dataset_length > 1:
    #     val_ratio = cfg.training.get("val_ratio", 0.05)
    #     val_size = max(int(dataset_length * val_ratio), 1)
    #     if val_size >= dataset_length:
    #         val_size = dataset_length - 1
    #     train_size = dataset_length - val_size
    #     generator = torch.Generator().manual_seed(cfg.seed)
    #     train_dataset, val_dataset = torch.utils.data.random_split(
    #         wrapped_dataset, [train_size, val_size], generator=generator
    #     )
    # else:
    #     train_dataset = wrapped_dataset
    #     val_dataset = None

    train_dataset = wrapped_dataset
    val_dataset = None
    train_loader = torch.utils.data.DataLoader(train_dataset, **dataloader_kwargs)

    val_loader = None
    if val_dataset is not None:
        val_kwargs = dataloader_kwargs.copy()
        val_kwargs["shuffle"] = False
        val_loader = torch.utils.data.DataLoader(val_dataset, **val_kwargs)

    return train_loader, val_loader


def create_policy(cfg: DictConfig, To: int, Ta: int, act_dim: int) -> GeCOModel:
    t5_hidden_dim = T5Config.from_pretrained(cfg.pretrained.t5).d_model

    nn_diffusion = DiT1dWithACICrossAttention(
        x_dim=act_dim,
        x_seq_len=Ta,
        emb_dim=768,
        d_model=384,
        n_heads=6,
        depth=12,
        timestep_emb_type="untrainable_fourier",
        timestep_emb_params={"scale": 0.2},
    )
    nn_condition = GeCOVisionLanguageCondition(
        vit_path=cfg.pretrained.vit,
        t5_hidden_dim=t5_hidden_dim,
        emb_dim=768,
        freeze=True,
        To=To,
        n_views=2,
    )

    return GeCOModel(
        nn_diffusion=nn_diffusion,
        nn_condition=nn_condition,
        x_max=torch.full((Ta, act_dim), 1.0),
        x_min=torch.full((Ta, act_dim), -1.0),
        per_action_noise=cfg.policy.per_action_noise
    )


def configure_validation(
    policy: GeCOModel,
    cfg: DictConfig,
    env_name: str,
    normalizer: Dict[str, Any],
    *,
    To: int,
    Ta: int,
    act_dim: int,
    num_act_exec: int,
    max_episode_steps: int,
) -> None:
    policy.set_validation_context(
        {
            "enabled": True,
            "env_name": env_name,
            "task_id": cfg.task_id,
            "seed": cfg.seed,
            "max_episode_steps": max_episode_steps,
            "t5_model": cfg.pretrained.t5,
            "normalizer": normalizer,
            "norm_params": tuple(cfg.constants.norm_params),
            "To": To,
            "Ta": Ta,
            "act_dim": act_dim,
            "num_act_exec": num_act_exec,
            "temperature": cfg.inference.temperature,
            "num_dummy_steps": cfg.inference.num_dummy_steps,
            "sampler_config": cfg.sampler_config,
            "stopper_config": cfg.stopper_config,
            "detector_config": cfg.get("detector_config", None),
        }
    )


def run_training(
    cfg: DictConfig,
    policy: GeCOModel,
    train_loader: torch.utils.data.DataLoader,
    val_loader: Optional[torch.utils.data.DataLoader],
    default_root_dir: Path,
    devices: Tuple[int, ...],
) -> None:
    checkpoint_dir = Path(default_root_dir)
    trainer_root_dir = Path(default_root_dir)

    wandb_logger: Optional[WandbLogger] = None
    if cfg.wandb.enabled:
        if cfg.wandb.mode is not None:
            os.environ["WANDB_MODE"] = str(cfg.wandb.mode)
        wandb_logger = WandbLogger(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            group=cfg.wandb.group,
            job_type=cfg.wandb.job_type,
            name=cfg.wandb.name,
            tags=list(cfg.wandb.tags) if cfg.wandb.tags is not None else None,
            log_model=cfg.wandb.log_model,
            save_dir=str(default_root_dir),
        )
        wandb_logger.experiment.config.update(
            OmegaConf.to_container(cfg, resolve=True),
            allow_val_change=True,
        )

        run_dir = Path(wandb_logger.experiment.dir)
        trainer_root_dir = run_dir

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        every_n_train_steps=cfg.training.get("checkpoint_interval", 2500),
        save_top_k=-1,
        filename="{step}",
    )

    trainer = L.Trainer(
        devices=devices,
        max_steps=cfg.training.steps,
        callbacks=[callback],
        default_root_dir=str(trainer_root_dir),
        precision=cfg.training.precision,
        strategy=cfg.training.strategy,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        logger=wandb_logger if wandb_logger is not None else True,
        val_check_interval=cfg.training.get("val_check_interval", 237),
    )

    if val_loader is not None:
        trainer.fit(policy, train_loader, val_loader)
    else:
        trainer.fit(policy, train_loader)


def run_inference(
    cfg: DictConfig,
    policy: GeCOModel,
    dataset: LiberoDataset,
    default_root_dir: Path,
    env_name: str,
    *,
    To: int,
    Ta: int,
    act_dim: int,
    num_act_exec: int,
    max_episode_steps: int,
) -> None:
    device = torch.device(f"cuda:{cfg.devices[0]}")
    t5_language_encoder = T5LanguageEncoder(
        pretrained_model_name_or_path=cfg.pretrained.t5,
        max_length=32,
        device=device,
    )

    normalizer = dataset.get_normalizer()
    img_norm, center_crop = build_observation_transforms(tuple(cfg.constants.norm_params))

    # import pdb; pdb.set_trace()
    ckpt_path = Path(default_root_dir) / cfg.inference.ckpt_file
    ckpt = torch.load(to_absolute_path(str(ckpt_path)), map_location="cpu", weights_only=True)
    ckpt = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    policy.load_state_dict(ckpt, strict=False)
    policy = policy.to(device).eval()

    prior = torch.zeros((1, Ta, act_dim), device=device)

    task_ids = _resolve_inference_task_ids(cfg)

    aggregate_successes = 0
    aggregate_trials = 0
    aggregate_sampling_sum = 0.0
    aggregate_sampling_count = 0
    aggregate_tp = 0
    aggregate_tn = 0
    aggregate_fp = 0
    aggregate_fn = 0
    aggregate_tp = 0
    aggregate_tn = 0
    aggregate_fp = 0
    aggregate_fn = 0
    aggregate_tp = 0
    aggregate_tn = 0
    aggregate_fp = 0
    aggregate_fn = 0
    aggregate_tp = 0
    aggregate_tn = 0
    aggregate_fp = 0
    aggregate_fn = 0
    task_results: List[Dict[str, Any]] = []

    for task_id in task_ids:
        env = gym.make(
            env_name,
            task_id=task_id,
            image_size=224,
            require_depth=False,
            require_point_cloud=False,
            seed=cfg.seed,
            max_episode_steps=max_episode_steps,
        )
        task_description = env.task_description
        num_trials = env.num_init_states
        cprint(f"TASK {task_id}: {task_description}", "green", attrs=["bold"])

        lang_emb, lang_mask = t5_language_encoder([task_description])

        success: list[bool] = []
        sampling_steps_records: list[float] = []
        predicted_success: list[bool] = []
        tp = fp = fn = tn = 0

        try:
            for init_state_id in range(num_trials):
                dummy_steps = 0
                obs, all_done, all_rew = env.reset(init_state_id=init_state_id), False, 0
                trial_pred_success = True

                image, image_ego = process_observation(
                    obs,
                    device=device,
                    To=To,
                    img_norm=img_norm,
                    center_crop=center_crop,
                )
                image = torch.cat([image, image_ego], dim=1)

                while not np.all(all_done):
                    act, log = policy.sample(
                        prior,
                        condition_cfg={
                            "image": image,
                            "language_embedding": lang_emb,
                            "language_mask": lang_mask,
                        },
                        use_ema=False,
                        temperature=cfg.inference.temperature,
                        sampler_config=cfg.sampler_config,
                        stopper_config=cfg.stopper_config,
                        detector_config=cfg.get("detector_config"),
                        scheduler_config=cfg.scheduler_config,
                    )
                    sampling_steps_records.append(log.get("avg_steps", 0.0))
                    detector_info = log.get("detector", {})
                    call_pred_success = True
                    if detector_info:
                        is_ood = detector_info.get("is_ood", [])
                        if isinstance(is_ood, (list, tuple)) and is_ood:
                            call_pred_success = not bool(is_ood[0])
                        elif isinstance(is_ood, bool):
                            call_pred_success = not is_ood
                    trial_pred_success = trial_pred_success and call_pred_success
                    act = normalizer["action"].unnormalize(act.cpu().numpy())

                    if dummy_steps < cfg.inference.num_dummy_steps:
                        act = np.zeros((1, num_act_exec, act_dim), dtype=np.float32)
                        dummy_steps += 1

                    for i in range(num_act_exec):
                        next_obs, rew, done, _ = env.step(act[0, i])
                        all_done = np.logical_or(all_done, done)
                        all_rew += rew

                        if i >= num_act_exec - To:
                            this_image, this_image_ego = process_observation(
                                next_obs,
                                device=device,
                                To=To,
                                img_norm=img_norm,
                                center_crop=center_crop,
                            )
                            image[:, i - num_act_exec + To] = this_image[:, 0]
                            image[:, i - num_act_exec + To * 2] = this_image_ego[:, 0]

                        if np.all(all_done):
                            break
                actual_success = bool(all_rew)
                print (f"  Trial {init_state_id}: Success={actual_success}")
                success.append(actual_success)
                predicted_success.append(bool(trial_pred_success))
                if actual_success:
                    if trial_pred_success:
                        tp += 1
                    else:
                        fn += 1
                else:
                    if trial_pred_success:
                        fp += 1
                    else:
                        tn += 1
        finally:
            env.close()
        success_count = int(np.sum(success))
        success_rate = float(success_count / num_trials) if num_trials > 0 else 0.0
        sampling_sum = float(np.sum(sampling_steps_records))
        avg_sampling_steps = (
            float(np.mean(sampling_steps_records)) if sampling_steps_records else 0.0
        )

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1_score = (
            float(2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        task_results.append(
            {
                "task_id": task_id,
                "task_description": task_description,
                "success_rate": success_rate,
                "avg_sampling_steps": avg_sampling_steps,
                "success_count": success_count,
                "num_trials": num_trials,
                "sampling_sum": sampling_sum,
                "sampling_count": len(sampling_steps_records),
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "true_positive_count": tp,
                "true_negative_count": tn,
                "false_positive_count": fp,
                "false_negative_count": fn,
            }
        )

        aggregate_successes += success_count
        aggregate_trials += num_trials
        aggregate_sampling_sum += sampling_sum
        aggregate_sampling_count += len(sampling_steps_records)
        aggregate_tp += tp
        aggregate_tn += tn
        aggregate_fp += fp
        aggregate_fn += fn

        print(f"  Success rate: {success_rate}")
        print(f"  Average sampling steps: {avg_sampling_steps}")

    overall_success_rate = (
        float(aggregate_successes / aggregate_trials)
        if aggregate_trials > 0
        else 0.0
    )
    overall_avg_sampling_steps = (
        float(aggregate_sampling_sum / aggregate_sampling_count)
        if aggregate_sampling_count > 0
        else 0.0
    )
    overall_precision = (
        float(aggregate_tp / (aggregate_tp + aggregate_fp))
        if (aggregate_tp + aggregate_fp) > 0
        else 0.0
    )
    overall_recall = (
        float(aggregate_tp / (aggregate_tp + aggregate_fn))
        if (aggregate_tp + aggregate_fn) > 0
        else 0.0
    )
    overall_f1 = (
        float(2 * overall_precision * overall_recall / (overall_precision + overall_recall))
        if (overall_precision + overall_recall) > 0
        else 0.0
    )

    print("==== Inference summary ====")
    for result in task_results:
        print(
            f"Task {result['task_id']}: success_rate={result['success_rate']:.4f}, "
            f"avg_sampling_steps={result['avg_sampling_steps']:.4f}, "
            f"f1_score={result['f1_score']:.4f}"
        )
    print(f"Overall success rate: {overall_success_rate}")
    print(f"Overall average sampling steps: {overall_avg_sampling_steps}")
    print(
        "Overall detection metrics: "
        f"precision={overall_precision:.4f}, "
        f"recall={overall_recall:.4f}, "
        f"f1={overall_f1:.4f}, "
        f"false_positive={aggregate_fp}, false_negative={aggregate_fn}"
    )



# -*- coding: utf-8 -*-
"""
Parallel inference (multi-process) with CUDA-safe spawn and FD-safe payloads.

Key points:
- Each worker constructs its own env, encoder, and model, and loads the checkpoint.
- We DO NOT pass any tensors or torch storages across process boundaries.
- Normalizer is serialized to a pure-Python spec (lists of floats), and we unnormalize via numpy.
- PyTorch sharing strategy is set to 'file_system' to avoid FD explosion.
- Results returned are pure Python scalars (ints/floats/str), no tensors.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.multiprocessing as tmp

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

from omegaconf import DictConfig, OmegaConf

# ----------------------------- Helpers (pure Python spec) -----------------------------

def _to_list_f32(x) -> List[float]:
    """Convert torch/np array to Python list[float32]."""
    import numpy as _np
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = _np.asarray(x, dtype=_np.float32)
    return x.tolist()


def _make_normalizer_spec(dataset: LiberoDataset, act_dim: int) -> Dict[str, Any]:
    """
    Create a pure-Python description of the action normalizer used by the dataset.
    We try (mean, std) first. If not available, we fallback to probing an affine mapping using unnormalize.
    """
    an = dataset.get_normalizer()["action"]
    # Preferred: mean/std
    try:
        mean = getattr(an, "mean", an["mean"])
        std = getattr(an, "std", an["std"])
        spec = {
            "kind": "zscore",
            "mean": _to_list_f32(mean),
            "std": _to_list_f32(std),
        }
        return spec
    except Exception:
        pass

    # Fallback: probe using unnormalize(0) and unnormalize(1) along each dimension
    # We assume unnormalize is defined like: (N,T,act_dim) -> same shape.
    a0 = np.zeros((1, 1, act_dim), dtype=np.float32)
    a1 = np.ones((1, 1, act_dim), dtype=np.float32)
    b0 = an.unnormalize(a0)[0, 0]  # -> numpy
    b1 = an.unnormalize(a1)[0, 0]
    scale = (b1 - b0).astype(np.float32)
    bias = b0.astype(np.float32)
    spec = {
        "kind": "affine01",
        "bias": bias.tolist(),
        "scale": scale.tolist(),
    }
    return spec


def _unnormalize_action(act_np: np.ndarray, spec: Dict[str, Any]) -> np.ndarray:
    """
    act_np: (1, Ta_exec, act_dim) numpy array.
    Returns unnormalized action with the same shape (numpy).
    """
    if spec["kind"] == "zscore":
        mean = np.asarray(spec["mean"], dtype=np.float32)
        std = np.asarray(spec["std"], dtype=np.float32)
        return act_np * std[None, None, :] + mean[None, None, :]
    else:
        bias = np.asarray(spec["bias"], dtype=np.float32)
        scale = np.asarray(spec["scale"], dtype=np.float32)
        return act_np * scale[None, None, :] + bias[None, None, :]


# ----------------------------- Worker payloads -----------------------------

@dataclass
class _WorkerInputs:
    cfg_dict: dict
    default_root_dir: str
    env_name: str
    To: int
    Ta: int
    act_dim: int
    num_act_exec: int
    max_episode_steps: int
    normalizer_spec: Dict[str, Any]  # pure Python dict (lists of floats)
    task_id: int
    detector_config: Optional[Dict[str, Any]]


# ----------------------------- Worker function -----------------------------

import json
from PIL import Image  # used to save image artifacts


def _eval_single_task_worker(
    worker_in: _WorkerInputs,
    policy_factory: Callable[[], "GeCOModel"],
) -> Dict[str, Any]:
    """
    Runs a single task_id in a separate process.
    Note: EVERYTHING needed is re-constructed inside this process.
    """
    # Make sure PyTorch does not use FD-based sharing in this process
    tmp.set_sharing_strategy("file_system")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Basic CPU thread hygiene
    import torch.backends.cudnn as cudnn
    torch.set_num_threads(1)
    cudnn.benchmark = True

    cfg = OmegaConf.create(worker_in.cfg_dict)
    set_seed(cfg.seed + worker_in.task_id)
    device = torch.device(f"cuda:{cfg.devices[0]}")

    # Transforms / encoder
    img_norm, center_crop = build_observation_transforms(tuple(cfg.constants.norm_params))
    t5_language_encoder = T5LanguageEncoder(
        pretrained_model_name_or_path=cfg.pretrained.t5,
        max_length=32,
        device=device,
    )

    # Build policy and load weights
    policy = policy_factory()
    ckpt_path = Path(worker_in.default_root_dir) / cfg.inference.ckpt_file
    ckpt = torch.load(to_absolute_path(str(ckpt_path)), map_location="cpu", weights_only=True)
    ckpt = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    policy.load_state_dict(ckpt, strict=False)
    policy = policy.to(device).eval()

    # Prior on device
    prior = torch.zeros((1, worker_in.Ta, worker_in.act_dim), device=device)

    # Env
    print (f"max_episode_steps: {worker_in.max_episode_steps}", file=sys.stderr)
    env = gym.make(
        worker_in.env_name,
        task_id=worker_in.task_id,
        image_size=224,
        require_depth=False,
        require_point_cloud=False,
        seed=cfg.seed,
        max_episode_steps=worker_in.max_episode_steps,
    )
    collected_episode_scores = []      # per-timestep scores (used for state-distribution plots)
    task_description = env.task_description
    num_trials = env.num_init_states
    max_init_states = cfg.inference.get("max_init_states", None)
    if max_init_states is not None:
        num_trials = min(int(num_trials), int(max_init_states))
    cprint(f"[PID {os.getpid()}] TASK {worker_in.task_id}: {task_description}", "green", attrs=["bold"])
    lang_emb, lang_mask = t5_language_encoder([task_description])
    all_trials_steps_history: List[List[float]] = []
    success: List[bool] = []
    sampling_steps_records: List[float] = []
    predicted_success: List[bool] = []
    tp = fp = fn = tn = 0
    scores: List[float] = []
    try:
        for init_state_id in range(num_trials):
            dummy_steps = 0
            current_trial_steps: List[float] = []
            obs, all_done, all_rew = env.reset(init_state_id=init_state_id), False, 0
            single_episode_scores = []
            image, image_ego = process_observation(
                obs,
                device=device,
                To=worker_in.To,
                img_norm=img_norm,
                center_crop=center_crop,
            )
            image = torch.cat([image, image_ego], dim=1)

            # Rollout
            trial_pred_success = True
            inference_step_cnt = 0
            # Moving-average OOD-flag parameters (calibrated to ~90% TNR in simulation)
            STOPPER_WINDOW_SIZE = 5
            STOPPER_THRESHOLD = 0.5876
            uncertainty_buffer = []
            trial_pred_success = True
            inference_step_cnt = 0
            while not np.all(all_done):

                act, log = policy.sample(
                    prior,
                    condition_cfg={
                        "image": image,
                        "language_embedding": lang_emb,
                        "language_mask": lang_mask,
                    },
                    use_ema=False,
                    temperature=cfg.inference.temperature,
                    sampler_config=cfg.sampler_config,
                    stopper_config=cfg.stopper_config,
                    detector_config=worker_in.detector_config,
                    scheduler_config=cfg.scheduler_config,
                )
                step_val = float(log.get("avg_steps", 0.0))
                sampling_steps_records.append(step_val)
                current_trial_steps.append(step_val)

                detector_info = log.get("detector", {})
                if detector_info:
                    history = detector_info.get("details", {}).get("history", [])

                    if history:
                        single_episode_scores.append(history)

                        # Use the residual norm at step 10 (or the last step if shorter)
                        if len(history) > 10:
                            current_uncertainty = float(history[10])
                        else:
                            current_uncertainty = float(history[-1])

                        uncertainty_buffer.append(current_uncertainty)

                        # Keep the buffer at most STOPPER_WINDOW_SIZE long
                        if len(uncertainty_buffer) > STOPPER_WINDOW_SIZE:
                            uncertainty_buffer.pop(0)

                        # Only fire the trigger once the buffer is full (avoids early-start noise)
                        if len(uncertainty_buffer) == STOPPER_WINDOW_SIZE:
                            avg_val = sum(uncertainty_buffer) / STOPPER_WINDOW_SIZE

                            if avg_val > STOPPER_THRESHOLD:
                                print(f"[PID {os.getpid()}] Trial {init_state_id}: EARLY STOP (MA={avg_val:.4f} > {STOPPER_THRESHOLD}) at step {inference_step_cnt}")
                                trial_pred_success = False
                # if trial_pred_success == False:
                #     break

                # Unnormalize with pure numpy (no tensors across processes)
                act_np = act.detach().cpu().numpy()
                act_np = _unnormalize_action(act_np, worker_in.normalizer_spec)

                if dummy_steps < cfg.inference.num_dummy_steps:
                    act_np = np.zeros((1, worker_in.num_act_exec, worker_in.act_dim), dtype=np.float32)
                    dummy_steps += 1
                inference_step_cnt += 1
                for i in range(worker_in.num_act_exec):
                    next_obs, rew, done, _ = env.step(act_np[0, i])
                    all_done = np.logical_or(all_done, done)
                    all_rew += rew

                    # Sliding window for image stacks
                    if i >= worker_in.num_act_exec - worker_in.To:
                        this_image, this_image_ego = process_observation(
                            next_obs,
                            device=device,
                            To=worker_in.To,
                            img_norm=img_norm,
                            center_crop=center_crop,
                        )
                        image[:, i - worker_in.num_act_exec + worker_in.To] = this_image[:, 0]
                        image[:, i - worker_in.num_act_exec + worker_in.To * 2] = this_image_ego[:, 0]

                    if np.all(all_done):
                        break
                obs = next_obs

            actual_success = bool(all_rew)
            print(f"[PID {os.getpid()}]  Trial {init_state_id}: Success={actual_success} Predicted Success={trial_pred_success}")
            success.append(actual_success)
            predicted_success.append(bool(trial_pred_success))
            collected_episode_scores.append(single_episode_scores)
            if actual_success:
                if trial_pred_success:
                    tp += 1
                else:
                    fn += 1
            else:
                if trial_pred_success:
                    fp += 1
                else:
                    tn += 1
            all_trials_steps_history.append(current_trial_steps)
    finally:
        env.close()
    # Pure-Python summary
    all_trials_steps_history = all_trials_steps_history[:8]
    success_count = int(np.sum(success))
    success_rate = float(success_count / num_trials) if num_trials > 0 else 0.0
    avg_sampling_steps = float(np.mean(sampling_steps_records)) if sampling_steps_records else 0.0
    sampling_sum = float(np.sum(sampling_steps_records))
    sampling_count = len(sampling_steps_records)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1_score = (
        float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    )

    return {
        "task_id": int(worker_in.task_id),
        "task_description": str(task_description),
        "success_rate": float(success_rate),
        "avg_sampling_steps": float(avg_sampling_steps),
        "success_count": int(success_count),
        "num_trials": int(num_trials),
        "sampling_sum": float(sampling_sum),
        "sampling_count": int(sampling_count),
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "true_positive_count": tp,
        "true_negative_count": tn,
        "false_positive_count": fp,
        "false_negative_count": fn,
        "all_trials_steps_history": all_trials_steps_history,
        "collected_episode_scores": collected_episode_scores,
    }

def run_inference_parallel(
    cfg: DictConfig,
    policy_factory: Callable[[], "GeCOModel"],  # build a fresh model inside each worker
    dataset: Optional[LiberoDataset],
    default_root_dir: Path,
    env_name: str,
    *,
    To: int,
    Ta: int,
    act_dim: int,
    num_act_exec: int,
    max_episode_steps: int,
    max_workers: int = 5,
) -> None:
    """
    Parallel version: evaluate multiple task_ids concurrently using processes.
    - Each worker holds its own env, encoder and model (safest for Gym + CUDA).
    - Set max_workers based on GPU memory (start with 2~5).
    """
    # CUDA-safe start method and FD-friendly sharing strategy
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        # already set
        pass
    tmp.set_sharing_strategy("file_system")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Serialize cfg to plain dict for inter-process passing
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    if cfg.inference.get("normalizer_file"):
        metadata_path = Path(to_absolute_path(cfg.inference.normalizer_file))
        metadata = json.loads(metadata_path.read_text())
        if metadata["task_suite"] != cfg.task_suite:
            raise ValueError("The action normalizer must match task_suite")
        normalizer_spec = metadata["action_normalizer"]
    elif dataset is not None:
        normalizer_spec = _make_normalizer_spec(dataset, act_dim)
    else:
        raise ValueError("Inference requires a dataset or an action normalizer")

    # Task list
    task_ids = _resolve_inference_task_ids(cfg)

    # Compose worker inputs
    inputs: List[_WorkerInputs] = []
    for task_id in task_ids:
        inputs.append(_WorkerInputs(
            cfg_dict=cfg_dict,
            default_root_dir=str(default_root_dir),
            env_name=env_name,
            To=To,
            Ta=Ta,
            act_dim=act_dim,
            num_act_exec=num_act_exec,
            max_episode_steps=max_episode_steps,
            normalizer_spec=normalizer_spec,
            task_id=int(task_id),
            detector_config=cfg.get("detector_config"),
        ))

    # Aggregates
    task_results: List[Dict[str, Any]] = []
    aggregate_successes = 0
    aggregate_trials = 0
    aggregate_sampling_sum = 0.0
    aggregate_sampling_count = 0
    aggregate_tp = 0
    aggregate_tn = 0
    aggregate_fp = 0
    aggregate_fn = 0
    global_step_scores = []
    # Create master visualization index file
    vis_index_path = Path(default_root_dir) / "vis_data" / "index.json"
    if not vis_index_path.parent.exists():
        vis_index_path.parent.mkdir(parents=True)
    # Fan-out
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp.get_context("spawn")) as ex:
        futures = [ex.submit(_eval_single_task_worker, inp, policy_factory) for inp in inputs]
        for fut in as_completed(futures):
            result = fut.result()
            task_results.append(result)

            # Aggregate
            aggregate_successes += result["success_count"]
            aggregate_trials += result["num_trials"]
            aggregate_sampling_sum += result["sampling_sum"]
            aggregate_sampling_count += result["sampling_count"]
            aggregate_tp += result.get("true_positive_count", 0)
            aggregate_tn += result.get("true_negative_count", 0)
            aggregate_fp += result.get("false_positive_count", 0)
            aggregate_fn += result.get("false_negative_count", 0)
            global_step_scores.extend(result.get("collected_episode_scores", []))
            print(f"  Task {result['task_id']} done: success_rate={result['success_rate']:.4f}, "
                  f"avg_sampling_steps={result['avg_sampling_steps']:.4f}")
            # if "all_trials_steps_history" in result:
            #                 save_task_plot(
            #                     task_id=result['task_id'], 
            #                     task_description=result.get('task_description', ''), 
            #                     all_trials_steps_history=result['all_trials_steps_history'],
            #                     save_dir=default_root_dir
            #                 )
            # else:
            #     print(f"Warning: No step history returned for task {result['task_id']}")
    # Summary (same format as your original)
    overall_success_rate = float(aggregate_successes / aggregate_trials) if aggregate_trials > 0 else 0.0
    overall_avg_sampling_steps = float(aggregate_sampling_sum / aggregate_sampling_count) if aggregate_sampling_count > 0 else 0.0
    overall_precision = (
        float(aggregate_tp / (aggregate_tp + aggregate_fp))
        if (aggregate_tp + aggregate_fp) > 0
        else 0.0
    )
    overall_recall = (
        float(aggregate_tp / (aggregate_tp + aggregate_fn))
        if (aggregate_tp + aggregate_fn) > 0
        else 0.0
    )
    overall_f1 = (
        float(2 * overall_precision * overall_recall / (overall_precision + overall_recall))
        if (overall_precision + overall_recall) > 0
        else 0.0
    )
    master_index = []
    for r in sorted(task_results, key=lambda x: x["task_id"]):
        master_index.append({
            "task_id": r["task_id"],
            "description": r["task_description"],
            "success_rate": r["success_rate"],
            "path": f"task_{r['task_id']}"
        })
    # with open(vis_index_path, "w") as f:
    #     json.dump(master_index, f, indent=2)
    print("==== Inference summary ====")
    for r in sorted(task_results, key=lambda x: x["task_id"]):
        print(
            f"Task {r['task_id']}: success_rate={r['success_rate']:.4f}, "
            f"avg_sampling_steps={r['avg_sampling_steps']:.4f}, "
            f"f1_score={r.get('f1_score', 0.0):.4f}"
        )
    print(f"Overall success rate: {overall_success_rate:.4f}")
    print(f"Overall average sampling steps: {overall_avg_sampling_steps:.4f}")
    print(
        "Overall detection metrics: "
        f"precision={overall_precision:.4f}, "
        f"recall={overall_recall:.4f}, "
        f"f1={overall_f1:.4f}, "
        f"false_positive={aggregate_fp}, false_negative={aggregate_fn}"
    )
    # print tp fp fn tn
    print (f"  TP={aggregate_tp} FP={aggregate_fp} TN={aggregate_tn} FN={aggregate_fn}")

    save_path = Path(default_root_dir) / f"scores_{env_name}.npz"
    
    # Explicitly specify dtype=object so NumPy stores ragged per-episode lists
    # as Python objects instead of trying to align them into a regular array.
    np.savez(
        save_path, 
        step_scores=np.array(global_step_scores, dtype=object),
    )
    print(f"Saved ragged scores to {save_path}")
