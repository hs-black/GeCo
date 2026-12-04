"""High level helpers for training and evaluating the GeCO policy."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from transformers import T5Config

from policy.observation import build_observation_transforms, process_observation
from policy.vision_language import GeCOVisionLanguageCondition
from utils import DatasetWrapper, T5LanguageEncoder

from .model import GeCOModel
from .rollout import run_episode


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

    train_loader = torch.utils.data.DataLoader(DatasetWrapper(dataset), **dataloader_kwargs)
    return train_loader, None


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
            "scheduler_config": cfg.scheduler_config,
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

        trainer_root_dir = Path(wandb_logger.experiment.dir)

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


@dataclass
class _TaskResult:
    task_id: int
    trials: int = 0
    successes: int = 0
    refinement_steps: float = 0.0
    planning_calls: int = 0


def _make_normalizer_spec(dataset, act_dim):
    normalizer = dataset.get_normalizer()["action"]
    if isinstance(normalizer, dict) and "mean" in normalizer and "std" in normalizer:
        return {
            "kind": "zscore",
            "mean": torch.as_tensor(normalizer["mean"]).detach().cpu().float().tolist(),
            "std": torch.as_tensor(normalizer["std"]).detach().cpu().float().tolist(),
        }
    # Capture the affine action transform without passing dataset tensors to workers.
    zeros = np.zeros((1, 1, act_dim), dtype=np.float32)
    bias = normalizer.unnormalize(zeros)[0, 0]
    scale = normalizer.unnormalize(np.ones_like(zeros))[0, 0] - bias
    return {"kind": "affine01", "bias": bias.tolist(), "scale": scale.tolist()}


def _action_transform(spec):
    if spec["kind"] == "zscore":
        bias, scale = spec["mean"], spec["std"]
    elif spec["kind"] == "affine01":
        bias, scale = spec["bias"], spec["scale"]
    else:
        raise ValueError(f"Unsupported action normalizer: {spec['kind']}")
    bias = np.asarray(bias, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    return lambda actions: actions * scale + bias


def _load_policy(policy, checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    policy.load_state_dict(state.get("state_dict", state), strict=False)
    return policy.to(device).eval()


def _evaluate_task(
    cfg, policy, encoder, unnormalize, env_name, task_id, *, To, Ta, act_dim, num_act_exec, max_episode_steps
):
    device = policy.device
    prior = torch.zeros((1, Ta, act_dim), device=device)
    norm, crop = build_observation_transforms(tuple(cfg.constants.norm_params))
    observe = partial(process_observation, To=To, device=device, img_norm=norm, center_crop=crop)
    sample = partial(
        policy.sample,
        use_ema=False,
        temperature=cfg.inference.temperature,
        sampler_config=cfg.sampler_config,
        stopper_config=cfg.stopper_config,
        scheduler_config=cfg.scheduler_config,
        detector_config=cfg.get("detector_config"),
    )
    result = _TaskResult(task_id)
    env = gym.make(
        env_name,
        task_id=task_id,
        image_size=224,
        require_depth=False,
        require_point_cloud=False,
        seed=cfg.seed,
        max_episode_steps=max_episode_steps,
    )
    with closing(env):
        language = encoder([env.task_description])
        num_trials = env.num_init_states
        limit = cfg.inference.get("max_init_states")
        if limit is not None:
            num_trials = min(num_trials, int(limit))
        print(f"Task {task_id}: {env.task_description}", flush=True)
        for init_state_id in range(num_trials):
            success, steps, calls = run_episode(
                env,
                init_state_id,
                sample,
                observe,
                unnormalize,
                prior,
                language,
                num_act_exec=num_act_exec,
                num_dummy_steps=cfg.inference.num_dummy_steps,
                To=To,
            )
            result.trials += 1
            result.successes += int(success)
            result.refinement_steps += steps
            result.planning_calls += calls
    return result


def _print_summary(results):
    total_trials = total_successes = total_calls = 0
    total_steps = 0.0
    for task in sorted(results, key=lambda r: r.task_id):
        success_rate = task.successes / task.trials if task.trials else 0.0
        avg_steps = task.refinement_steps / task.planning_calls if task.planning_calls else 0.0
        print(f"Task {task.task_id}: success_rate={success_rate:.4f}, avg_sampling_steps={avg_steps:.4f}")
        total_trials += task.trials
        total_successes += task.successes
        total_calls += task.planning_calls
        total_steps += task.refinement_steps
    success_rate = total_successes / total_trials if total_trials else 0.0
    avg_steps = total_steps / total_calls if total_calls else 0.0
    print(f"Overall success rate: {success_rate:.4f}")
    print(f"Overall average sampling steps: {avg_steps:.4f}")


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
    """Evaluate an existing policy in the current process."""
    device = torch.device(f"cuda:{cfg.devices[0]}")
    encoder = T5LanguageEncoder(cfg.pretrained.t5, max_length=32, device=device)
    checkpoint = Path(default_root_dir) / cfg.inference.ckpt_file
    policy = _load_policy(policy, to_absolute_path(str(checkpoint)), device)
    unnormalize = dataset.get_normalizer()["action"].unnormalize
    results = [
        _evaluate_task(
            cfg,
            policy,
            encoder,
            unnormalize,
            env_name,
            task_id,
            To=To,
            Ta=Ta,
            act_dim=act_dim,
            num_act_exec=num_act_exec,
            max_episode_steps=max_episode_steps,
        )
        for task_id in _resolve_inference_task_ids(cfg)
    ]
    _print_summary(results)


def _eval_single_task_worker(
    task_id,
    *,
    cfg_dict,
    policy_factory,
    checkpoint,
    normalizer_spec,
    env_name,
    To,
    Ta,
    act_dim,
    num_act_exec,
    max_episode_steps,
):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    cfg = OmegaConf.create(cfg_dict)
    set_seed(cfg.seed + task_id)
    device = torch.device(f"cuda:{cfg.devices[0]}")
    encoder = T5LanguageEncoder(cfg.pretrained.t5, max_length=32, device=device)
    policy = _load_policy(policy_factory(), checkpoint, device)
    return _evaluate_task(
        cfg,
        policy,
        encoder,
        _action_transform(normalizer_spec),
        env_name,
        task_id,
        To=To,
        Ta=Ta,
        act_dim=act_dim,
        num_act_exec=num_act_exec,
        max_episode_steps=max_episode_steps,
    )


def run_inference_parallel(
    cfg: DictConfig,
    policy_factory: Callable[[], GeCOModel],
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
    """Evaluate tasks in spawned processes with one policy per task."""
    if cfg.inference.get("normalizer_file"):
        metadata = json.loads(Path(to_absolute_path(cfg.inference.normalizer_file)).read_text())
        if metadata["task_suite"] != cfg.task_suite:
            raise ValueError("The action normalizer must match task_suite")
        normalizer_spec = metadata["action_normalizer"]
    elif dataset is not None:
        normalizer_spec = _make_normalizer_spec(dataset, act_dim)
    else:
        raise ValueError("Inference requires a dataset or an action normalizer")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    checkpoint = Path(default_root_dir) / cfg.inference.ckpt_file
    evaluate = partial(
        _eval_single_task_worker,
        cfg_dict=OmegaConf.to_container(cfg, resolve=True),
        checkpoint=to_absolute_path(str(checkpoint)),
        policy_factory=policy_factory,
        normalizer_spec=normalizer_spec,
        env_name=env_name,
        To=To,
        Ta=Ta,
        act_dim=act_dim,
        num_act_exec=num_act_exec,
        max_episode_steps=max_episode_steps,
    )
    task_ids = _resolve_inference_task_ids(cfg)
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=torch.multiprocessing.get_context("spawn")) as pool:
        _print_summary(pool.map(evaluate, task_ids))
