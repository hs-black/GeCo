from __future__ import annotations

from functools import partial
from typing import Callable, Tuple

import hydra
from omegaconf import DictConfig, ListConfig, OmegaConf

from cleandiffuser.utils import set_seed

from geco.pipeline import (
    configure_validation,
    create_dataloaders,
    create_dataset,
    create_policy,
    resolve_paths,
    run_inference_parallel,
    run_training,
)


def _as_tuple(devices) -> Tuple[int, ...]:
    if isinstance(devices, ListConfig):
        devices = list(devices)
    if isinstance(devices, (list, tuple)):
        return tuple(devices)
    return (int(devices),)


def make_policy_from_cfg(cfg_dict: dict, To: int, Ta: int, act_dim: int) -> "GeCOModel":
    """Top-level factory function used by parallel inference workers.

    Reconstructs a DictConfig from a plain dict and builds a fresh GeCOModel
    without loading weights (weights are loaded inside each worker).
    """
    cfg: DictConfig = OmegaConf.create(cfg_dict)
    return create_policy(cfg, To=To, Ta=Ta, act_dim=act_dim)


def build_policy_factory(cfg: DictConfig, To: int, Ta: int, act_dim: int) -> Callable[[], "GeCOModel"]:
    """Returns a zero-arg, picklable factory for GeCOModel."""
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    return partial(make_policy_from_cfg, cfg_dict, To, Ta, act_dim)


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)

    dataset_path, default_root_dir, env_name = resolve_paths(cfg)
    To = cfg.constants.To
    Ta = cfg.constants.Ta
    num_act_exec = cfg.constants.num_act_exec
    max_episode_steps = 600 if "10" in cfg.task_suite or 'goal' in cfg.task_suite else 300

    act_dim = 7

    devices = _as_tuple(cfg.devices)

    if cfg.mode == "training":
        dataset = create_dataset(cfg, dataset_path, To, Ta)
        policy = create_policy(cfg, To, Ta, act_dim)
        train_loader, val_loader = create_dataloaders(cfg, dataset, devices)
        normalizer = dataset.get_normalizer()
        configure_validation(
            policy,
            cfg,
            env_name,
            normalizer,
            To=To,
            Ta=Ta,
            act_dim=act_dim,
            num_act_exec=num_act_exec,
            max_episode_steps=max_episode_steps,
        )
        run_training(cfg, policy, train_loader, val_loader, default_root_dir, devices)
    elif cfg.mode == "inference":
        dataset = None
        if not cfg.inference.normalizer_file:
            dataset = create_dataset(cfg, dataset_path, To, Ta)
        policy_factory = build_policy_factory(cfg, To, Ta, act_dim)
        run_inference_parallel(
            cfg,
            policy_factory=policy_factory,
            dataset=dataset,
            default_root_dir=default_root_dir,
            env_name=env_name,
            To=To, Ta=Ta, act_dim=act_dim,
            num_act_exec=num_act_exec,
            max_episode_steps=max_episode_steps,
            max_workers=cfg.inference.max_workers,
        )
    else:
        raise ValueError(f"Unsupported mode: {cfg.mode}")


if __name__ == "__main__":
    main()
