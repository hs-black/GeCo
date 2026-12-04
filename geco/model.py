"""GeCO time-unconditional flow-matching policy Lightning module."""
from __future__ import annotations

from typing import Any, Dict, Optional, Union
import cleandiffuser.env.libero
import gym
import numpy as np
import torch
import torch.nn as nn
from cleandiffuser.classifier import BaseClassifier
from cleandiffuser.diffusion.basic import DiffusionModel
from cleandiffuser.nn_condition import BaseNNCondition
from cleandiffuser.nn_diffusion import BaseNNDiffusion
from cleandiffuser.utils import TensorDict

from policy.geco import create_transport
from policy.geco_detectors import create_detector
from policy.geco_samplers import create_sampler
from policy.geco_step_schedulers import create_step_scheduler
from policy.geco_stoppers import create_stopper
from policy.observation import build_observation_transforms, process_observation
from utils import T5LanguageEncoder


class GeCOModel(DiffusionModel):
    def __init__(
        self,
        nn_diffusion: BaseNNDiffusion,
        nn_condition: Optional[BaseNNCondition] = None,
        fix_mask: Optional[torch.Tensor] = None,
        loss_weight: Optional[torch.Tensor] = None,
        classifier: Optional[BaseClassifier] = None,
        ema_rate: float = 0.995,
        optimizer_params: Optional[dict] = None,
        x_max: Optional[torch.Tensor] = None,
        x_min: Optional[torch.Tensor] = None,
        *,
        path_type: str = "Linear",
        prediction: str = "velocity",
        geco_loss_weight: Optional[Any] = None,
        train_eps: Optional[float] = None,
        sample_eps: Optional[float] = None,
        per_action_noise: bool = False,
    ) -> None:
        super().__init__(
            nn_diffusion,
            nn_condition,
            fix_mask,
            loss_weight,
            classifier,
            ema_rate,
            optimizer_params,
        )

        assert classifier is None, "GeCO does not support classifier-guidance."

        self.x_max = nn.Parameter(x_max, requires_grad=False) if x_max is not None else None
        self.x_min = nn.Parameter(x_min, requires_grad=False) if x_min is not None else None

        self.transport = create_transport(
            path_type=path_type,
            prediction=prediction,
            loss_weight=geco_loss_weight,
            train_eps=train_eps,
            sample_eps=sample_eps,
        )

        self.per_action_noise = per_action_noise
        self.validation_context: Dict[str, Any] = {}

    @property
    def clip_pred(self) -> bool:
        return (self.x_max is not None) or (self.x_min is not None)

    # ==================== Training: Straighten Flow ======================

    def loss(
        self,
        x0: torch.Tensor,
        condition: Optional[Union[torch.Tensor, Dict]] = None,
    ) -> torch.Tensor:
        condition = self.model["condition"](condition) if condition is not None else None

        if self.per_action_noise:
            original_shape = x0.shape
            flattened_traj = x0.reshape(-1, 1)
            t, x0_samp, x1_samp = self.transport.sample(flattened_traj)
            t, xt, ut = self.transport.path_sampler.plan(t, x0_samp, x1_samp)
            ct = self.transport.get_ct(t)
            xt = xt.view(original_shape)
            ut = ut.view(original_shape)
            ct = ct.view(original_shape)
        else:
            t, x0_samp, x1_samp = self.transport.sample(x0)
            t, xt, ut = self.transport.path_sampler.plan(t, x0_samp, x1_samp)
            ct = self.transport.get_ct(t)[:, None, None]
        ut = ut * ct
        loss = (self.model["diffusion"](xt, torch.zeros(xt.shape[0], device=xt.device), condition) - ut) ** 2
        return (loss * (1 - self.fix_mask) * self.loss_weight).mean()

    def update_diffusion(
        self,
        x0: torch.Tensor,
        condition_cfg: Optional[torch.Tensor] = None,
        update_ema: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        return super().update_diffusion(x0, condition_cfg, update_ema)

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        assert isinstance(batch, dict) and "x0" in batch.keys(), (
            "The batch should contain the key `x0` for the input data."
        )

        x0 = batch["x0"]
        condition_cfg = batch.get("condition_cfg", None)

        loss_diffusion = self.loss(x0, condition_cfg)
        self.log("diffusion_loss", loss_diffusion, prog_bar=True)

        if self.ema_update_schedule(batch_idx):
            self.ema_update()

        return loss_diffusion

    # ==================== Sampling: Solving a straight ODE flow ======================

    def sample(
        self,
        prior: torch.Tensor,
        x1: Optional[torch.Tensor] = None,
        sampler_config: Optional[dict] = None,
        stopper_config: Optional[dict] = None,
        scheduler_config: Optional[dict] = None,
        detector_config: Optional[dict] = None,
        use_ema: bool = True,
        temperature: float = 1.0,
        condition_cfg: Optional[Union[torch.Tensor, TensorDict]] = None,
        mask_cfg: Optional[Union[torch.Tensor, TensorDict]] = None,
        requires_grad: bool = False,
        record_history: bool = False,
    ) -> tuple[torch.Tensor, Dict[str, Any]]:
        sampler = create_sampler(sampler_config)
        stopper = create_stopper(stopper_config)
        detector = create_detector(detector_config)
        scheduler = create_step_scheduler(
            scheduler_config,
            default_stepsize=getattr(sampler, "stepsize", 1e-3),
        )

        log: Dict[str, Any] = {}
        model = self.model if not use_ema else self.model_ema
        prior = prior.to(self.device)

        if x1 is None:
            x1 = torch.randn_like(prior) * temperature
        assert prior.shape == x1.shape, "prior and x1 must have the same shape"

        xt = x1
        xt = xt * (1.0 - self.fix_mask) + prior * self.fix_mask

        sampler.reset_state(xt)
        stopper.reset_state(xt)
        detector.reset_state(xt)

        steps = torch.zeros((xt.shape[0],), device=self.device)
        mask = torch.ones((xt.shape[0],), device=self.device, dtype=torch.bool)

        with torch.set_grad_enabled(requires_grad):
            condition_vec_cfg = (
                model["condition"](condition_cfg, mask_cfg) if condition_cfg is not None else None
            )

        step_schedule = scheduler.get_schedule()
        for step_idx, scheduled_stepsize in enumerate(step_schedule):
            current_mask = mask.clone()
            with torch.set_grad_enabled(requires_grad):
                update, g = sampler.step(
                    stepsize=scheduled_stepsize,
                    trajectory=xt,
                    model=model["diffusion"],
                    global_cond=condition_vec_cfg,
                )
            xt[current_mask] = xt[current_mask] + update[current_mask]
            steps[current_mask] += 1
            detector.observe(
                trajectory=xt,
                update=g,
                model=model["diffusion"],
                condition=condition_vec_cfg,
                step_idx=step_idx,
                active_mask=mask,
            )

            mask = stopper.check(
                update=g,
                trajectory=xt,
                active_mask=mask,
            )

            xt = xt * (1.0 - self.fix_mask) + prior * self.fix_mask

            if not mask.any():
                break

        if self.clip_pred:
            xt = xt.clip(self.x_min, self.x_max)
        avg_steps = steps.float().mean().item()
        log["avg_steps"] = avg_steps
        log["steps_per_sample"] = steps.detach().cpu()
        log["sampler"] = sampler.__class__.__name__
        log["step_scheduler"] = scheduler.__class__.__name__
        log["step_schedule"] = step_schedule
        detector_output = detector.finalize(
            trajectory=xt,
            model=model["diffusion"],
            condition=condition_vec_cfg,
            active_mask=mask,
        )
        log["detector"] = detector_output.to_dict()
        return xt, log

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x0 = batch["x0"]
        condition_cfg = batch.get("condition_cfg", None)
        val_loss = self.loss(x0, condition_cfg)
        self.log(
            "val_loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=bool(self.trainer and getattr(self.trainer, "num_devices", 1) > 1),
        )
        return val_loss

    def set_validation_context(self, context: Dict[str, Any]) -> None:
        self.validation_context = context

    def _evaluate_success_rate(self) -> Dict[str, float]:
        if not self.validation_context.get("enabled", False):
            return {}

        device = self.device
        context = self.validation_context

        env = gym.make(
            context["env_name"],
            task_id=context["task_id"],
            image_size=224,
            require_depth=False,
            require_point_cloud=False,
            seed=context["seed"],
            max_episode_steps=context["max_episode_steps"],
        )

        t5_language_encoder = T5LanguageEncoder(
            pretrained_model_name_or_path=context["t5_model"],
            max_length=32,
            device=device,
        )
        lang_emb, lang_mask = t5_language_encoder([env.task_description])

        normalizer = context["normalizer"]
        img_norm, center_crop = build_observation_transforms(context["norm_params"])

        prior = torch.zeros((1, context["Ta"], context["act_dim"]), device=device)

        success: list[bool] = []
        avg_steps_records: list[float] = []

        training_mode = self.training
        self.eval()

        with torch.no_grad():
            for init_state_id in range(env.num_init_states):
                dummy_steps = 0
                obs, all_done, all_rew = env.reset(init_state_id=init_state_id), False, 0

                image, image_ego = process_observation(
                    obs,
                    device=device,
                    To=context["To"],
                    img_norm=img_norm,
                    center_crop=center_crop,
                )
                image = torch.cat([image, image_ego], dim=1)

                episode_avg_steps: list[float] = []

                while not np.all(all_done):
                    act, log = self.sample(
                        prior,
                        condition_cfg={
                            "image": image,
                            "language_embedding": lang_emb,
                            "language_mask": lang_mask,
                        },
                        use_ema=True,
                        temperature=context["temperature"],
                        sampler_config=context["sampler_config"],
                        stopper_config=context["stopper_config"],
                        detector_config=context.get("detector_config"),
                    )
                    episode_avg_steps.append(log.get("avg_steps", 0.0))
                    act = normalizer["action"].unnormalize(act.cpu().numpy())

                    if dummy_steps < context["num_dummy_steps"]:
                        act = np.zeros((1, context["num_act_exec"], context["act_dim"]), dtype=np.float32)
                        dummy_steps += 1

                    for i in range(context["num_act_exec"]):
                        next_obs, rew, done, _ = env.step(act[0, i])
                        all_done = np.logical_or(all_done, done)
                        all_rew += rew

                        if i >= context["num_act_exec"] - context["To"]:
                            this_image, this_image_ego = process_observation(
                                next_obs,
                                device=device,
                                To=context["To"],
                                img_norm=img_norm,
                                center_crop=center_crop,
                            )
                            image[:, i - context["num_act_exec"] + context["To"]] = this_image[:, 0]
                            image[:, i - context["num_act_exec"] + context["To"] * 2] = this_image_ego[:, 0]

                        if np.all(all_done):
                            break

                success.append(bool(all_rew))
                if episode_avg_steps:
                    avg_steps_records.append(np.mean(episode_avg_steps))

        success_rate = float(np.sum(success) / env.num_init_states) if env.num_init_states > 0 else 0.0
        avg_sampling_steps = float(np.mean(avg_steps_records)) if avg_steps_records else 0.0

        self.train(training_mode)
        env.close()

        return {
            "validation/success_rate": success_rate,
            "validation/avg_sampling_steps": avg_sampling_steps,
        }

    def on_validation_epoch_end(self) -> None:
        if not self.trainer.is_global_zero:
            return

        if (self.current_epoch + 1) % 40 != 0:
            return
        metrics = self._evaluate_success_rate()
        if not metrics:
            return

        for key, value in metrics.items():
            self.log(key, value, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)
