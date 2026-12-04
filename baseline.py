import argparse
from copy import deepcopy
from pathlib import Path
from typing import Dict, Optional

import einops
import gym
import numpy as np
import pytorch_lightning as L
import torch
from cleandiffuser.dataset.libero_dataset import LiberoDataset
from cleandiffuser.diffusion import ContinuousRectifiedFlow
from cleandiffuser.utils import concat_zeros, dict_apply, set_seed
from cleandiffuser.env import libero
from cleandiffuser.nn_diffusion import DiT1dWithACICrossAttention
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from termcolor import cprint
from torchdiffeq import odeint
from transformers import T5Config

from policy.observation import build_observation_transforms, process_observation
from policy.vision_language import VisionLanguageCondition
from utils import DatasetWrapper, T5LanguageEncoder

paths = OmegaConf.load(Path(__file__).resolve().parent / "conf" / "config.yaml").paths


class ViTAndT5VisionLanguageCondition(VisionLanguageCondition):
    def __init__(
        self,
        vit_path: str = "facebook/dinov2-base",
        t5_hidden_dim: int = 768,
        emb_dim: int = 384,
        freeze: bool = True,
        To: int = 1,
        n_views: int = 2,
    ):
        super().__init__(
            vit_path=vit_path,
            t5_hidden_dim=t5_hidden_dim,
            emb_dim=emb_dim,
            freeze=freeze,
            To=To,
            n_views=n_views,
        )


argparser = argparse.ArgumentParser()
argparser.add_argument("--mode", type=str, default="inference")
argparser.add_argument("--task_suite", type=str, default="libero_goal")
argparser.add_argument("--seed", type=int, default=0)
argparser.add_argument("--devices", type=int, nargs="+", default=[0])
argparser.add_argument("--task_id", type=int, default=0)
argparser.add_argument("--t5_path", type=str, default="google-t5/t5-base")
argparser.add_argument("--vit_path", type=str, default="facebook/dinov2-base")
argparser.add_argument("--training_steps", type=int, default=30_000)
argparser.add_argument("--ckpt_file", type=str, default="step=30000.ckpt")
argparser.add_argument("--solver", type=str, default="euler")
argparser.add_argument("--sample_steps", type=int, default=20)
argparser.add_argument("--atol", type=float, default=1e-5)
argparser.add_argument("--rtol", type=float, default=1e-5)
argparser.add_argument("--dataset_root", type=Path, default=Path(paths.dataset_root))
argparser.add_argument("--save_root", type=Path, default=Path(paths.save_root))
args = argparser.parse_args()


task_suite = args.task_suite
t5_pretrained_model_name_or_path = args.t5_path
vit_pretrained_model_name_or_path = args.vit_path
seed = args.seed
mode = args.mode
devices = args.devices
task_id = args.task_id
training_steps = args.training_steps
ckpt_file = args.ckpt_file
solver = args.solver.lower()
sampling_steps = args.sample_steps
atol = args.atol
rtol = args.rtol

dataset_path = args.dataset_root / f"{task_suite}.zarr"
default_root_dir = args.save_root / "baseline_fm" / task_suite
env_name = task_suite.replace("_", "-") + "-v0"

# Params
To = 1
Ta = 16
num_act_exec = 8
NORM_PARAMS = (0.5, 0.5, 0.5)
max_episode_steps = 600 if "10" in task_suite or "goal" in task_suite else 300

SOLVER_ALIASES = {
    "heun": "heun2",
}
FIXED_STEP_SOLVERS = {"euler", "midpoint", "heun2", "heun3", "rk4"}
ADAPTIVE_SOLVERS = {"dopri5", "dopri8", "bosh3", "fehlberg2", "adaptive_heun"}
BASELINE_SOLVERS = {"baseline", "legacy", "original"}
SUPPORTED_SOLVERS = FIXED_STEP_SOLVERS | ADAPTIVE_SOLVERS


def _get_condition_vector(
    policy: ContinuousRectifiedFlow,
    model: torch.nn.Module,
    condition_cfg: Optional[Dict[str, torch.Tensor]],
    mask_cfg: Optional[Dict[str, torch.Tensor]] = None,
):
    if condition_cfg is None:
        return None
    return model["condition"](condition_cfg, mask_cfg)


def _rectified_flow_velocity(
    policy: ContinuousRectifiedFlow,
    model: torch.nn.Module,
    xt: torch.Tensor,
    t: torch.Tensor,
    condition_vec_cfg=None,
    w_cfg: float = 0.0,
):
    if w_cfg == 1.0:
        return model["diffusion"](xt, t, condition_vec_cfg)
    if w_cfg == 0.0:
        return model["diffusion"](xt, t, None)

    condition = dict_apply(condition_vec_cfg, concat_zeros, dim=0)
    vel_all = model["diffusion"](
        einops.repeat(xt, "b ... -> (2 b) ..."),
        t.repeat(2),
        condition,
    )
    vel_cond, vel_uncond = torch.chunk(vel_all, 2, dim=0)
    return w_cfg * vel_cond + (1.0 - w_cfg) * vel_uncond


def sample_rectified_flow(
    policy: ContinuousRectifiedFlow,
    prior: torch.Tensor,
    *,
    solver: str = "euler",
    sample_steps: int = 20,
    condition_cfg: Optional[Dict[str, torch.Tensor]] = None,
    mask_cfg: Optional[Dict[str, torch.Tensor]] = None,
    use_ema: bool = False,
    temperature: float = 1.0,
    w_cfg: float = 1.0,
    atol: float = 1e-5,
    rtol: float = 1e-5,
):
    solver = solver.lower()
    solver_method = SOLVER_ALIASES.get(solver, solver)
    if solver_method not in SUPPORTED_SOLVERS:
        raise ValueError(f"Unsupported solver: {solver}. Supported: {sorted(SUPPORTED_SOLVERS)}")
    if sample_steps < 2:
        raise ValueError("sample_steps must be at least 2")

    model = policy.model_ema if use_ema else policy.model
    prior = prior.to(policy.device)
    x1 = torch.randn_like(prior) * temperature
    xt0 = x1 * (1.0 - policy.fix_mask) + prior * policy.fix_mask
    nfe = 0

    with torch.no_grad():
        condition_vec_cfg = _get_condition_vector(policy, model, condition_cfg, mask_cfg)

        def ode_fn(t_scalar: torch.Tensor, xt: torch.Tensor):
            nonlocal nfe
            nfe += 1
            t_batch = torch.full(
                (xt.shape[0],),
                float(t_scalar),
                device=xt.device,
                dtype=xt.dtype,
            )
            vel = _rectified_flow_velocity(
                policy,
                model,
                xt,
                t_batch,
                condition_vec_cfg=condition_vec_cfg,
                w_cfg=w_cfg,
            )
            # Continuous integration must match the discrete sampler:
            # the original loop decreases t but adds +delta_t * vel,
            # which corresponds to dx/dt = -vel when integrating over t.
            return -vel * (1.0 - policy.fix_mask)

        t_eval = torch.linspace(1.0, 0.0, sample_steps + 1, device=prior.device, dtype=prior.dtype)
        if solver_method in FIXED_STEP_SOLVERS:
            traj = odeint(ode_fn, xt0, t_eval, method=solver_method)
        else:
            traj = odeint(ode_fn, xt0, t_eval, method=solver_method, atol=atol, rtol=rtol, 
            options=dict(
                first_step=0.25
            ))

    xt = traj[-1]
    xt = xt * (1.0 - policy.fix_mask) + prior * policy.fix_mask
    if policy.clip_pred:
        xt = xt.clip(policy.x_min, policy.x_max)

    log = {
        "solver": solver,
        "solver_method": solver_method,
        "t_schedule": t_eval,
        "ode_steps": len(t_eval) - 1,
        "nfe": nfe,
        "nn_calls_per_step": nfe / max(len(t_eval) - 1, 1),
    }
    return xt, log


def sample_with_solver(
    policy: ContinuousRectifiedFlow,
    prior: torch.Tensor,
    *,
    solver: str,
    sample_steps: int,
    condition_cfg: Dict[str, torch.Tensor],
    use_ema: bool,
    w_cfg: float,
    atol: float,
    rtol: float,
):
    solver = solver.lower()
    if solver in BASELINE_SOLVERS:
        act, log = policy.sample(
            prior,
            solver="euler",
            sample_steps=sample_steps,
            condition_cfg=condition_cfg,
            use_ema=use_ema,
            w_cfg=w_cfg,
        )
        log["solver"] = solver
        log["solver_method"] = "baseline_euler"
        log["ode_steps"] = sample_steps
        log["nfe"] = sample_steps
        log["nn_calls_per_step"] = 1.0
        return act, log

    return sample_rectified_flow(
        policy,
        prior,
        solver=solver,
        sample_steps=sample_steps,
        condition_cfg=condition_cfg,
        use_ema=use_ema,
        w_cfg=w_cfg,
        atol=atol,
        rtol=rtol,
    )


if __name__ == "__main__":
    set_seed(seed)

    # --- Dataset ---
    dataset = LiberoDataset(data_path=dataset_path, observation_meta=["color", "color_ego"], To=To, Ta=Ta)
    act_dim = 7

    dataloader = torch.utils.data.DataLoader(
        DatasetWrapper(dataset),
        batch_size=256 // len(devices),
        shuffle=True,
        num_workers=8,
        persistent_workers=True,
    )

    # --- Model ---
    t5_hidden_dim = T5Config.from_pretrained(t5_pretrained_model_name_or_path).d_model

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
    
    # [MODIFIED] Simplified Condition
    nn_condition = ViTAndT5VisionLanguageCondition(
        vit_path=vit_pretrained_model_name_or_path,
        t5_hidden_dim=t5_hidden_dim,
        emb_dim=768,
        freeze=True,
        To=To,
        n_views=2,
    )

    # [MODIFIED] Baseline Flow Policy
    policy = ContinuousRectifiedFlow(
        nn_diffusion=nn_diffusion,
        nn_condition=nn_condition,
        x_max=torch.full((Ta, act_dim), 1.0),
        x_min=torch.full((Ta, act_dim), -1.0),
    )

    # -- Training ---
    if mode == "training":
        callback = ModelCheckpoint(
            dirpath=default_root_dir,
            every_n_train_steps=5000,
            save_top_k=-1,
            filename="{step}",
        )
        trainer = L.Trainer(
            devices=devices,
            max_steps=training_steps,
            callbacks=[callback],
            default_root_dir=default_root_dir,
            precision="bf16-mixed",
            strategy="ddp_find_unused_parameters_true",
            accumulate_grad_batches=1,
        )
        trainer.fit(policy, dataloader)

    # -- Inference --
    elif mode == "inference":
        device = f"cuda:{devices[0]}"
        t5_language_encoder = T5LanguageEncoder(
            pretrained_model_name_or_path=t5_pretrained_model_name_or_path,
            max_length=32,
            device=device,
        )

        print (env_name)
        env = gym.make(
            env_name,
            task_id=task_id,
            image_size=224,
            require_depth=False,
            require_point_cloud=False,
            seed=seed,
            max_episode_steps=max_episode_steps,
        )
        cprint(f"TASK: {env.task_description}", "green", attrs=["bold"])

        lang_emb, lang_mask = t5_language_encoder([env.task_description])
        
        import torchvision.transforms as T
        normalizer = dataset.get_normalizer()
        img_norm = T.Normalize(NORM_PARAMS, NORM_PARAMS)
        center_crop = T.Compose([T.Normalize(NORM_PARAMS, NORM_PARAMS), T.CenterCrop(200), T.Resize(224)])

        ckpt = torch.load(default_root_dir / ckpt_file, map_location="cpu", weights_only=True)
        ckpt = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        policy.load_state_dict(ckpt, strict=False)
        policy = policy.to(device).eval()

        success = []
        sample_call_count = 0
        total_ode_steps = 0.0
        total_nfe = 0.0

        for init_state_id in range(env.num_init_states):
            dummy_steps = 0
            obs, all_done, all_rew = env.reset(init_state_id=init_state_id), False, 0

            # Process Initial Observation
            image = obs["agentview_image"] / 255.0
            image = torch.tensor(image, device=device, dtype=torch.float32)
            image = center_crop(image)
            image = image[None, None].repeat(1, To, 1, 1, 1)
            
            image_ego = obs["robot0_eye_in_hand_image"] / 255.0
            image_ego = torch.tensor(image_ego, device=device, dtype=torch.float32)
            image_ego = img_norm(image_ego)
            image_ego = image_ego[None, None].repeat(1, To, 1, 1, 1)
            
            image_concat = torch.cat([image, image_ego], dim=1)

            while not np.all(all_done):
                
                # [MODIFIED] Prior must be Gaussian Noise for Standard Flow Matching
                prior = torch.randn((1, Ta, act_dim), device=device)
                
                act, log = sample_with_solver(
                    policy,
                    prior,
                    solver=solver,
                    sample_steps=sampling_steps,
                    condition_cfg={
                        "image": image_concat,
                        "language_embedding": lang_emb,
                        "language_mask": lang_mask,
                    },
                    use_ema=False,
                    w_cfg=1.0,
                    atol=atol,
                    rtol=rtol,
                )
                sample_call_count += 1
                total_ode_steps += float(log["ode_steps"])
                total_nfe += float(log["nfe"])
                act = normalizer["action"].unnormalize(act.cpu().numpy())

                if dummy_steps < 2:
                    act = np.zeros((1, num_act_exec, act_dim), dtype=np.float32)
                    dummy_steps += 1

                for i in range(num_act_exec):
                    next_obs, rew, done, _ = env.step(act[0, i])
                    all_done = np.logical_or(all_done, done)
                    all_rew += rew

                    if i >= num_act_exec - To:
                        # Process next observation
                        this_image = torch.tensor(next_obs["agentview_image"] / 255.0, device=device, dtype=torch.float32)
                        this_image = center_crop(this_image[None])[None]
                        
                        this_image_ego = torch.tensor(next_obs["robot0_eye_in_hand_image"] / 255.0, device=device, dtype=torch.float32)
                        this_image_ego = img_norm(this_image_ego[None])[None]

                        image_concat[:, i - num_act_exec + To] = this_image[:, 0]
                        image_concat[:, i - num_act_exec + To * 2] = this_image_ego[:, 0]

                    if np.all(all_done):
                        break

                cprint(f"[Test {init_state_id}] Success: {all_rew}", "green")

            if all_rew:
                success.append(True)

        avg_ode_steps = total_ode_steps / max(sample_call_count, 1)
        avg_nn_calls_per_step = total_nfe / max(total_ode_steps, 1.0)
        avg_nn_calls_per_sample = total_nfe / max(sample_call_count, 1)

        print(f"Success rate: {np.sum(success) / env.num_init_states}")
        print(f"Avg ODE steps per sample: {avg_ode_steps:.2f}")
        print(f"Avg NN calls per ODE step: {avg_nn_calls_per_step:.2f}")
        print(f"Avg NN calls per sample: {avg_nn_calls_per_sample:.2f}")
