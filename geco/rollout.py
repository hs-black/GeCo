"""Execute a LIBERO episode and count action-refinement steps."""

from __future__ import annotations

import numpy as np
import torch


def run_episode(
    env, init_state_id, sample, observe, unnormalize, prior, language, *, num_act_exec, num_dummy_steps, To
):
    """Return success, total refinement steps, and the number of planning calls."""
    obs = env.reset(init_state_id=init_state_id)
    image = torch.cat(observe(obs), dim=1)
    lang_emb, lang_mask = language
    condition = {"image": image, "language_embedding": lang_emb, "language_mask": lang_mask}
    all_done = False
    reward_sum = 0
    planning_calls = 0
    refinement_steps = 0.0

    while True:
        action, log = sample(prior, condition_cfg=condition)
        refinement_steps += float(log["avg_steps"])
        if planning_calls < num_dummy_steps:
            actions = np.zeros((num_act_exec, prior.shape[-1]), dtype=np.float32)
        else:
            actions = unnormalize(action.detach().cpu().numpy())[0]
        planning_calls += 1

        for i in range(num_act_exec):
            obs, reward, done, _ = env.step(actions[i])
            reward_sum += reward
            all_done = np.logical_or(all_done, done)
            if np.all(all_done):
                return bool(reward_sum), refinement_steps, planning_calls
            frame = i - num_act_exec + To
            if frame >= 0:
                agent_view, wrist_view = observe(obs)
                image[:, frame] = agent_view[:, 0]
                image[:, frame + To] = wrist_view[:, 0]
