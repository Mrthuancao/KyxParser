from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, Categorical
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from guarded_choice_agent import GuardedChoiceAgentAdapter


@dataclass
class Transition:
    observation: np.ndarray
    unit_value: Union[float, tuple[float, ...]]
    branch: int
    mask: np.ndarray
    log_probability: float
    state_value: float
    reward: float
    next_value: float
    done: bool
    rejected: bool
    rejection_stage: Optional[str]
    nested_branch: Optional[int] = None
    nested_mask: Optional[np.ndarray] = None
    termination_reason: Optional[str] = None


class HybridActorCritic(nn.Module):
    def __init__(self, observation_size: int, branch_count: int, nested_branch_counts=None,
                 value_count=1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_size, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.alpha_head = nn.Linear(64, value_count)
        self.beta_head = nn.Linear(64, value_count)
        self.critic = nn.Linear(64, 1)
        self.branch_head = nn.Sequential(
            nn.Linear(64 + value_count, 64),
            nn.Tanh(),
            nn.Linear(64, branch_count),
        )
        self.nested_branch_counts = dict(nested_branch_counts or {})
        self.nested_branch_heads = nn.ModuleDict({
            str(parent): nn.Sequential(nn.Linear(64 + value_count, 64), nn.Tanh(), nn.Linear(64, count))
            for parent, count in self.nested_branch_counts.items()
        })

    def forward(self, observations):
        features = self.encoder(observations)
        alpha = F.softplus(self.alpha_head(features)) + 1.0
        beta = F.softplus(self.beta_head(features)) + 1.0
        return features, alpha, beta, self.critic(features).squeeze(-1)

    def branch_logits(self, features, unit_values):
        return self.branch_head(torch.cat((features, unit_values), dim=-1))

    def nested_branch_logits(self, features, unit_values, parent):
        return self.nested_branch_heads[str(parent)](torch.cat((features, unit_values), dim=-1))


class GuardedChoicePPOAgent:
    def __init__(self, env, use_action_mask: bool, deterministic: bool = False,
                 value_names=None, value_provider=None, value_bounds=None):
        self.value_fields = self._value_fields(env)
        self.value_names = self._selected_value_names(value_names, value_provider)
        self.value_provider = value_provider
        self.env = env
        self.lows, self.scales = self._value_bounds(value_bounds)
        self.low = self.lows[0] if len(self.value_names) == 1 else self.lows
        self.scale = float(np.prod(self.scales))
        self.value_name = self.value_names[0] if len(self.value_names) == 1 else None
        branch_count = env.action_space['branch'].n
        nested_counts = {
            parent: env.action_space[f'branch_{parent}']['branch'].n
            for parent in range(branch_count) if f'branch_{parent}' in env.action_space.spaces
            and 'branch' in env.action_space[f'branch_{parent}'].spaces
        }
        self.policy = HybridActorCritic(
            env.observation_space.shape[0], branch_count, nested_counts, len(self.value_names)
        )
        self.deterministic = deterministic
        self.pending = {}
        self.adapter = GuardedChoiceAgentAdapter(
            self.propose_values, self.select_branch, use_action_mask, self.select_nested_branch
        )

    @staticmethod
    def _value_fields(env):
        fields = {None: env.action_space['values'].spaces}
        for index in range(env.action_space['branch'].n):
            branch = env.action_space.spaces.get(f'branch_{index}')
            if branch is not None and 'values' in branch.spaces:
                fields[index] = branch['values'].spaces
        return fields

    def _selected_value_names(self, value_names, provider):
        available = list(dict.fromkeys(name for fields in self.value_fields.values() for name in fields))
        selected = tuple(available if value_names is None else value_names)
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(available):
            raise ValueError("PPO requires distinct continuous value names present in the action space.")
        if set(selected) != set(available) and provider is None:
            raise ValueError("A value provider is required for unlearned guarded values.")
        return selected

    def _value_bounds(self, overrides):
        bounds = {}
        for name in self.value_names:
            spaces_for_name = [fields[name] for fields in self.value_fields.values() if name in fields]
            for space in spaces_for_name:
                if space.shape != ():
                    raise ValueError("The continuous action value must be a scalar.")
                if np.any(space.low != spaces_for_name[0].low) or np.any(space.high != spaces_for_name[0].high):
                    raise ValueError(f"Inconsistent bounds for PPO value '{name}'.")
            low, high = (overrides or {}).get(name, (spaces_for_name[0].low, spaces_for_name[0].high))
            if not np.isfinite(low) or not np.isfinite(high) or low >= high:
                raise ValueError("The continuous action value must have finite bounds.")
            if low < spaces_for_name[0].low or high > spaces_for_name[0].high:
                raise ValueError(f"PPO value bounds exceed the action space for '{name}'.")
            bounds[name] = (float(low), float(high - low))
        return np.array([bounds[name][0] for name in self.value_names]), np.array(
            [bounds[name][1] for name in self.value_names]
        )

    def propose_values(self, observation):
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            _, alpha, beta, state_value = self.policy(observation_tensor)
            distribution = Beta(alpha, beta)
            unit_value = distribution.mean if self.deterministic else distribution.sample()
            action_values = np.asarray(self.lows + unit_value.numpy()[0] * self.scales, dtype=np.float32)
            unit_value = torch.as_tensor((action_values - self.lows) / self.scales, dtype=torch.float32).reshape(1, -1)
            value_log_probability = Beta(alpha, beta).log_prob(unit_value).sum(-1) - np.log(self.scale)
        self.pending = {
            'observation': np.asarray(observation, dtype=np.float32).copy(),
            'unit_value': self._stored_unit_values(unit_value),
            'value_log_probability': float(value_log_probability.item()),
            'state_value': float(state_value.item()),
            'nested_branch': None,
            'nested_mask': None,
            'learned_values': dict(zip(self.value_names, action_values)),
        }
        return self._proposed_payload(observation, self.pending['learned_values'])

    def _proposed_payload(self, observation, learned):
        payload = {}
        for branch, fields in self.value_fields.items():
            values = {}
            for name in fields:
                value = learned[name] if name in learned else self.value_provider(
                    observation, self.env, branch, name, learned
                )
                values[name] = np.asarray(value)
            if branch is None:
                payload.update(values)
            else:
                payload[f'branch_{branch}'] = {'values': values}
        return payload

    @staticmethod
    def _stored_unit_values(values):
        items = values.flatten().tolist()
        return items[0] if len(items) == 1 else tuple(items)

    def select_branch(self, observation, values, mask):
        unit_value = self._unit_value(values)
        logits = self._branch_logits(observation, unit_value)
        branch, mask_array, log_probability = self._sample_branch(logits, mask)
        self.pending.update({
            'unit_value': self._stored_unit_values(unit_value),
            'branch': int(branch.item()),
            'mask': mask_array.copy(),
            'log_probability': (
                self.pending['value_log_probability'] + float(log_probability.item())
            ),
        })
        return int(branch.item())

    def select_nested_branch(self, observation, values, branch_path, mask):
        if len(branch_path) != 1 or branch_path[0] not in self.policy.nested_branch_counts:
            raise ValueError("Unsupported nested branch path for the PPO prototype.")
        parent = branch_path[0]
        unit_value = self._unit_value(values)
        logits = self._branch_logits(observation, unit_value, parent)
        branch, mask_array, log_probability = self._sample_branch(logits, mask)
        self.pending.update({
            'nested_branch': int(branch.item()),
            'nested_mask': mask_array.copy(),
            'log_probability': self.pending['log_probability'] + float(log_probability.item()),
        })
        return int(branch.item())

    def _unit_value(self, values):
        actual = []
        for name in self.value_names:
            if name in values:
                actual.append(float(values[name]))
                continue
            for field in values.values():
                if isinstance(field, dict) and name in field.get('values', {}):
                    actual.append(float(field['values'][name]))
                    break
            else:
                if name not in self.pending.get('learned_values', {}):
                    raise ValueError(f"Missing PPO value '{name}'.")
                actual.append(float(self.pending['learned_values'][name]))
        return torch.as_tensor((np.asarray(actual) - self.lows) / self.scales, dtype=torch.float32).reshape(1, -1)

    def _branch_logits(self, observation, unit_value, parent=None):
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            features = self.policy(observation_tensor)[0]
            if parent is None:
                return self.policy.branch_logits(features, unit_value)
            return self.policy.nested_branch_logits(features, unit_value, parent)

    def _sample_branch(self, logits, mask):
        mask_array = (
            np.ones(logits.shape[-1], dtype=bool) if mask is None else np.asarray(mask)
        )
        mask_tensor = torch.as_tensor(mask_array, dtype=torch.bool).reshape(1, -1)
        distribution = Categorical(logits=logits.masked_fill(~mask_tensor, -1e9))
        branch = (
            distribution.logits.argmax(-1)
            if self.deterministic else distribution.sample()
        )
        return branch, mask_array, distribution.log_prob(branch)

    def act(self, observation, env):
        self.env = env
        return self.adapter.act(observation, env)

    def estimate_value(self, observation):
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            return float(self.policy(observation_tensor)[-1].item())


def reset_guarded_episode(env, initial_x: float = 0.0):
    env.current_state.update({'a': 0.0, 'x': initial_x})
    env.current_step_count = 0
    env.simulation_elapsed_time = 0.0
    return env._get_observation()


def collect_rollout(env, agent, steps: int, horizon: int, reset_episode=reset_guarded_episode):
    if steps < 1 or horizon < 1:
        raise ValueError("Steps and horizon must be positive.")
    transitions = []
    while len(transitions) < steps:
        episode_horizon = min(horizon, steps - len(transitions))
        transitions.extend(collect_episode(
            env, agent, episode_horizon, reset_episode, episode_horizon < horizon
        ))
    return transitions


def collect_episode(
    env, agent, horizon: int, reset_episode=reset_guarded_episode, bootstrap_at_horizon=False
):
    transitions = []
    observation = reset_episode(env)
    for step in range(horizon):
        transition, observation = collect_transition(
            env, agent, observation, step, horizon, bootstrap_at_horizon
        )
        transitions.append(transition)
        if transition.done:
            break
    return transitions


def collect_transition(env, agent, observation, step, horizon, bootstrap_at_horizon=False):
    action = agent.act(observation, env)
    next_observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated or step == horizon - 1
    horizon_terminal = step == horizon - 1 and not bootstrap_at_horizon
    next_value = 0.0 if terminated or horizon_terminal else agent.estimate_value(next_observation)
    transition = Transition(
        agent.pending['observation'], agent.pending['unit_value'],
        agent.pending['branch'], agent.pending['mask'],
        agent.pending['log_probability'], agent.pending['state_value'],
        float(reward), next_value, done, info.get('invalid_action_reason') is not None,
        info.get('invalid_action_stage'),
        agent.pending.get('nested_branch'), agent.pending.get('nested_mask'),
        info.get('termination_reason'),
    )
    return transition, next_observation


def compute_advantages(transitions, gamma: float = 0.99, gae_lambda: float = 0.95):
    advantages = [0.0] * len(transitions)
    next_advantage = 0.0
    for index in reversed(range(len(transitions))):
        item = transitions[index]
        continuation = 0.0 if item.done else 1.0
        delta = item.reward + gamma * item.next_value - item.state_value
        next_advantage = delta + gamma * gae_lambda * continuation * next_advantage
        advantages[index] = next_advantage
    returns = [advantage + item.state_value for advantage, item in zip(advantages, transitions)]
    return torch.tensor(advantages, dtype=torch.float32), torch.tensor(returns, dtype=torch.float32)


def evaluate_actions(policy, observations, unit_values, branches, masks, log_scale,
                     nested_branches=None, nested_masks=None):
    features, alpha, beta, state_values = policy(observations)
    value_distribution = Beta(alpha, beta)
    branch_logits = policy.branch_logits(features, unit_values)
    branch_distribution = Categorical(logits=branch_logits.masked_fill(~masks, -1e9))
    log_probabilities = (
        value_distribution.log_prob(unit_values).sum(-1)
        - log_scale
        + branch_distribution.log_prob(branches)
    )
    entropy = (
        value_distribution.entropy().sum(-1)
        + log_scale
        + branch_distribution.entropy()
    )
    if nested_branches is not None and nested_masks is not None:
        log_probabilities, entropy = _add_nested_action_probabilities(
            policy, features, unit_values, branches, nested_branches, nested_masks,
            log_probabilities, entropy,
        )
    return log_probabilities, entropy, state_values


def _add_nested_action_probabilities(
    policy, features, unit_values, branches, nested_branches, nested_masks, probabilities, entropy
):
    for parent in policy.nested_branch_counts:
        indices = [
            index for index, branch in enumerate(branches.tolist())
            if branch == parent and nested_masks[index] is not None
        ]
        if not indices:
            continue
        masks = torch.as_tensor(np.stack([nested_masks[index] for index in indices]), dtype=torch.bool)
        logits = policy.nested_branch_logits(features[indices], unit_values[indices], parent)
        distribution = Categorical(logits=logits.masked_fill(~masks, -1e9))
        probabilities = probabilities.clone()
        entropy = entropy.clone()
        probabilities[indices] += distribution.log_prob(nested_branches[indices])
        entropy[indices] += distribution.entropy()
    return probabilities, entropy


def ppo_update(policy, optimizer, transitions, epochs: int, batch_size: int, scale: float):
    observations = torch.as_tensor(np.stack([item.observation for item in transitions]))
    unit_values = torch.as_tensor(
        np.stack([np.atleast_1d(item.unit_value) for item in transitions]), dtype=torch.float32
    )
    branches = torch.tensor([item.branch for item in transitions], dtype=torch.long)
    masks = torch.as_tensor(np.stack([item.mask for item in transitions]), dtype=torch.bool)
    nested_branches = torch.tensor(
        [item.nested_branch if item.nested_branch is not None else -1 for item in transitions],
        dtype=torch.long,
    )
    nested_masks = [item.nested_mask for item in transitions]
    old_log_probabilities = torch.tensor(
        [item.log_probability for item in transitions], dtype=torch.float32
    )
    advantages, returns = compute_advantages(transitions)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    log_scale = float(np.log(scale))
    for _ in range(epochs):
        for indices in torch.randperm(len(transitions)).split(batch_size):
            _update_minibatch(
                policy, optimizer, observations, unit_values, branches, masks,
                old_log_probabilities, advantages, returns, indices, log_scale,
                nested_branches, nested_masks,
            )


def _update_minibatch(
    policy, optimizer, observations, unit_values, branches, masks,
    old_log_probabilities, advantages, returns, indices, log_scale,
    nested_branches, nested_masks,
):
    log_probabilities, entropy, state_values = evaluate_actions(
        policy, observations[indices], unit_values[indices], branches[indices],
        masks[indices], log_scale, nested_branches[indices],
        [nested_masks[index] for index in indices.tolist()],
    )
    ratio = (log_probabilities - old_log_probabilities[indices]).exp()
    clipped_ratio = ratio.clamp(0.8, 1.2)
    policy_loss = -torch.minimum(
        ratio * advantages[indices], clipped_ratio * advantages[indices]
    ).mean()
    value_loss = F.mse_loss(state_values, returns[indices])
    loss = policy_loss + 0.5 * value_loss - 0.01 * entropy.mean()
    optimizer.zero_grad()
    loss.backward()
    clip_grad_norm_(policy.parameters(), 0.5)
    optimizer.step()


def train_guarded_choice_ppo(
    env,
    use_action_mask: bool,
    seed: int,
    updates: int,
    steps_per_update: int,
    horizon: int,
    epochs: int,
    batch_size: int,
    reset_episode=reset_guarded_episode,
):
    torch.manual_seed(seed)
    agent = GuardedChoicePPOAgent(env, use_action_mask)
    optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
    training_stats = []
    for _ in range(updates):
        transitions = collect_rollout(env, agent, steps_per_update, horizon, reset_episode)
        training_stats.append(summarize_actions(transitions))
        ppo_update(agent.policy, optimizer, transitions, epochs, batch_size, agent.scale)
    return agent, training_stats


def summarize_actions(transitions):
    attempts = len(transitions)
    rejected = sum(item.rejected for item in transitions)
    disabled = sum(item.rejected and item.rejection_stage == 'disabled_guard'
                   for item in transitions)
    later = sum(item.rejected and item.rejection_stage == 'later_test'
                for item in transitions)
    return {
        'attempted_actions': attempts,
        'accepted_actions': attempts - rejected,
        'rejected_actions': rejected,
        'rejection_rate': rejected / attempts,
        'disabled_guard_rejections': disabled,
        'later_test_rejections': later,
        'other_rejections': rejected - disabled - later,
    }
