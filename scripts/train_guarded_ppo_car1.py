"""Train and evaluate guarded PPO on Car1 against a random masked baseline.

Run: python scripts/train_guarded_ppo_car1.py --seeds 5 --updates 4 --steps 8 --eval-episodes 8
"""
import argparse
import json
import math
import statistics
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / 'AST_parser_2'))

from car1_guarded_values import car1_guarded_value_provider
from generator_core import GymnasiumEnvironmentGenerator
from guarded_choice_agent import GuardedChoiceAgentAdapter
from guarded_choice_ppo import GuardedChoicePPOAgent, collect_rollout, ppo_update, summarize_actions
from keymaera_parser import KeYmaeraParser

VALUE_BOUNDS = {'a': (-0.5, 0.5), 'r': (0.5, 10.0)}


def create_environment():
    model_path = project_root / 'test' / 'input' / 'main' / 'car1.txt'
    model = KeYmaeraParser(model_path.read_text(encoding='utf-8')).parse()
    code = GymnasiumEnvironmentGenerator('Car1GuardedPPO').generate_environment_code(model)
    namespace = {'__name__': 'car1_guarded_ppo'}
    exec(compile(code, '<car1-guarded-ppo>', 'exec'), namespace)
    env = namespace['KeYmaeraGymEnv'](config_override={
        'control_choice_mode': 'guarded', 'action_space_dtype': 'float64',
    })
    env._controller_test_handler = lambda formula: car1_geometry_test(env, formula)
    env._isWellformedDir_impl = car1_wellformed_direction
    env.user_defined_functions['isWellformedDir'] = car1_wellformed_direction
    return env


def conjunction_parts(formula):
    if getattr(formula, 'op', None) in ('&', '&&'):
        return conjunction_parts(formula.left) + conjunction_parts(formula.right)
    return [formula]


def car1_geometry_test(env, formula):
    """Allow roundoff only for Car1's geometry equalities, not safety inequalities."""
    parts = conjunction_parts(formula)
    if len(parts) != 5 or [getattr(part, 'op', None) for part in parts] != ['!=', '=', '=', '=', '=']:
        return None
    if (getattr(parts[0].left, 'name', None), getattr(parts[2].left, 'name', None),
            getattr(parts[3].left, 'name', None)) != ('r', 'dx', 'dy'):
        return None
    if not env._evaluate_expression(parts[0], env.current_state):
        return False
    for part in parts[1:]:
        left = float(env._evaluate_expression(part.left, env.current_state))
        right = float(env._evaluate_expression(part.right, env.current_state))
        if not math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


def car1_wellformed_direction(x, y, v, w, r, dx, dy, xc, yc):
    if r == 0:
        return False
    return all(math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9) for left, right in (
        (r * r, (x - xc) ** 2 + (y - yc) ** 2),
        (dx * dx + dy * dy, 1.0), (dx, -(y - yc) / r),
        (dy, (x - xc) / r), (r * w, v),
    ))


def reset_car1_episode(env):
    return env.reset()[0]


def create_agent(env):
    return GuardedChoicePPOAgent(
        env, use_action_mask=True, value_names=('a', 'r'),
        value_provider=car1_guarded_value_provider, value_bounds=VALUE_BOUNDS,
    )


class RandomGuardedCar1Agent:
    def __init__(self, env, seed):
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.adapter = GuardedChoiceAgentAdapter(
            self.propose_values, self.select_branch, True, self.select_nested_branch
        )

    def propose_values(self, observation):
        learned = {name: self.rng.uniform(*bounds) for name, bounds in VALUE_BOUNDS.items()}
        payload = {}
        for branch, fields in GuardedChoicePPOAgent._value_fields(self.env).items():
            values = {
                name: learned[name] if name in learned else car1_guarded_value_provider(
                    observation, self.env, branch, name, learned
                )
                for name in fields
            }
            if branch is None:
                payload.update(values)
            else:
                payload[f'branch_{branch}'] = {'values': values}
        return payload

    def select_branch(self, observation, values, mask):
        return int(self.rng.choice(np.flatnonzero(mask)))

    def select_nested_branch(self, observation, values, path, mask):
        return self.select_branch(observation, values, mask)

    def act(self, observation, env):
        self.env = env
        return self.adapter.act(observation, env)


def run_rollout(steps, seed):
    torch.manual_seed(seed)
    env = create_environment()
    try:
        env.reset(seed=seed)
        agent = create_agent(env)
        transitions = collect_rollout(env, agent, steps, horizon=1, reset_episode=reset_car1_episode)
        optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
        ppo_update(agent.policy, optimizer, transitions, epochs=1, batch_size=steps, scale=agent.scale)
        return summarize_car1(transitions)
    finally:
        env.close()


def summarize_car1(transitions):
    summary = summarize_actions(transitions)
    return {
        **summary,
        'average_reward': sum(item.reward for item in transitions) / len(transitions),
        'safe_curve_actions': sum(item.branch == 2 for item in transitions),
        'safe_curve_rate': sum(item.branch == 2 for item in transitions) / len(transitions),
        'inner_choices': sum(item.nested_branch is not None for item in transitions),
        'model_safety_terminations': sum(
            (item.termination_reason or '').startswith('model_') for item in transitions
        ),
    }


def summarize_training(history):
    attempts = sum(item['attempted_actions'] for item in history)
    return {
        'updates': history, 'attempted_actions': attempts,
        'rejected_actions': sum(item['rejected_actions'] for item in history),
        'average_reward': sum(item['average_reward'] * item['attempted_actions']
                              for item in history) / attempts,
        'safe_curve_actions': sum(item['safe_curve_actions'] for item in history),
        'safe_curve_rate': sum(item['safe_curve_actions'] for item in history) / attempts,
    }


def train_agent(env, agent, updates, steps, horizon, epochs, batch_size):
    optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
    history = []
    for _ in range(updates):
        transitions = collect_rollout(env, agent, steps, horizon, reset_episode=reset_car1_episode)
        history.append(summarize_car1(transitions))
        ppo_update(agent.policy, optimizer, transitions, epochs, batch_size, agent.scale)
    return history


def evaluation_seed(seed, episode):
    return int(np.random.SeedSequence([seed, 1, episode]).generate_state(1)[0])


def evaluate_episode(env, agent, horizon, seed):
    observation, _ = env.reset(seed=seed)
    records = []
    for _ in range(horizon):
        action = agent.act(observation, env)
        observation, reward, terminated, truncated, info = env.step(action)
        branch = action['branch']
        nested = action.get(f'branch_{branch}', {}).get('branch')
        records.append((branch, nested, float(reward), info.get('invalid_action_reason') is not None,
                        info.get('invalid_action_stage'), info.get('termination_reason')))
        if terminated or truncated:
            break
    return records


def evaluate_agent(env, agent, episodes, horizon, seed):
    episodes_records = [evaluate_episode(env, agent, horizon, evaluation_seed(seed, index))
                        for index in range(episodes)]
    records = [record for episode in episodes_records for record in episode]
    rejected = sum(record[3] for record in records)
    stages = ('disabled_guard', 'later_test')
    return {
        'episodes': episodes, 'attempted_actions': len(records),
        'accepted_actions': len(records) - rejected, 'rejected_actions': rejected,
        'rejection_rate': rejected / len(records),
        'disabled_guard_rejections': sum(record[4] == stages[0] for record in records),
        'later_test_rejections': sum(record[4] == stages[1] for record in records),
        'other_rejections': sum(record[3] and record[4] not in stages for record in records),
        'average_reward': sum(record[2] for record in records) / len(records),
        'average_episode_return': sum(sum(record[2] for record in episode)
                                      for episode in episodes_records) / episodes,
        'average_episode_length': len(records) / episodes,
        'safe_curve_actions': sum(record[0] == 2 for record in records),
        'safe_curve_rate': sum(record[0] == 2 for record in records) / len(records),
        'inner_choices': sum(record[1] is not None for record in records),
        'model_safety_terminations': sum(
            (record[5] or '').startswith('model_') for record in records
        ),
    }


def run_experiment(seed=3, updates=4, steps_per_update=8, horizon=1, epochs=2,
                   batch_size=8, eval_episodes=8):
    if seed < 0 or min(updates, steps_per_update, horizon, epochs, batch_size, eval_episodes) < 1:
        raise ValueError("Seed must be nonnegative and training/evaluation counts must be positive.")
    torch.manual_seed(seed)
    with ExitStack() as stack:
        training_env = create_environment()
        stack.callback(training_env.close)
        evaluation_env = create_environment()
        stack.callback(evaluation_env.close)
        baseline_env = create_environment()
        stack.callback(baseline_env.close)
        training_env.reset(seed=seed)
        agent = create_agent(training_env)
        history = train_agent(training_env, agent, updates, steps_per_update, horizon, epochs, batch_size)
        agent.deterministic = True
        ppo = evaluate_agent(evaluation_env, agent, eval_episodes, horizon, seed)
        baseline = evaluate_agent(baseline_env, RandomGuardedCar1Agent(baseline_env, seed),
                                  eval_episodes, horizon, seed)
        return {
            'training': summarize_training(history),
            'evaluation': {'ppo': ppo, 'random_masked_baseline': baseline},
            'comparison': {
                'ppo_minus_baseline_average_return': ppo['average_episode_return'] - baseline['average_episode_return'],
                'ppo_minus_baseline_rejection_rate': ppo['rejection_rate'] - baseline['rejection_rate'],
                'ppo_minus_baseline_safe_curve_rate': ppo['safe_curve_rate'] - baseline['safe_curve_rate'],
            },
        }


def metric_summary(values):
    values = list(values)
    return {
        'mean': statistics.fmean(values), 'std': statistics.pstdev(values),
        'min': min(values), 'max': max(values),
    }


def summarize_experiments(runs):
    return {
        'training': _summarize_training_seeds(runs),
        'evaluation': _summarize_evaluation_seeds(runs),
        'comparison': _summarize_comparison_seeds(runs),
    }


def _summarize_training_seeds(runs):
    return {
        'average_reward': metric_summary(run['training']['average_reward'] for run in runs),
        'rejection_rate': metric_summary(
            run['training']['rejected_actions'] / run['training']['attempted_actions'] for run in runs
        ),
        'safe_curve_rate': metric_summary(run['training']['safe_curve_rate'] for run in runs),
    }


def _summarize_evaluation_seeds(runs):
    metrics = ('average_episode_return', 'average_episode_length', 'rejection_rate',
               'safe_curve_rate', 'model_safety_terminations')
    return {
        agent: {metric: metric_summary(run['evaluation'][agent][metric] for run in runs)
                for metric in metrics}
        for agent in ('ppo', 'random_masked_baseline')
    }


def _summarize_comparison_seeds(runs):
    comparison = {
        metric: metric_summary(run['comparison'][metric] for run in runs)
        for metric in ('ppo_minus_baseline_average_return', 'ppo_minus_baseline_rejection_rate',
                       'ppo_minus_baseline_safe_curve_rate')
    }
    differences = [run['comparison']['ppo_minus_baseline_average_return'] for run in runs]
    comparison['ppo_minus_baseline_average_return'].update({
        'wins': sum(value > 0 and not math.isclose(value, 0, abs_tol=1e-9) for value in differences),
        'ties': sum(math.isclose(value, 0, abs_tol=1e-9) for value in differences),
        'losses': sum(value < 0 and not math.isclose(value, 0, abs_tol=1e-9) for value in differences),
    })
    return comparison


def run_experiments(seeds, **settings):
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be nonempty, distinct, and nonnegative.")
    runs = [{'seed': seed, **run_experiment(seed=seed, **settings)} for seed in seeds]
    return {'seeds': seeds, 'runs': runs, 'summary': summarize_experiments(runs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', '--steps-per-update', dest='steps_per_update', type=int, default=8)
    parser.add_argument('--updates', type=int, default=4)
    parser.add_argument('--horizon', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--eval-episodes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=3, help='First seed (default: 3)')
    parser.add_argument('--seeds', type=int, default=5, help='Number of consecutive seeds (default: 5)')
    args = parser.parse_args()
    if args.seed < 0 or min(args.steps_per_update, args.updates, args.horizon, args.epochs,
                           args.batch_size, args.eval_episodes, args.seeds) < 1:
        parser.error('Seed must be nonnegative and all training/evaluation counts must be positive')
    settings = vars(args).copy()
    start, count = settings.pop('seed'), settings.pop('seeds')
    print(json.dumps(run_experiments(range(start, start + count), **settings), indent=2))


if __name__ == '__main__':
    main()
