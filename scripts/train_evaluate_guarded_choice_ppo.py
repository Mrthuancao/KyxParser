"""Compare mask-aware and unmasked hybrid PPO on guarded-choice episodes.

Run from the project root:
    .\\.venv\\Scripts\\python.exe scripts\\train_evaluate_guarded_choice_ppo.py
    .\\.venv\\Scripts\\python.exe scripts\\train_evaluate_guarded_choice_ppo.py --model stateful
    .\\.venv\\Scripts\\python.exe scripts\\train_evaluate_guarded_choice_ppo.py --model multistep --horizon 5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'AST_parser_2'))

from scripts.evaluate_guarded_choice_mask import create_environment
from AST_parser_2.guarded_choice_ppo import (
    reset_guarded_episode,
    train_guarded_choice_ppo,
)


def evaluate_agent(env, agent, episodes, horizon, reset_episode=reset_guarded_episode):
    agent.deterministic = True
    episode_results = [
        evaluate_episode(env, agent, horizon, reset_episode) for _ in range(episodes)
    ]
    return {
        'average_return': sum(result[0] for result in episode_results) / episodes,
        'accepted_actions': sum(result[1] for result in episode_results),
        'rejected_actions': sum(result[2] for result in episode_results),
        'average_episode_length': sum(result[1] + result[2] for result in episode_results) / episodes,
        **{
            key: sum(result[3][key] for result in episode_results)
            for key in ('disabled_guard_rejections', 'later_test_rejections', 'other_rejections')
        },
    }


def evaluate_episode(env, agent, horizon, reset_episode=reset_guarded_episode):
    observation = reset_episode(env)
    episode_return, accepted, rejected = 0.0, 0, 0
    counts = dict.fromkeys(('disabled_guard_rejections', 'later_test_rejections', 'other_rejections'), 0)
    for _ in range(horizon):
        action = agent.act(observation, env)
        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        rejected += int(info.get('invalid_action_reason') is not None)
        accepted += int(info.get('invalid_action_reason') is None)
        if info.get('invalid_action_reason') is not None:
            stage = info.get('invalid_action_stage')
            key = f'{stage}_rejections' if stage in ('disabled_guard', 'later_test') else 'other_rejections'
            counts[key] += 1
        if terminated or truncated:
            break
    return episode_return, accepted, rejected, counts


def compare_seed(seed, args):
    results = {}
    schedules = state_schedules(seed, args) if args.model != 'fixed' else None
    if args.model == 'stateful' and args.horizon != 1:
        raise ValueError('The stateful comparison requires one-step episodes.')
    if args.model == 'multistep' and args.horizon < 2:
        raise ValueError('The multistep comparison requires at least two steps.')
    filenames = {
        'fixed': 'guarded_choice.kyx', 'stateful': 'guarded_choice_stateful.kyx',
        'multistep': 'guarded_choice_multistep.kyx',
    }
    filename = filenames[args.model]
    model_path = project_root / 'test' / 'input' / filename
    for mode, use_action_mask in (('masked', True), ('unmasked', False)):
        env = create_environment(model_path)
        try:
            training_reset = scheduled_reset(schedules[0]) if schedules is not None else reset_guarded_episode
            evaluation_states = schedules[1] if schedules is not None else None
            results[mode] = train_and_evaluate(
                env, use_action_mask, seed, args, training_reset, evaluation_states
            )
        finally:
            env.close()
    return results


def state_schedules(seed, args):
    training_grid = np.linspace(-0.5, 0.5, 21, dtype=np.float32)
    evaluation_grid = (training_grid[:-1] + training_grid[1:]) / 2
    training_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    evaluation_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    return (
        training_rng.choice(training_grid, size=args.updates * args.steps_per_update),
        evaluation_rng.choice(evaluation_grid, size=args.eval_episodes),
    )


def scheduled_reset(states):
    states = iter(states)

    def reset(env):
        return reset_guarded_episode(env, initial_x=float(next(states)))

    return reset


def train_and_evaluate(env, use_action_mask, seed, args, training_reset, evaluation_states):
    agent, updates = train_guarded_choice_ppo(
        env, use_action_mask, seed, args.updates, args.steps_per_update,
        args.horizon, args.epochs, args.batch_size, reset_episode=training_reset,
    )
    evaluations = evaluate_both_modes(env, agent, args, evaluation_states)
    training_mode = 'masked' if use_action_mask else 'unmasked'
    result = dict(evaluations[training_mode])
    result['evaluation_modes'] = evaluations
    result['training'] = summarize_training(updates)
    return result


def evaluate_both_modes(env, agent, args, evaluation_states):
    results = {}
    original_mask = agent.adapter.use_action_mask
    original_deterministic = agent.deterministic
    try:
        for mode, use_mask in (('masked', True), ('unmasked', False)):
            agent.adapter.use_action_mask = use_mask
            reset = scheduled_reset(evaluation_states) if evaluation_states is not None else reset_guarded_episode
            results[mode] = evaluate_agent(env, agent, args.eval_episodes, args.horizon, reset)
    finally:
        agent.adapter.use_action_mask = original_mask
        agent.deterministic = original_deterministic
    return results


def summarize_training(updates):
    attempts = sum(update['attempted_actions'] for update in updates)
    rejected = sum(update['rejected_actions'] for update in updates)
    categories = ('disabled_guard_rejections', 'later_test_rejections', 'other_rejections')
    return {
        'attempted_actions': attempts,
        'accepted_actions': attempts - rejected,
        'rejected_actions': rejected,
        'rejection_rate': rejected / attempts,
        **{category: sum(update[category] for update in updates) for category in categories},
        'updates': updates,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('fixed', 'stateful', 'multistep'), default='fixed')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--updates', type=int, default=40)
    parser.add_argument('--steps-per-update', type=int, default=16)
    parser.add_argument('--horizon', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-episodes', type=int, default=100)
    args = parser.parse_args()
    if min(value for value in vars(args).values() if isinstance(value, int)) < 1:
        parser.error('All training and evaluation settings must be positive')
    if args.model == 'stateful' and args.horizon != 1:
        parser.error('The stateful comparison requires --horizon 1 for matched starting states')
    if args.model == 'multistep' and args.horizon < 2:
        parser.error('The multistep comparison requires --horizon of at least 2')
    return args


def main():
    args = parse_args()
    paired_results = [
        {'seed': seed, **compare_seed(seed, args)}
        for seed in range(args.seeds)
    ]
    report = {
        'training': vars(args),
        'evaluation': paired_results,
        'seed_summary': summarize_results(paired_results),
    }
    if args.model in ('stateful', 'multistep'):
        report['initial_states'] = {
            'training': '21 x values from -0.5 to 0.5 in increments of 0.05',
            'evaluation': '20 midpoints between the training values',
            'sampling': 'seeded draws with replacement, matched by episode index',
        }
    print(json.dumps(report, indent=2))


def summarize_results(paired_results):
    return {
        mode: {
            'mean_average_return': sum(
                result[mode]['average_return'] for result in paired_results
            ) / len(paired_results),
            'mean_rejected_actions': sum(
                result[mode]['rejected_actions'] for result in paired_results
            ) / len(paired_results),
            'mean_episode_length': sum(
                result[mode]['average_episode_length'] for result in paired_results
            ) / len(paired_results),
            'mean_training_rejection_rate': sum(
                result[mode]['training']['rejection_rate'] for result in paired_results
            ) / len(paired_results),
            'evaluation_modes': summarize_evaluation_modes(paired_results, mode),
            **mean_training_rejections(paired_results, mode),
        }
        for mode in ('masked', 'unmasked')
    }


def summarize_evaluation_modes(paired_results, training_mode):
    metrics = ('average_return', 'average_episode_length', 'rejected_actions',
               'disabled_guard_rejections', 'later_test_rejections', 'other_rejections')
    return {
        evaluation_mode: {
            f'mean_{metric}': sum(
                result[training_mode]['evaluation_modes'][evaluation_mode][metric]
                for result in paired_results
            ) / len(paired_results)
            for metric in metrics
        }
        for evaluation_mode in ('masked', 'unmasked')
    }


def mean_training_rejections(paired_results, mode):
    categories = ('disabled_guard_rejections', 'later_test_rejections', 'other_rejections')
    return {
        f'mean_training_{category}': sum(
            result[mode]['training'][category] for result in paired_results
        ) / len(paired_results)
        for category in categories
    }


if __name__ == '__main__':
    main()
