"""Compare mask-aware and unmasked hybrid PPO on one-step guarded-choice episodes.

Run from the project root:
    .\\.venv\\Scripts\\python.exe scripts\\train_evaluate_guarded_choice_ppo.py
"""
import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'AST_parser_2'))

from evaluate_guarded_choice_mask import create_environment
from AST_parser_2.guarded_choice_ppo import (
    reset_guarded_episode,
    train_guarded_choice_ppo,
)


def evaluate_agent(env, agent, episodes, horizon):
    agent.deterministic = True
    episode_results = [
        evaluate_episode(env, agent, horizon) for _ in range(episodes)
    ]
    return {
        'average_return': sum(result[0] for result in episode_results) / episodes,
        'accepted_actions': sum(result[1] for result in episode_results),
        'rejected_actions': sum(result[2] for result in episode_results),
    }


def evaluate_episode(env, agent, horizon):
    observation = reset_guarded_episode(env)
    episode_return, accepted, rejected = 0.0, 0, 0
    for _ in range(horizon):
        action = agent.act(observation, env)
        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        rejected += int(info.get('invalid_action_reason') is not None)
        accepted += int(info.get('invalid_action_reason') is None)
        if terminated or truncated:
            break
    return episode_return, accepted, rejected


def compare_seed(seed, args):
    results = {}
    for mode, use_action_mask in (('masked', True), ('unmasked', False)):
        env = create_environment()
        try:
            results[mode] = train_and_evaluate(env, use_action_mask, seed, args)
        finally:
            env.close()
    return results


def train_and_evaluate(env, use_action_mask, seed, args):
    agent, updates = train_guarded_choice_ppo(
        env, use_action_mask, seed, args.updates, args.steps_per_update,
        args.horizon, args.epochs, args.batch_size,
    )
    result = evaluate_agent(env, agent, args.eval_episodes, args.horizon)
    result['training'] = summarize_training(updates)
    return result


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
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--updates', type=int, default=40)
    parser.add_argument('--steps-per-update', type=int, default=16)
    parser.add_argument('--horizon', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-episodes', type=int, default=100)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error('All training and evaluation settings must be positive')
    return args


def main():
    args = parse_args()
    paired_results = [
        {'seed': seed, **compare_seed(seed, args)}
        for seed in range(args.seeds)
    ]
    print(json.dumps({
        'training': vars(args),
        'evaluation': paired_results,
        'seed_summary': summarize_results(paired_results),
    }, indent=2))


def summarize_results(paired_results):
    return {
        mode: {
            'mean_average_return': sum(
                result[mode]['average_return'] for result in paired_results
            ) / len(paired_results),
            'mean_rejected_actions': sum(
                result[mode]['rejected_actions'] for result in paired_results
            ) / len(paired_results),
            'mean_training_rejection_rate': sum(
                result[mode]['training']['rejection_rate'] for result in paired_results
            ) / len(paired_results),
            **mean_training_rejections(paired_results, mode),
        }
        for mode in ('masked', 'unmasked')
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
