"""Run a short guarded PPO rollout on Car1's nested safe-curve controller."""
import argparse
import json
import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / 'AST_parser_2'))

from car1_guarded_values import car1_guarded_value_provider
from generator_core import GymnasiumEnvironmentGenerator
from guarded_choice_ppo import GuardedChoicePPOAgent, collect_rollout, ppo_update, summarize_actions
from keymaera_parser import KeYmaeraParser


def create_environment():
    model_path = project_root / 'test' / 'input' / 'main' / 'car1.txt'
    model = KeYmaeraParser(model_path.read_text(encoding='utf-8')).parse()
    code = GymnasiumEnvironmentGenerator('Car1GuardedPPO').generate_environment_code(model)
    namespace = {'__name__': 'car1_guarded_ppo'}
    exec(compile(code, '<car1-guarded-ppo>', 'exec'), namespace)
    return namespace['KeYmaeraGymEnv'](config_override={'control_choice_mode': 'guarded'})


def reset_car1_episode(env):
    return env.reset()[0]


def run_rollout(steps, seed):
    torch.manual_seed(seed)
    env = create_environment()
    try:
        env.reset(seed=seed)
        agent = GuardedChoicePPOAgent(
            env, use_action_mask=True, value_names=('a', 'r'),
            value_provider=car1_guarded_value_provider,
            value_bounds={'a': (-0.5, 0.5), 'r': (0.5, 10.0)},
        )
        transitions = collect_rollout(env, agent, steps, horizon=1, reset_episode=reset_car1_episode)
        optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
        ppo_update(agent.policy, optimizer, transitions, epochs=1, batch_size=steps, scale=agent.scale)
        return {
            **summarize_actions(transitions),
            'safe_curve_actions': sum(item.branch == 2 for item in transitions),
            'inner_choices': sum(item.nested_branch is not None for item in transitions),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--seed', type=int, default=3)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    print(json.dumps(run_rollout(args.steps, args.seed), indent=2))


if __name__ == '__main__':
    main()
