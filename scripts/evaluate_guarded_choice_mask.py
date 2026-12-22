"""Compare a fixed branch preference with and without guarded action masks.

Run from the project root:
    .\\.venv\\Scripts\\python.exe scripts\\evaluate_guarded_choice_mask.py
"""
import json
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[1]
ast_parser_path = project_root / 'AST_parser_2'
sys.path.insert(0, str(ast_parser_path))

from generator_core import GymnasiumEnvironmentGenerator
from guarded_choice_agent import GuardedChoiceAgentAdapter
from keymaera_parser import KeYmaeraParser


def create_environment():
    model_path = project_root / 'test' / 'input' / 'guarded_choice.kyx'
    model = KeYmaeraParser(model_path.read_text(encoding='utf-8')).parse()
    code = GymnasiumEnvironmentGenerator('GuardedChoiceEvaluation').generate_environment_code(model)
    namespace = {'__name__': 'guarded_choice_evaluation'}
    exec(compile(code, '<guarded-choice-evaluation>', 'exec'), namespace)
    env = namespace['KeYmaeraGymEnv'](config_override={'control_choice_mode': 'guarded'})
    env._run_continuous_dynamics = lambda _: False
    env.last_dynamics_failure_reason = None
    env.config['reward_function_body'] = 'x'
    env.config['termination_condition_body'] = 'False'
    return env


def select_preferred_branch(_, values, mask):
    if mask is None:
        return 0
    return int(np.flatnonzero(mask)[0])


def evaluate(use_action_mask, proposed_values):
    env = create_environment()
    agent = GuardedChoiceAgentAdapter(
        lambda value: {'a': value},
        select_preferred_branch,
        use_action_mask=use_action_mask,
    )
    rewards, rejected = [], 0
    try:
        for value in proposed_values:
            env.current_state.update({'a': 0.0, 'x': 0.0})
            env.current_step_count = 0
            action = agent.act(value, env)
            _, reward, terminated, _, _ = env.step(action)
            rewards.append(reward)
            rejected += int(terminated)
    finally:
        env.close()
    return {
        'accepted_actions': len(proposed_values) - rejected,
        'rejected_actions': rejected,
        'total_reward': float(sum(rewards)),
    }


def main():
    proposed_values = (0.5, -0.5)
    comparison = {
        'proposed_values': proposed_values,
        'masked': evaluate(True, proposed_values),
        'unmasked': evaluate(False, proposed_values),
    }
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()
