import unittest

import numpy as np

from scripts import train_guarded_ppo_car1 as training


class TestCar1Training(unittest.TestCase):
    def test_training_and_baseline_report_matched_evaluation(self):
        result = training.run_experiment(
            seed=3, updates=2, steps_per_update=3, horizon=1, epochs=1,
            batch_size=3, eval_episodes=2,
        )
        self.assertEqual(result['training']['attempted_actions'], 6)
        self.assertEqual([item['attempted_actions'] for item in result['training']['updates']], [3, 3])
        self.assertEqual(result['training']['safe_curve_rate'],
                         result['training']['safe_curve_actions'] / 6)
        for name in ('ppo', 'random_masked_baseline'):
            evaluation = result['evaluation'][name]
            self.assertEqual(evaluation['episodes'], 2)
            self.assertEqual(evaluation['attempted_actions'], 2)
            self.assertEqual(evaluation['disabled_guard_rejections'], 0)
            self.assertEqual(evaluation['safe_curve_rate'],
                             evaluation['safe_curve_actions'] / evaluation['attempted_actions'])
        comparison = result['comparison']
        ppo = result['evaluation']['ppo']
        baseline = result['evaluation']['random_masked_baseline']
        self.assertEqual(comparison['ppo_minus_baseline_average_return'],
                         ppo['average_episode_return'] - baseline['average_episode_return'])

    def test_random_baseline_only_selects_enabled_branches(self):
        env = training.create_environment()
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=3)
        self.assertEqual(env.action_space['branch_2']['values']['r'].dtype, np.float64)
        agent = training.RandomGuardedCar1Agent(env, seed=3)
        for _ in range(8):
            action = agent.act(observation, env)
            self.assertTrue(env.action_space.contains(action))
            self.assertTrue(env.action_masks(action['values'])[action['branch']])
            branch = action['branch']
            if branch in (1, 2):
                values = action[f'branch_{branch}']['values']
                mask = env.action_masks(values, branch_path=(branch,))
                self.assertTrue(mask[action[f'branch_{branch}']['branch']])

    def test_evaluation_seeds_are_shared_and_reproducible(self):
        env = training.create_environment()
        self.addCleanup(env.close)
        agent = training.create_agent(env)
        agent.deterministic = True
        first = training.evaluate_episode(env, agent, 1, training.evaluation_seed(3, 0))
        repeated = training.evaluate_episode(env, agent, 1, training.evaluation_seed(3, 0))
        self.assertEqual(first, repeated)
        self.assertNotEqual(training.evaluation_seed(3, 0), training.evaluation_seed(3, 1))

    def test_ppo_provider_uses_the_current_environment(self):
        first, second = training.create_environment(), training.create_environment()
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        agent = training.create_agent(first)
        second.current_state.update({'x': 20.0, 'y': 30.0, 'v': 0.0, 'dx': -1.0, 'dy': 0.0})
        action = agent.act(second._get_observation(), second)
        self.assertIs(agent.env, second)
        self.assertEqual(float(action['branch_2']['values']['xc']), 20.0)
        self.assertEqual(float(action['branch_2']['values']['yc']),
                         30.0 - float(action['branch_2']['values']['r']))
