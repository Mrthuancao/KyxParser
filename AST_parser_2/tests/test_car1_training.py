import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import torch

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

    def test_car1_evaluation_carries_state_across_five_actions(self):
        env = training.create_environment()
        self.addCleanup(env.close)
        env.initial_state_samplers.update({'xo': lambda: 0.0, 'yo': lambda: 0.0})
        agent = training.create_agent(env)
        with patch.object(env, 'reset', wraps=env.reset) as reset:
            with patch.object(agent, 'act', wraps=agent.act) as act:
                with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.75, 0.5]])):
                    with patch('guarded_choice_ppo.Categorical.sample',
                               side_effect=[torch.tensor([2]), torch.tensor([0])] * 5):
                        records = training.evaluate_episode(env, agent, 5, training.evaluation_seed(3, 0))
        self.assertEqual(reset.call_count, 1)
        self.assertEqual(len(records), 5)
        self.assertTrue(all(record[0] == 2 and not record[3] for record in records))
        velocity_index = env.observation_variable_names.index('v')
        velocities = [call.args[0][velocity_index] for call in act.call_args_list]
        self.assertEqual(len(velocities), 5)
        self.assertEqual(velocities[0], 0.0)
        self.assertTrue(all(later > earlier for earlier, later in zip(velocities, velocities[1:])))

    def test_car1_stopping_boundary_tolerates_turning_speed_roundoff(self):
        env = training.create_environment()
        self.addCleanup(env.close)
        env.reset(seed=3)
        env.time_step = 1.0
        env.current_state['ep'] = 0.5
        for velocity in (0.0, 0.1):
            with self.subTest(velocity=velocity):
                env.current_state.update({
                    'x': 10.0, 'y': 10.0, 'v': velocity, 'w': velocity / 5.0, 'a': -0.5,
                    'r': 5.0, 'dx': -1.0, 'dy': 0.0, 'xc': 10.0, 'yc': 5.0,
                })
                self.assertFalse(env._run_continuous_dynamics([]))
                self.assertEqual(env.current_state['v'], 0.0)
                self.assertLessEqual(abs(env.current_state['w']), env.comparison_abs_tolerance)
                self.assertTrue(env._isWellformedDir_impl(
                    env.current_state['x'], env.current_state['y'], env.current_state['v'],
                    env.current_state['w'], env.current_state['r'], env.current_state['dx'],
                    env.current_state['dy'], env.current_state['xc'], env.current_state['yc'],
                ))

    def test_car1_positive_velocity_keeps_turning_speed(self):
        env = training.create_environment()
        self.addCleanup(env.close)
        env.reset(seed=3)
        env.current_state.update({'v': 0.5, 'w': 0.1, 'a': 0.0, 'r': 5.0})
        self.assertFalse(env._run_continuous_dynamics([]))
        self.assertEqual(env.current_state['v'], 0.5)
        self.assertEqual(env.current_state['w'], 0.1)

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

    @staticmethod
    def _seed_result(seed):
        ppo_returns = {3: 10.0, 4: 5.0, 5: 0.0}
        ppo = ppo_returns[seed]
        return {
            'training': {'attempted_actions': 4, 'rejected_actions': seed - 3,
                         'average_reward': ppo, 'safe_curve_rate': 0.5},
            'evaluation': {
                'ppo': {'average_episode_return': ppo, 'rejection_rate': (seed - 3) / 4,
                        'safe_curve_rate': 0.5, 'model_safety_terminations': 0, 'average_episode_length': 5.0},
                'random_masked_baseline': {'average_episode_return': 5.0, 'rejection_rate': 0.25,
                                           'safe_curve_rate': 0.25, 'model_safety_terminations': 0,
                                           'average_episode_length': 3.0},
            },
            'comparison': {
                'ppo_minus_baseline_average_return': ppo - 5.0,
                'ppo_minus_baseline_rejection_rate': (seed - 3) / 4 - 0.25,
                'ppo_minus_baseline_safe_curve_rate': 0.25,
            },
        }

    def test_multi_seed_summary_reports_paired_wins_ties_and_losses(self):
        with patch.object(training, 'run_experiment', side_effect=lambda seed, **kwargs: self._seed_result(seed)) as run:
            result = training.run_experiments([3, 4, 5], updates=2)
        self.assertEqual(result['seeds'], [3, 4, 5])
        self.assertEqual([call.kwargs['seed'] for call in run.call_args_list], [3, 4, 5])
        self.assertEqual([run['seed'] for run in result['runs']], [3, 4, 5])
        summary = result['summary']
        self.assertEqual(summary['evaluation']['ppo']['average_episode_return']['mean'], 5.0)
        self.assertEqual(summary['evaluation']['random_masked_baseline']['rejection_rate']['mean'], 0.25)
        self.assertEqual(summary['evaluation']['ppo']['average_episode_length']['mean'], 5.0)
        self.assertEqual(summary['training']['rejection_rate']['mean'], 0.25)
        differences = summary['comparison']['ppo_minus_baseline_average_return']
        self.assertEqual((differences['wins'], differences['ties'], differences['losses']), (1, 1, 1))
        self.assertEqual((differences['min'], differences['max']), (-5.0, 5.0))
        self.assertAlmostEqual(differences['std'], np.std([-5.0, 0.0, 5.0]))

    def test_multi_seed_experiment_runs_real_seeds(self):
        result = training.run_experiments(
            [3, 4], updates=1, steps_per_update=2, horizon=1, epochs=1,
            batch_size=2, eval_episodes=2,
        )
        self.assertEqual(result['seeds'], [3, 4])
        self.assertEqual(len(result['runs']), 2)
        self.assertEqual(result['summary']['comparison']['ppo_minus_baseline_average_return']['wins']
                         + result['summary']['comparison']['ppo_minus_baseline_average_return']['ties']
                         + result['summary']['comparison']['ppo_minus_baseline_average_return']['losses'], 2)

    def test_multi_seed_rejects_empty_duplicate_and_negative_seeds(self):
        for seeds in ([], [3, 3], [-1]):
            with self.subTest(seeds=seeds):
                with self.assertRaisesRegex(ValueError, 'distinct, and nonnegative'):
                    training.run_experiments(seeds)

    def test_cli_expands_seed_count_from_start_seed(self):
        output = StringIO()
        with patch('sys.argv', ['train_guarded_ppo_car1.py', '--seed', '3', '--seeds', '2']):
            with patch.object(training, 'run_experiments', return_value={'seeds': [3, 4]}) as run:
                with redirect_stdout(output):
                    training.main()
        self.assertEqual(list(run.call_args.args[0]), [3, 4])
        self.assertIn('"seeds": [', output.getvalue())
