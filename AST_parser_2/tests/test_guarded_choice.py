import json
import subprocess
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from car1_guarded_values import car1_guarded_value_provider
from guarded_choice_agent import GuardedChoiceAgentAdapter
from guarded_choice_ppo import (
    GuardedChoicePPOAgent,
    collect_rollout,
    collect_transition,
    compute_advantages,
    evaluate_actions,
    ppo_update,
    summarize_actions,
    train_guarded_choice_ppo,
)
from generator_core import GymnasiumEnvironmentGenerator
from keymaera_parser import KeYmaeraParser
from scripts import train_evaluate_guarded_choice_ppo as comparison_script


class TestGuardedChoice(unittest.TestCase):
    _GUARDED_CHOICE_MODEL = (
        Path(__file__).resolve().parents[2] / 'test' / 'input' / 'guarded_choice.kyx'
    ).read_text(encoding='utf-8')
    _THREE_BRANCH_MODEL = (
        Path(__file__).resolve().parents[2] / 'test' / 'input' / 'guarded_choice_three_branch.kyx'
    ).read_text(encoding='utf-8')
    _FOUR_BRANCH_MODEL = (
        Path(__file__).resolve().parents[2] / 'test' / 'input' / 'guarded_choice_four_branch.kyx'
    ).read_text(encoding='utf-8')
    _UNGUARDED_MODEL = (
        Path(__file__).resolve().parents[2] / 'test' / 'input' / 'guarded_choice_unguarded.kyx'
    ).read_text(encoding='utf-8')
    _NESTED_MODEL = (
        Path(__file__).resolve().parents[2] / 'test' / 'input' / 'guarded_choice_nested.kyx'
    ).read_text(encoding='utf-8')

    def _make_guarded_choice_env(self, model_text=None, **config):
        if model_text is None:
            model_text = self._GUARDED_CHOICE_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('GuardedChoice').generate_environment_code(model)
        namespace = {'__name__': 'guarded_choice_test'}
        exec(compile(code, '<guarded-choice>', 'exec'), namespace)
        config.setdefault('control_choice_mode', 'guarded')
        env = namespace['KeYmaeraGymEnv'](config_override=config)
        self.addCleanup(env.close)
        env._run_continuous_dynamics = lambda action: False
        env.last_dynamics_failure_reason = None
        env.config['reward_function_body'] = '0.0'
        env.config['termination_condition_body'] = 'False'
        env.current_state.update({'a': 0.0, 'x': 0.0})
        return env

    @staticmethod
    def _guarded_choice_action(branch, value):
        return {'branch': branch, 'values': {'a': np.asarray(value, dtype=np.float32)}}

    @staticmethod
    def _nested_choice_action(branch, value, inner):
        return {
            'branch': branch,
            'values': {'a': np.asarray(value, dtype=np.float32)},
            'branch_0': {'branch': inner},
        }

    @staticmethod
    def _record_scheduled_reset(states, traces, original_reset):
        reset = original_reset(states)
        trace = []
        traces.append(trace)

        def record(env):
            observation = reset(env)
            trace.append(env.current_state['x'])
            return observation

        return record

    def test_adapter_selects_an_enabled_branch_from_the_mask(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoiceAgentAdapter(
            lambda _: {'a': -0.5},
            lambda _, values, mask: int(np.flatnonzero(mask)[0]),
        )
        action = agent.act(None, env)
        self.assertEqual(action['branch'], 1)
        self.assertTrue(env.action_space.contains(action))
        _, _, terminated, _, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertEqual(env.current_state['x'], 2.0)

    def test_adapter_without_mask_leaves_branch_validation_to_environment(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoiceAgentAdapter(
            lambda _: {'a': -0.5},
            lambda _, values, mask: 0 if mask is None else int(np.flatnonzero(mask)[0]),
            use_action_mask=False,
        )
        action = agent.act(None, env)
        self.assertEqual(action['branch'], 0)
        _, _, terminated, _, info = env.step(action)
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_reason'], 'test_condition_failed')

    def test_adapter_refuses_empty_masks_and_disabled_policy_selections(self):
        unmatched = self._GUARDED_CHOICE_MODEL.replace('?a < 0;', '?a < -0.25;')
        env = self._make_guarded_choice_env(unmatched)
        with self.assertRaisesRegex(ValueError, 'No guarded branch is enabled'):
            GuardedChoiceAgentAdapter(
                lambda _: {'a': -0.125}, lambda _, values, mask: 0
            ).act(None, env)
        env = self._make_guarded_choice_env()
        with self.assertRaisesRegex(ValueError, 'selected a disabled branch'):
            GuardedChoiceAgentAdapter(
                lambda _: {'a': -0.5}, lambda _, values, mask: 0
            ).act(None, env)

    def test_adapter_passes_proposed_values_to_branch_policy(self):
        overlapping = self._GUARDED_CHOICE_MODEL.replace('?a < 0;', '?a <= 1;')
        env = self._make_guarded_choice_env(overlapping)
        agent = GuardedChoiceAgentAdapter(
            lambda _: {'a': 0.5},
            lambda _, values, mask: 1 if values['a'] > 0 and mask[1] else 0,
        )
        self.assertEqual(agent.act(None, env)['branch'], 1)

    def test_hybrid_ppo_agent_selects_from_the_proposed_value_mask(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        action = agent.act(env._get_observation(), env)
        mask = env.action_masks(action['values'])
        self.assertTrue(mask[action['branch']])
        self.assertTrue(env.action_space.contains(action))

    def test_hybrid_ppo_update_runs_on_a_masked_rollout(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        transitions = collect_rollout(env, agent, steps=4, horizon=2)
        optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
        ppo_update(agent.policy, optimizer, transitions, epochs=1, batch_size=2, scale=agent.scale)
        self.assertEqual(len(transitions), 4)

    def test_guarded_action_dtype_defaults_to_float32_and_can_be_overridden(self):
        env = self._make_guarded_choice_env()
        self.assertEqual(env.action_space['values']['a'].dtype, np.float32)
        env = self._make_guarded_choice_env(action_space_dtype='float64')
        self.assertEqual(env.action_space['values']['a'].dtype, np.float64)
        with self.assertRaisesRegex(ValueError, 'float32 or float64'):
            self._make_guarded_choice_env(action_space_dtype='int32')

    def test_numeric_comparison_tolerance_is_configurable_and_inequalities_stay_exact(self):
        model = self._GUARDED_CHOICE_MODEL.replace('?a >= 0; ?a < 0.75;', '?a = 0;')
        env = self._make_guarded_choice_env(model)
        values = self._guarded_choice_action(0, 1e-9)['values']
        self.assertEqual(env.action_masks(values).tolist(), [True, False])
        self.assertTrue(env._numeric_equal(0.0, -2e-9))
        self.assertFalse(env._numeric_not_equal(0.0, -2e-9))
        self.assertTrue(env._evaluate_expression('0.000000001 > 0', {}))
        strict = self._make_guarded_choice_env(
            model, comparison_abs_tolerance=0.0, comparison_rel_tolerance=0.0
        )
        self.assertEqual(strict.action_masks(values).tolist(), [False, False])
        for setting in ('comparison_abs_tolerance', 'comparison_rel_tolerance'):
            with self.subTest(setting=setting):
                with self.assertRaisesRegex(ValueError, 'finite nonnegative'):
                    self._make_guarded_choice_env(**{setting: -1.0})

    def test_guarded_failure_reports_named_predicate(self):
        model = self._GUARDED_CHOICE_MODEL.replace(
            'Definitions', 'Definitions\n    Bool safe(Real a) <-> a >= 0;'
        ).replace('?a >= 0;', '?safe(a);')
        env = self._make_guarded_choice_env(model)
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, -0.5))
        self.assertTrue(terminated)
        self.assertEqual(info['failure_category'], 'controller_test')
        self.assertEqual(info['failure_predicate'], 'safe')
        self.assertEqual(info['failure_expression'], 'safe(a)')
        self.assertEqual(info['invalid_action_stage'], 'disabled_guard')
        self.assertEqual(info['failure_stage'], 'disabled_guard')

    @staticmethod
    def _two_value_ppo_model():
        model = TestGuardedChoice._GUARDED_CHOICE_MODEL.replace('a := *;', 'a := *; x := *;')
        return model.replace('    Real x;', '    // @var: bound=[-1:1]\n    Real x;')

    def test_ppo_samples_and_trains_two_shared_values(self):
        env = self._make_guarded_choice_env(self._two_value_ppo_model())
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.75, 0.25]])):
            transition, _ = collect_transition(env, agent, env._get_observation(), 0, 1)
        self.assertEqual(transition.unit_value, (0.75, 0.25))
        self.assertEqual(transition.mask.tolist(), [True, False])
        self.assertFalse(transition.rejected)
        observations = torch.as_tensor(transition.observation).reshape(1, -1)
        unit_values = torch.tensor([transition.unit_value])
        branches = torch.tensor([transition.branch])
        masks = torch.as_tensor(transition.mask).reshape(1, -1)
        probabilities, _, _ = evaluate_actions(
            agent.policy, observations, unit_values, branches, masks, np.log(agent.scale)
        )
        self.assertAlmostEqual(transition.log_probability, probabilities.item(), places=5)
        optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
        ppo_update(agent.policy, optimizer, [transition], epochs=1, batch_size=1, scale=agent.scale)
        self.assertTrue(all(torch.isfinite(param).all() for param in agent.policy.parameters()))

    def test_ppo_samples_branch_local_values_alongside_shared_values(self):
        model = self._NESTED_MODEL.replace('x := a;', 'x := a; r := *;')
        model = model.replace('    Real y;', '    // @var: bound=[0.5:2]\n    Real r;\n    Real y;')
        env = self._make_guarded_choice_env(model)
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        self.assertEqual(agent.value_names, ('a', 'r'))
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.75, 0.5]])):
            action = agent.act(env._get_observation(), env)
        self.assertEqual(float(action['values']['a']), 0.5)
        self.assertEqual(float(action['branch_0']['values']['r']), 1.25)
        self.assertTrue(env.action_space.contains(action))

    def test_car1_ppo_uses_derived_values_and_nested_masks(self):
        model = Path(__file__).resolve().parents[2] / 'test' / 'input' / 'main' / 'car1.txt'
        env = self._make_guarded_choice_env(model.read_text(encoding='utf-8'))
        env.current_state.update({
            'x': 10.0, 'y': 10.0, 'v': 0.0, 'dx': -1.0, 'dy': 0.0,
            'ep': 0.2, 'b': 1.0, 'A': 1.0, 'W': 1.0, 'V': 1.0,
        })
        env.initial_state_samplers.update({'xo': lambda: 0.0, 'yo': lambda: 0.0})
        agent = GuardedChoicePPOAgent(
            env, use_action_mask=True, value_names=('a', 'r'),
            value_provider=car1_guarded_value_provider,
            value_bounds={'a': (-0.5, 0.5), 'r': (0.5, 10.0)},
        )
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.75, 0.5]])):
            with patch('guarded_choice_ppo.Categorical.sample',
                       side_effect=[torch.tensor([2]), torch.tensor([0])]):
                transition, _ = collect_transition(env, agent, env._get_observation(), 0, 1)
        self.assertEqual((transition.branch, transition.nested_branch), (2, 0))
        self.assertEqual(transition.nested_mask.tolist(), [True, False])
        self.assertFalse(transition.rejected)
        self.assertEqual(env.current_state['w'], 0.0)
        self.assertEqual(env.current_state['xc'], 10.0)
        self.assertEqual(env.current_state['yc'], 10.0 - env.current_state['r'])
        optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
        ppo_update(agent.policy, optimizer, [transition], epochs=1, batch_size=1, scale=agent.scale)

    def test_car1_ppo_inner_head_keeps_learned_values_from_inactive_branches(self):
        model = Path(__file__).resolve().parents[2] / 'test' / 'input' / 'main' / 'car1.txt'
        env = self._make_guarded_choice_env(model.read_text(encoding='utf-8'))
        env.current_state.update({'x': 10.0, 'y': 10.0, 'v': 0.0, 'dx': -1.0, 'dy': 0.0})
        agent = GuardedChoicePPOAgent(
            env, use_action_mask=True, value_names=('a', 'r'),
            value_provider=car1_guarded_value_provider, value_bounds={'r': (0.5, 10.0)},
        )
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.75, 0.5]])):
            with patch('guarded_choice_ppo.Categorical.sample',
                       side_effect=[torch.tensor([1]), torch.tensor([0])]):
                action = agent.act(env._get_observation(), env)
        self.assertEqual(action['branch'], 1)
        self.assertEqual(action['branch_1']['branch'], 0)
        self.assertNotIn('a', action['branch_1']['values'])
        self.assertTrue(env.action_space.contains(action))

    def test_training_counts_rejections_and_uses_fixed_step_budget(self):
        env = self._make_guarded_choice_env()
        original_step = env.step
        attempted = []

        def step_with_alternating_rejections(action):
            rejected = len(attempted) % 2 == 1
            attempted.append(rejected)
            return original_step(self._guarded_choice_action(0, -0.5 if rejected else 0.5))

        with patch.object(env, 'step', side_effect=step_with_alternating_rejections):
            _, stats = train_guarded_choice_ppo(
                env, False, seed=0, updates=2, steps_per_update=5,
                horizon=3, epochs=1, batch_size=5,
            )
        self.assertEqual(len(attempted), 10)
        self.assertEqual([item['attempted_actions'] for item in stats], [5, 5])
        self.assertEqual([item['accepted_actions'] for item in stats], [3, 2])
        self.assertEqual([item['rejected_actions'] for item in stats], [2, 3])
        self.assertEqual([item['rejection_rate'] for item in stats], [0.4, 0.6])
        self.assertEqual([item['disabled_guard_rejections'] for item in stats], [2, 3])
        self.assertEqual([item['later_test_rejections'] for item in stats], [0, 0])
        self.assertEqual([item['other_rejections'] for item in stats], [0, 0])

    def test_masked_rollout_counts_later_safety_test_rejections(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.95]])):
            transitions = collect_rollout(env, agent, steps=1, horizon=1)
        self.assertEqual(transitions[0].mask.tolist(), [True, False])
        self.assertTrue(transitions[0].rejected)
        self.assertEqual(transitions[0].rejection_stage, 'later_test')
        counts = summarize_actions(transitions)
        self.assertEqual(counts['later_test_rejections'], 1)
        self.assertEqual(counts['disabled_guard_rejections'], 0)

    def test_unmasked_rollout_counts_prefix_failure_without_requesting_mask(self):
        model = self._GUARDED_CHOICE_MODEL.replace('a := *;', 'a := *; ?a < 0;')
        env = self._make_guarded_choice_env(model)
        agent = GuardedChoicePPOAgent(env, use_action_mask=False)
        with patch.object(env, 'action_masks', side_effect=AssertionError('unexpected mask')):
            with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.75]])):
                transitions = collect_rollout(env, agent, steps=1, horizon=1)
        self.assertTrue(transitions[0].rejected)
        self.assertEqual(transitions[0].rejection_stage, 'prefix')
        self.assertEqual(summarize_actions(transitions)['other_rejections'], 1)

    @staticmethod
    def _run_training_comparison():
        script = Path(__file__).resolve().parents[2] / 'scripts' / 'train_evaluate_guarded_choice_ppo.py'
        result = subprocess.run(
            [sys.executable, str(script), '--seeds', '2', '--updates', '2',
             '--steps-per-update', '3', '--horizon', '3', '--epochs', '1',
             '--batch-size', '3', '--eval-episodes', '2'],
            check=True, capture_output=True, text=True,
        )
        return json.loads(result.stdout)

    def test_training_comparison_reports_matched_budgets_for_each_seed(self):
        comparison = self._run_training_comparison()
        self.assertEqual(len(comparison['evaluation']), 2)
        for seed in comparison['evaluation']:
            for mode in ('masked', 'unmasked'):
                training = seed[mode]['training']
                self.assertEqual(training['attempted_actions'], 6)
                self.assertEqual(training['accepted_actions'] + training['rejected_actions'], 6)
                self.assertEqual(len(training['updates']), 2)
                self.assertEqual(training['rejection_rate'], training['rejected_actions'] / 6)
                categories = ('disabled_guard_rejections', 'later_test_rejections', 'other_rejections')
                self.assertEqual(sum(training[key] for key in categories), training['rejected_actions'])
                for key in categories:
                    self.assertEqual(training[key], sum(update[key] for update in training['updates']))

    def test_training_comparison_summarizes_training_rejections(self):
        comparison = self._run_training_comparison()
        for mode in ('masked', 'unmasked'):
            for key in ('disabled_guard_rejections', 'later_test_rejections', 'other_rejections'):
                average = sum(seed[mode]['training'][key] for seed in comparison['evaluation']) / 2
                self.assertEqual(comparison['seed_summary'][mode][f'mean_training_{key}'], average)

    def test_training_comparison_summarizes_evaluation_rejections(self):
        comparison = self._run_training_comparison()
        for mode in ('masked', 'unmasked'):
            for evaluation_mode in ('masked', 'unmasked'):
                average = sum(
                    seed[mode]['evaluation_modes'][evaluation_mode]['disabled_guard_rejections']
                    for seed in comparison['evaluation']
                ) / 2
                summary = comparison['seed_summary'][mode]['evaluation_modes'][evaluation_mode]
                self.assertEqual(summary['mean_disabled_guard_rejections'], average)

    def test_state_dependent_guard_uses_observed_initial_state(self):
        model = Path(__file__).resolve().parents[2] / 'test' / 'input' / 'guarded_choice_stateful.kyx'
        env = self._make_guarded_choice_env(model.read_text(encoding='utf-8'))
        values = self._guarded_choice_action(0, 0.0)['values']
        for state, expected in ((-0.25, [True, False]), (0.0, [True, False]),
                                (0.25, [False, True])):
            with self.subTest(initial_x=state):
                env.current_state['x'] = state
                observation = env._get_observation()
                self.assertEqual(observation[env.observation_variable_names.index('x')], state)
                self.assertEqual(env.action_masks(values).tolist(), expected)
                self.assertEqual(env.current_state['x'], state)
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, 0.0))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'disabled_guard')
        _, _, terminated, _, _ = env.step(self._guarded_choice_action(1, 0.0))
        self.assertFalse(terminated)
        self.assertEqual(env.current_state['x'], 2.0)

    def test_state_schedules_are_reproducible_and_use_disjoint_grids(self):
        args = Namespace(updates=10, steps_per_update=100, eval_episodes=1000)
        training, evaluation = comparison_script.state_schedules(3, args)
        repeated_training, repeated_evaluation = comparison_script.state_schedules(3, args)
        np.testing.assert_array_equal(training, repeated_training)
        np.testing.assert_array_equal(evaluation, repeated_evaluation)
        self.assertEqual((len(set(training)), len(set(evaluation))), (21, 20))
        self.assertTrue(set(training).isdisjoint(evaluation))
        self.assertGreaterEqual(float(training.min()), -0.5)
        self.assertLessEqual(float(training.max()), 0.5)

    def test_stateful_comparison_uses_same_states_and_held_out_evaluation(self):
        args = Namespace(model='stateful', horizon=1, updates=2, steps_per_update=12,
                         eval_episodes=12, epochs=1, batch_size=12)
        traces = []
        original_create = comparison_script.create_environment

        def create_traced_environment(model_path):
            env = original_create(model_path)
            trace = []
            traces.append(trace)
            original_step = env.step

            def record_step(action):
                trace.append(env.current_state['x'])
                return original_step(action)

            env.step = record_step
            return env

        with patch.object(comparison_script, 'create_environment', create_traced_environment):
            results = comparison_script.compare_seed(3, args)
        self.assertEqual(traces[0], traces[1])
        training, evaluation = traces[0][:24], traces[0][24:]
        self.assertEqual((len(training), len(evaluation)), (24, 24))
        expected_training, expected_evaluation = comparison_script.state_schedules(3, args)
        self.assertEqual(training, expected_training.tolist())
        self.assertEqual(evaluation, expected_evaluation.tolist() * 2)
        self.assertGreater(len(set(training)), 1)
        self.assertGreater(len(set(evaluation)), 1)
        self.assertTrue(set(training).isdisjoint(evaluation))
        for mode in ('masked', 'unmasked'):
            self.assertEqual(results[mode]['training']['attempted_actions'], 24)

    def test_stateful_comparison_rejects_multi_step_episodes(self):
        args = Namespace(model='stateful', horizon=2, updates=1, steps_per_update=2,
                         eval_episodes=2, epochs=1, batch_size=2)
        with self.assertRaisesRegex(ValueError, 'one-step episodes'):
            comparison_script.compare_seed(0, args)

    def test_stateful_comparison_cli_reports_held_out_state_settings(self):
        script = Path(__file__).resolve().parents[2] / 'scripts' / 'train_evaluate_guarded_choice_ppo.py'
        result = subprocess.run(
            [sys.executable, str(script), '--model', 'stateful', '--seeds', '1',
             '--updates', '1', '--steps-per-update', '2', '--epochs', '1',
             '--batch-size', '2', '--eval-episodes', '2'],
            check=True, capture_output=True, text=True,
        )
        report = json.loads(result.stdout)
        self.assertEqual(report['training']['model'], 'stateful')
        self.assertIn('midpoints', report['initial_states']['evaluation'])
        for mode in ('masked', 'unmasked'):
            self.assertEqual(report['evaluation'][0][mode]['training']['attempted_actions'], 2)

    def test_multistep_rollout_observes_changing_state(self):
        model = Path(__file__).resolve().parents[2] / 'test' / 'input' / 'guarded_choice_multistep.kyx'
        env = self._make_guarded_choice_env(model.read_text(encoding='utf-8'))
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.625]])):
            transitions = collect_rollout(env, agent, steps=3, horizon=3)
        index = env.observation_variable_names.index('x')
        self.assertEqual([item.observation[index] for item in transitions], [0.0, 0.25, 0.375])
        self.assertEqual([item.done for item in transitions], [False, False, True])
        self.assertFalse(any(item.rejected for item in transitions))
        self.assertEqual(env.current_state['x'], -0.0625)

    def test_rollout_budget_cutoff_bootstraps_but_episode_horizon_does_not(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.75]])):
            with patch.object(agent, 'estimate_value', return_value=7.0):
                cutoff = collect_rollout(env, agent, steps=2, horizon=3)
                horizon = collect_rollout(env, agent, steps=3, horizon=3)
        self.assertTrue(cutoff[-1].done)
        self.assertEqual(cutoff[-1].next_value, 7.0)
        self.assertEqual(horizon[-1].next_value, 0.0)
        advantages, _ = compute_advantages(cutoff)
        expected = cutoff[-1].reward + 0.99 * 7.0 - cutoff[-1].state_value
        self.assertAlmostEqual(float(advantages[-1]), expected, places=5)

    def test_multistep_environment_truncation_bootstraps(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        original_step = env.step

        def truncate(action):
            observation, reward, terminated, _, info = original_step(action)
            return observation, reward, terminated, True, info

        with patch.object(env, 'step', side_effect=truncate):
            with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.75]])):
                with patch.object(agent, 'estimate_value', return_value=7.0):
                    transitions = collect_rollout(env, agent, steps=1, horizon=3)
                    at_horizon = collect_rollout(env, agent, steps=1, horizon=1)
        self.assertTrue(transitions[0].done)
        self.assertEqual(transitions[0].next_value, 7.0)
        self.assertEqual(at_horizon[0].next_value, 0.0)

    def test_multistep_rejection_does_not_bootstrap(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.95]])):
            with patch.object(agent, 'estimate_value', return_value=7.0):
                transition = collect_rollout(env, agent, steps=1, horizon=3)[0]
        self.assertTrue(transition.rejected)
        self.assertTrue(transition.done)
        self.assertEqual(transition.next_value, 0.0)

    def test_multistep_comparison_matches_initial_state_sequences(self):
        args = Namespace(model='multistep', horizon=3, updates=2, steps_per_update=5,
                         eval_episodes=5, epochs=1, batch_size=5)
        traces = []
        original_reset = comparison_script.scheduled_reset
        original_evaluate = comparison_script.evaluate_agent
        evaluations = []

        def trace_reset(states):
            return self._record_scheduled_reset(states, traces, original_reset)

        def record_evaluation(env, agent, *evaluate_args):
            evaluations.append((id(agent), agent.adapter.use_action_mask))
            return original_evaluate(env, agent, *evaluate_args)

        with patch.object(comparison_script, 'scheduled_reset', side_effect=trace_reset):
            with patch.object(comparison_script, 'evaluate_agent', side_effect=record_evaluation):
                results = comparison_script.compare_seed(3, args)
        training_states, evaluation_states = comparison_script.state_schedules(3, args)
        self.assertEqual(traces[0], training_states[:len(traces[0])].tolist())
        self.assertEqual(traces[3], training_states[:len(traces[3])].tolist())
        for trace in (traces[1], traces[2], traces[4], traces[5]):
            self.assertEqual(trace, evaluation_states.tolist())
        self.assertEqual([mask for _, mask in evaluations], [True, False, True, False])
        self.assertEqual(evaluations[0][0], evaluations[1][0])
        self.assertEqual(evaluations[2][0], evaluations[3][0])
        for mode in ('masked', 'unmasked'):
            self.assertEqual(results[mode]['training']['attempted_actions'], 10)
            self.assertGreaterEqual(results[mode]['average_episode_length'], 1)
            self.assertLessEqual(results[mode]['average_episode_length'], 3)
            for evaluation_mode in ('masked', 'unmasked'):
                outcome = results[mode]['evaluation_modes'][evaluation_mode]
                self.assertEqual(outcome['disabled_guard_rejections'] + outcome['later_test_rejections']
                                 + outcome['other_rejections'], outcome['rejected_actions'])

    def test_cross_evaluation_uses_mask_only_when_enabled(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        agent.adapter.value_policy = lambda _: {'a': -0.5}
        agent.adapter.branch_policy = (
            lambda _, values, mask: 0 if mask is None else int(np.flatnonzero(mask)[0])
        )
        args = Namespace(eval_episodes=2, horizon=1)
        with patch.object(env, 'action_masks', wraps=env.action_masks) as preview:
            results = comparison_script.evaluate_both_modes(env, agent, args, [-0.25, 0.25])
        self.assertEqual(preview.call_count, 2)
        self.assertEqual(results['masked']['accepted_actions'], 2)
        self.assertEqual(results['unmasked']['disabled_guard_rejections'], 2)
        self.assertEqual(results['unmasked']['rejected_actions'], 2)
        self.assertTrue(agent.adapter.use_action_mask)
        self.assertFalse(agent.deterministic)

    def test_cross_evaluation_restores_settings_on_error(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoicePPOAgent(env, use_action_mask=False)
        args = Namespace(eval_episodes=1, horizon=1)
        with patch.object(comparison_script, 'evaluate_agent', side_effect=RuntimeError('test error')):
            with self.assertRaisesRegex(RuntimeError, 'test error'):
                comparison_script.evaluate_both_modes(env, agent, args, None)
        self.assertFalse(agent.adapter.use_action_mask)
        self.assertFalse(agent.deterministic)

    def test_evaluation_counts_later_safety_rejections(self):
        env = self._make_guarded_choice_env()
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        agent.adapter.value_policy = lambda _: {'a': 0.9}
        agent.adapter.branch_policy = lambda _, values, mask: 0
        outcome = comparison_script.evaluate_agent(env, agent, 1, 1)
        self.assertEqual(outcome['later_test_rejections'], 1)
        self.assertEqual(outcome['disabled_guard_rejections'], 0)
        self.assertEqual(outcome['rejected_actions'], 1)

    def test_multistep_comparison_requires_multiple_steps(self):
        args = Namespace(model='multistep', horizon=1, updates=1, steps_per_update=2,
                         eval_episodes=2, epochs=1, batch_size=2)
        with self.assertRaisesRegex(ValueError, 'at least two steps'):
            comparison_script.compare_seed(0, args)

    def test_guarded_choice_mask_uses_proposed_values_and_only_leading_guards(self):
        env = self._make_guarded_choice_env()
        original_state = dict(env.current_state)
        for value, expected in ((0.5, [True, False]), (-0.5, [False, True]),
                                (0.9, [True, False])):
            with self.subTest(value=value):
                values = self._guarded_choice_action(0, value)['values']
                self.assertEqual(env.action_masks(values).tolist(), expected)
                self.assertEqual(env.current_state, original_state)

        overlapping = self._GUARDED_CHOICE_MODEL.replace('?a < 0;', '?a <= 1;')
        env = self._make_guarded_choice_env(overlapping)
        self.assertEqual(env.action_masks(self._guarded_choice_action(0, 0.5)['values']).tolist(),
                         [True, True])

        unmatched = self._GUARDED_CHOICE_MODEL.replace('?a < 0;', '?a < -0.25;')
        env = self._make_guarded_choice_env(unmatched)
        self.assertEqual(env.action_masks(self._guarded_choice_action(0, -0.125)['values']).tolist(),
                         [False, False])

    def test_three_branch_mask_and_agent_selection(self):
        env = self._make_guarded_choice_env(self._THREE_BRANCH_MODEL)
        self.assertEqual(env.action_space['branch'].n, 3)
        original_state = dict(env.current_state)
        for value, expected in ((-0.5, [True, False, False]), (0.0, [True, True, False]),
                                (0.75, [False, True, True]), (1.0, [False, True, True])):
            with self.subTest(value=value):
                values = self._guarded_choice_action(0, value)['values']
                self.assertEqual(env.action_masks(values).tolist(), expected)
                self.assertEqual(env.current_state, original_state)
        for branch, value in ((0, -0.5), (1, 0.75)):
            with self.subTest(branch=branch):
                _, _, terminated, _, _ = env.step(self._guarded_choice_action(branch, value))
                self.assertFalse(terminated)
                self.assertEqual(env.current_state['x'], branch + 1)
                env.current_state.update(original_state)
        agent = GuardedChoiceAgentAdapter(lambda _: {'a': 0.75}, lambda _, values, mask: 2)
        action = agent.act(None, env)
        self.assertEqual(action['branch'], 2)
        _, _, terminated, _, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertEqual(env.current_state['x'], 3.0)
        agent = GuardedChoiceAgentAdapter(lambda _: {'a': -0.5}, lambda _, values, mask: 2)
        with self.assertRaisesRegex(ValueError, 'selected a disabled branch'):
            agent.act(None, env)

    def test_three_branch_guard_validation_and_repair(self):
        env = self._make_guarded_choice_env(self._THREE_BRANCH_MODEL)
        _, _, terminated, _, info = env.step(self._guarded_choice_action(2, -0.5))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'disabled_guard')
        self.assertEqual(env.current_state['x'], 0.0)
        _, _, terminated, _, info = env.step(self._guarded_choice_action(2, 1.0))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'later_test')
        env = self._make_guarded_choice_env(self._THREE_BRANCH_MODEL, invalid_action_mode='repair')
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, 0.75))
        self.assertFalse(terminated)
        self.assertTrue(info['action_repaired'])
        self.assertEqual(info['control_action'], 1)
        self.assertEqual(env.current_state['x'], 2.0)

    def test_three_branch_rejects_empty_mask_and_repair(self):
        model = self._THREE_BRANCH_MODEL.replace('?a <= 0;', '?a < -0.75;')
        model = model.replace('?a >= 0;', '?a > 0.75;')
        env = self._make_guarded_choice_env(model, invalid_action_mode='repair')
        values = self._guarded_choice_action(0, 0.25)['values']
        self.assertEqual(env.action_masks(values).tolist(), [False, False, False])
        agent = GuardedChoiceAgentAdapter(lambda _: {'a': 0.25}, lambda _, values, mask: 0)
        with self.assertRaisesRegex(ValueError, 'No guarded branch is enabled'):
            agent.act(None, env)
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, 0.25))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_reason'], 'no_enabled_control_choice')
        self.assertEqual(info['invalid_action_stage'], 'disabled_guard')

    def test_three_branch_rejects_inconsistent_value_bounds(self):
        bounds = {'a': {'min': '-1.0', 'max': '1.0'}}
        different = {'a': {'min': '-1.0', 'max': '0.5'}}
        config = {'branches': {'branch_0': bounds, 'branch_1': bounds, 'branch_2': different}}
        with self.assertRaisesRegex(ValueError, 'inconsistent value bounds'):
            self._make_guarded_choice_env(self._THREE_BRANCH_MODEL, action_space_bounds=config)

    def test_three_branch_rejects_unsupported_choice_shapes(self):
        third = '{ ?a >= 0.5; ?a < 0.9; x := 3; }'
        cases = (
            ('{ ?a >= 0.5; a := *; x := 3; }', 'agent values before the choice'),
            ('{ ?a >= 0.5; { { ?a > 0; { { ?a > 0.5; x := 3; } ++ '
             '{ ?a <= 0.5; x := 4; } } } ++ { ?a <= 0; x := 4; } } }',
             'only assignments and tests'),
        )
        for replacement, message in cases:
            with self.subTest(replacement=replacement):
                with self.assertRaisesRegex(ValueError, message):
                    self._make_guarded_choice_env(self._THREE_BRANCH_MODEL.replace(third, replacement))

    def test_three_branch_ppo_collects_and_updates(self):
        env = self._make_guarded_choice_env(self._THREE_BRANCH_MODEL)
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.875]])):
            transitions = collect_rollout(env, agent, steps=2, horizon=2)
        for transition in transitions:
            self.assertEqual(transition.mask.tolist(), [False, True, True])
            self.assertIn(transition.branch, (1, 2))
            self.assertFalse(transition.rejected)
        optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
        ppo_update(agent.policy, optimizer, transitions, epochs=1, batch_size=2, scale=agent.scale)

    def test_four_branch_masks_and_selection_follow_source_order(self):
        env = self._make_guarded_choice_env(self._FOUR_BRANCH_MODEL)
        self.assertEqual(env.action_space['branch'].n, 4)
        original_state = dict(env.current_state)
        cases = ((-0.5, [True, False, False, False]), (0.0, [False, True, False, False]),
                 (0.375, [False, True, True, False]), (0.75, [False, True, True, True]))
        for value, expected in cases:
            with self.subTest(value=value):
                values = self._guarded_choice_action(0, value)['values']
                self.assertEqual(env.action_masks(values).tolist(), expected)
                self.assertEqual(env.current_state, original_state)
        for branch, value in ((0, -0.5), (1, 0.0), (2, 0.375), (3, 0.75)):
            with self.subTest(branch=branch):
                env.current_state.update(original_state)
                _, _, terminated, _, _ = env.step(self._guarded_choice_action(branch, value))
                self.assertFalse(terminated)
                self.assertEqual(env.current_state['x'], branch + 1)
        agent = GuardedChoiceAgentAdapter(lambda _: {'a': 0.75}, lambda _, values, mask: 3)
        self.assertEqual(agent.act(None, env)['branch'], 3)

    def test_agent_can_select_either_enabled_nonadjacent_branch(self):
        model = self._FOUR_BRANCH_MODEL.replace('?a < 0;', '?a >= 0.5;')
        model = model.replace('?a >= 0;', '?a < 0;')
        model = model.replace('?a >= 0.25;', '?a < -0.5;')
        for branch, expected_x in ((0, 1.0), (3, 4.0)):
            with self.subTest(branch=branch):
                env = self._make_guarded_choice_env(model)
                values = self._guarded_choice_action(branch, 0.75)['values']
                self.assertEqual(env.action_masks(values).tolist(), [True, False, False, True])
                agent = GuardedChoiceAgentAdapter(
                    lambda _: {'a': 0.75}, lambda _, values, mask: branch,
                )
                action = agent.act(None, env)
                self.assertEqual(action['branch'], branch)
                _, _, terminated, _, info = env.step(action)
                self.assertFalse(terminated)
                self.assertFalse(info['action_repaired'])
                self.assertEqual(info['control_action'], branch)
                self.assertEqual(env.current_state['x'], expected_x)

    def test_four_branch_disabled_selection_and_repair(self):
        env = self._make_guarded_choice_env(self._FOUR_BRANCH_MODEL)
        _, _, terminated, _, info = env.step(self._guarded_choice_action(3, -0.5))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'disabled_guard')
        env = self._make_guarded_choice_env(self._FOUR_BRANCH_MODEL, invalid_action_mode='repair')
        _, _, terminated, _, info = env.step(self._guarded_choice_action(3, 1.0))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'later_test')
        self.assertFalse(info['action_repaired'])
        env = self._make_guarded_choice_env(self._FOUR_BRANCH_MODEL, invalid_action_mode='repair')
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, 0.75))
        self.assertFalse(terminated)
        self.assertTrue(info['action_repaired'])
        self.assertEqual(info['control_action'], 1)
        self.assertEqual(env.current_state['x'], 2.0)

    def test_longer_guarded_chain_validates_all_branches(self):
        last = '{ ?a >= 0.5; ?a < 0.9; x := 4; }'
        extra = ' ++ { ?a >= 0.5; x := 5; } ++ { ?a >= 0.5; x := 6; }'
        model = self._FOUR_BRANCH_MODEL.replace(last, last + extra)
        env = self._make_guarded_choice_env(model)
        self.assertEqual(env.action_space['branch'].n, 6)
        values = self._guarded_choice_action(0, 0.75)['values']
        self.assertEqual(env.action_masks(values).tolist(), [False, True, True, True, True, True])
        _, _, terminated, _, _ = env.step(self._guarded_choice_action(5, 0.75))
        self.assertFalse(terminated)
        self.assertEqual(env.current_state['x'], 6.0)
        invalid = model.replace('{ ?a >= 0.5; x := 6; }', '{ ?a >= 0.5; a := *; x := 6; }')
        with self.assertRaisesRegex(ValueError, 'agent values before the choice'):
            self._make_guarded_choice_env(invalid)

    def test_four_branch_checks_last_branch_value_bounds(self):
        bounds = {'a': {'min': '-1.0', 'max': '1.0'}}
        different = {'a': {'min': '-1.0', 'max': '0.5'}}
        config = {'branches': {f'branch_{index}': bounds for index in range(3)}}
        config['branches']['branch_3'] = different
        with self.assertRaisesRegex(ValueError, 'inconsistent value bounds'):
            self._make_guarded_choice_env(self._FOUR_BRANCH_MODEL, action_space_bounds=config)

    def test_nested_masks_use_selected_outer_branch_without_changing_state(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        original_state = dict(env.current_state)
        self.assertEqual(set(env.action_space.spaces), {'branch', 'values', 'branch_0'})
        self.assertEqual(env.action_space['branch'].n, 2)
        self.assertEqual(env.action_space['branch_0']['branch'].n, 2)
        for value, expected in ((0.75, [True, False]), (0.25, [False, True])):
            with self.subTest(value=value):
                values = self._nested_choice_action(0, value, 0)['values']
                self.assertEqual(env.action_masks(values).tolist(), [True, False])
                self.assertEqual(env.action_masks(values, branch_path=(0,)).tolist(), expected)
                self.assertEqual(env.current_state, original_state)
        values = self._nested_choice_action(1, -0.25, 0)['values']
        self.assertEqual(env.action_masks(values).tolist(), [False, True])
        self.assertEqual(env.current_state, original_state)

    def test_nested_actions_execute_selected_path_and_ignore_inactive_selector(self):
        cases = ((0, 0.75, 0, 0.75, 1.0), (0, 0.25, 1, 0.25, 2.0),
                 (1, -0.25, 0, -1.0, 3.0), (1, -0.25, 1, -1.0, 3.0))
        for branch, value, inner, expected_x, expected_y in cases:
            with self.subTest(branch=branch, value=value, inner=inner):
                env = self._make_guarded_choice_env(self._NESTED_MODEL)
                action = self._nested_choice_action(branch, value, inner)
                self.assertTrue(env.action_space.contains(action))
                _, _, terminated, truncated, info = env.step(action)
                self.assertFalse(terminated)
                self.assertFalse(truncated)
                self.assertFalse(info['action_repaired'])
                self.assertEqual((env.current_state['x'], env.current_state['y']),
                                 (expected_x, expected_y))

    def test_agent_can_select_either_enabled_nested_branch(self):
        model = self._NESTED_MODEL.replace('?x >= 0.5;', '?x >= 0;')
        model = model.replace('?x < 0.5;', '?x >= 0;')
        for inner, expected_y in ((0, 1.0), (1, 2.0)):
            with self.subTest(inner=inner):
                env = self._make_guarded_choice_env(model)
                action = self._nested_choice_action(0, 0.25, inner)
                self.assertEqual(env.action_masks(action['values'], branch_path=(0,)).tolist(),
                                 [True, True])
                _, _, terminated, _, info = env.step(action)
                self.assertFalse(terminated)
                self.assertFalse(info['action_repaired'])
                self.assertEqual(env.current_state['y'], expected_y)

    def test_nested_step_revalidates_both_guards_and_restores_state(self):
        for branch, value, inner in ((1, 0.75, 0), (0, 0.75, 1)):
            with self.subTest(branch=branch, inner=inner):
                env = self._make_guarded_choice_env(self._NESTED_MODEL)
                original_state = dict(env.current_state)
                _, _, terminated, _, info = env.step(self._nested_choice_action(branch, value, inner))
                self.assertTrue(terminated)
                self.assertEqual(info['invalid_action_stage'], 'disabled_guard')
                self.assertEqual(env.current_state, original_state)

    def test_nested_mask_rejects_bad_paths_and_disabled_outer_branch(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        values = self._nested_choice_action(0, 0.75, 0)['values']
        for path in ((1,), (2,), (-1,), (True,), (0, 0), '0'):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    env.action_masks(values, branch_path=path)
        values = self._nested_choice_action(1, -0.25, 0)['values']
        with self.assertRaisesRegex(ValueError, 'disabled'):
            env.action_masks(values, branch_path=(0,))

    def test_nested_mask_restores_state_and_handler_on_prefix_failure(self):
        model = self._NESTED_MODEL.replace('x := a;', 'x := a; ?x < 0.5;')
        env = self._make_guarded_choice_env(model)
        original_state = dict(env.current_state)
        original_handler = lambda name: -1.0
        env._nondeterministic_assignment_handler = original_handler
        values = self._nested_choice_action(0, 0.75, 0)['values']
        with self.assertRaisesRegex(ValueError, 'prefix failed'):
            env.action_masks(values, branch_path=(0,))
        self.assertEqual(env.current_state, original_state)
        self.assertIs(env._nondeterministic_assignment_handler, original_handler)
        _, _, terminated, _, info = env.step(self._nested_choice_action(0, 0.75, 0))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'later_test')
        self.assertEqual(env.current_state, original_state)

    def test_nested_mask_restores_state_on_guard_evaluation_error(self):
        model = self._NESTED_MODEL.replace('?x >= 0.5;', '?1/x > 0;')
        env = self._make_guarded_choice_env(model)
        original_state = dict(env.current_state)
        values = self._nested_choice_action(0, 0.0, 0)['values']
        with self.assertRaisesRegex(RuntimeError, 'Error evaluating expression'):
            env.action_masks(values, branch_path=(0,))
        self.assertEqual(env.current_state, original_state)
        self.assertFalse(hasattr(env, '_nondeterministic_assignment_handler'))
        with self.assertRaisesRegex(RuntimeError, 'Error evaluating expression'):
            env.step(self._nested_choice_action(0, 0.0, 0))
        self.assertEqual(env.current_state, original_state)
        self.assertFalse(hasattr(env, '_nondeterministic_assignment_handler'))

    def test_nested_choices_can_be_unguarded_at_both_levels(self):
        model = self._NESTED_MODEL.replace('?a >= 0;', 'x := 0;')
        model = model.replace('?x >= 0.5; y := 1;', 'y := 1;')
        env = self._make_guarded_choice_env(model)
        values = self._nested_choice_action(0, -0.25, 0)['values']
        self.assertEqual(env.action_masks(values).tolist(), [True, True])
        self.assertEqual(env.action_masks(values, branch_path=(0,)).tolist(), [True, True])
        _, _, terminated, _, _ = env.step(self._nested_choice_action(0, -0.25, 0))
        self.assertFalse(terminated)
        self.assertEqual((env.current_state['x'], env.current_state['y']), (-0.25, 1.0))

    def test_both_outer_branches_can_have_nested_choices(self):
        model = self._NESTED_MODEL.replace(
            '?a < 0; x := -1; y := 3;',
            '?a < 0; x := -1; { { ?x < 0; y := 3; } ++ { ?x >= 0; y := 4; } }',
        )
        env = self._make_guarded_choice_env(model)
        action = self._nested_choice_action(1, -0.25, 0)
        action['branch_1'] = {'branch': 0}
        self.assertTrue(env.action_space.contains(action))
        self.assertEqual(env.action_masks(action['values'], branch_path=(1,)).tolist(), [True, False])
        _, _, terminated, _, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertEqual((env.current_state['x'], env.current_state['y']), (-1.0, 3.0))

    def test_nested_action_validates_inactive_selector_and_structure(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        action = self._nested_choice_action(1, -0.25, 2)
        _, _, terminated, _, info = env.step(action)
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_reason'], 'action_value_outside_space')
        action = self._nested_choice_action(1, -0.25, True)
        with self.assertRaises(ValueError):
            env.step(action)
        action = self._nested_choice_action(1, -0.25, 0)
        del action['branch_0']
        with self.assertRaises(ValueError):
            env.step(action)

    def test_nested_checks_bounds_for_every_flattened_path(self):
        bounds = {'a': {'min': '-1.0', 'max': '1.0'}}
        different = {'a': {'min': '-1.0', 'max': '0.5'}}
        config = {'branches': {'branch_0': bounds, 'branch_1': bounds, 'branch_2': different}}
        with self.assertRaisesRegex(ValueError, 'inconsistent value bounds'):
            self._make_guarded_choice_env(self._NESTED_MODEL, action_space_bounds=config)

    def test_nested_choice_executes_commands_after_selected_inner_branch(self):
        model = self._NESTED_MODEL.replace(
            '{ ?x < 0.5; y := 2; }\n                }',
            '{ ?x < 0.5; y := 2; }\n                }; x := y;',
        )
        for value, inner, expected in ((0.75, 0, 1.0), (0.25, 1, 2.0), (-0.25, 0, -1.0)):
            with self.subTest(value=value):
                env = self._make_guarded_choice_env(model)
                action = self._nested_choice_action(0 if value >= 0 else 1, value, inner)
                _, _, terminated, _, _ = env.step(action)
                self.assertFalse(terminated)
                self.assertEqual(env.current_state['x'], expected)

    def test_nested_mask_does_not_run_suffix_and_step_restores_failed_suffix(self):
        model = self._NESTED_MODEL.replace(
            '{ ?x < 0.5; y := 2; }\n                }',
            '{ ?x < 0.5; y := 2; }\n                }; ?y = 99;',
        )
        env = self._make_guarded_choice_env(model)
        state = dict(env.current_state)
        action = self._nested_choice_action(0, 0.75, 0)
        self.assertEqual(env.action_masks(action['values'], branch_path=(0,)).tolist(), [True, False])
        self.assertEqual(env.current_state, state)
        _, _, terminated, _, info = env.step(action)
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'later_test')
        self.assertEqual(env.current_state, state)
        action['branch_0']['branch'] = 1
        _, _, terminated, _, info = env.step(action)
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'disabled_guard')
        self.assertEqual(env.current_state, state)

    def test_unguarded_inner_choice_can_have_following_commands(self):
        model = self._NESTED_MODEL.replace('?x >= 0.5;', '').replace('?x < 0.5;', '')
        model = model.replace('y := 2; }\n                }', 'y := 2; }\n                }; x := y;')
        model = model.replace('x := y;', '{ x := y; }')
        for inner in (0, 1):
            with self.subTest(inner=inner):
                env = self._make_guarded_choice_env(model)
                action = self._nested_choice_action(0, 0.75, inner)
                self.assertEqual(env.action_masks(action['values'], branch_path=(0,)).tolist(),
                                 [True, True])
                _, _, terminated, _, _ = env.step(action)
                self.assertFalse(terminated)
                self.assertEqual(env.current_state['x'], inner + 1)

    def test_nested_suffix_rejects_branch_local_values_and_multiple_choices(self):
        suffix = '{ ?x < 0.5; y := 2; }\n                }'
        model = self._NESTED_MODEL.replace(suffix, suffix + '; a := *;')
        with self.assertRaisesRegex(ValueError, 'agent values before the choice'):
            self._make_guarded_choice_env(model)
        model = self._NESTED_MODEL.replace(suffix, suffix + '; { y := 3; ++ y := 4; }')
        with self.assertRaisesRegex(ValueError, 'at most one nested choice'):
            self._make_guarded_choice_env(model)

    @staticmethod
    def _branch_local_nested_model():
        model = TestGuardedChoice._NESTED_MODEL.replace('a := *;', '')
        model = model.replace('?a >= 0;', '?x >= 0; a := *;')
        return model.replace('?a < 0;', '?x < 0;')

    def test_branch_local_values_are_used_for_inner_masks_and_selected_execution(self):
        env = self._make_guarded_choice_env(self._branch_local_nested_model())
        self.assertEqual(set(env.action_space.spaces), {'branch', 'values', 'branch_0'})
        self.assertEqual(set(env.action_space['branch_0']['values'].spaces), {'a'})
        self.assertEqual(env.action_masks({}).tolist(), [True, False])
        for value, inner in ((0.75, 0), (0.25, 1)):
            with self.subTest(value=value):
                action = env.action_space.sample()
                action['branch'], action['branch_0']['branch'] = 0, inner
                action['branch_0']['values']['a'] = np.asarray(value, dtype=np.float32)
                state = dict(env.current_state)
                mask = env.action_masks(action['branch_0']['values'], branch_path=(0,))
                self.assertEqual(mask.tolist(), [inner == 0, inner == 1])
                self.assertEqual(env.current_state, state)
                _, _, terminated, _, _ = env.step(action)
                self.assertFalse(terminated)
                self.assertEqual((env.current_state['a'], env.current_state['y']), (value, inner + 1))
                env.current_state.update(state)

    def test_inactive_branch_values_are_validated_but_never_applied(self):
        env = self._make_guarded_choice_env(self._branch_local_nested_model())
        env.current_state.update({'x': -1.0, 'a': 0.25})
        action = env.action_space.sample()
        action['branch'] = 1
        action['branch_0']['values']['a'] = np.asarray(0.75, dtype=np.float32)
        _, _, terminated, _, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertEqual((env.current_state['a'], env.current_state['y']), (0.25, 3.0))
        action['branch_0']['values']['a'] = np.asarray(2.0, dtype=np.float32)
        _, _, terminated, _, info = env.step(action)
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_reason'], 'action_value_outside_space')
        action['branch_0']['values']['a'] = True
        with self.assertRaisesRegex(ValueError, 'scalars'):
            env.step(action)

    def test_global_and_branch_local_values_are_combined(self):
        model = self._NESTED_MODEL.replace('x := a;', 'x := *;')
        env = self._make_guarded_choice_env(model)
        action = env.action_space.sample()
        action['branch'], action['branch_0']['branch'] = 0, 1
        action['values']['a'] = np.asarray(0.75, dtype=np.float32)
        action['branch_0']['values']['x'] = np.asarray(0.25, dtype=np.float32)
        proposed = {'a': action['values']['a'], 'x': action['branch_0']['values']['x']}
        self.assertEqual(env.action_masks(action['values']).tolist(), [True, False])
        self.assertEqual(env.action_masks(proposed, branch_path=(0,)).tolist(), [False, True])
        _, _, terminated, _, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.75, 0.25))

    def test_branch_local_values_without_nested_choice(self):
        model = self._GUARDED_CHOICE_MODEL.replace('a := *;', '', 1)
        model = model.replace('?a >= 0;', 'a := *; ?a >= 0;')
        env = self._make_guarded_choice_env(model)
        self.assertEqual(set(env.action_space.spaces), {'branch', 'values', 'branch_0'})
        self.assertEqual(set(env.action_space['branch_0'].spaces), {'values'})
        action = env.action_space.sample()
        action['branch'] = 0
        action['branch_0']['values']['a'] = np.asarray(0.5, dtype=np.float32)
        _, _, terminated, _, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.5, 1.0))

    def test_adapter_supplies_branch_local_values_to_inner_policy(self):
        env = self._make_guarded_choice_env(self._branch_local_nested_model())
        calls = []

        def select_inner(_, values, path, mask):
            calls.append((values, path, mask.tolist()))
            return 1

        agent = GuardedChoiceAgentAdapter(
            lambda _: {'branch_0': {'values': {'a': 0.25}}},
            lambda _, values, mask: 0, nested_branch_policy=select_inner,
        )
        action = agent.act(None, env)
        self.assertEqual(action['values'], {})
        self.assertEqual(action['branch_0']['branch'], 1)
        self.assertEqual(calls[0][1:], ((0,), [False, True]))
        self.assertEqual(float(calls[0][0]['a']), 0.25)
        _, _, terminated, _, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertEqual(env.current_state['y'], 2.0)

    def test_simple_guarded_repair_uses_repaired_branch_values(self):
        model = self._GUARDED_CHOICE_MODEL.replace('a := *;', '', 1)
        model = model.replace('?a >= 0;', 'a := *; ?a >= 0;')
        env = self._make_guarded_choice_env(model, invalid_action_mode='repair')
        action = env.action_space.sample()
        action['branch'] = 1
        action['branch_0']['values']['a'] = np.asarray(0.5, dtype=np.float32)
        _, _, terminated, _, info = env.step(action)
        self.assertFalse(terminated)
        self.assertTrue(info['action_repaired'])
        self.assertEqual(info['control_action'], 0)
        self.assertEqual(env.current_state['a'], 0.5)

    def test_nested_repair_is_explicitly_unsupported(self):
        with self.assertRaisesRegex(ValueError, 'repair.*nested'):
            self._make_guarded_choice_env(self._NESTED_MODEL, invalid_action_mode='repair')
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        env.config['invalid_action_mode'] = 'repair'
        with self.assertRaisesRegex(ValueError, 'repair.*nested'):
            env.step(self._nested_choice_action(0, 0.75, 0))

    def test_adapter_requires_nested_policy_for_nested_action_space(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        for value, branch in ((0.75, 0), (-0.25, 1)):
            with self.subTest(branch=branch):
                agent = GuardedChoiceAgentAdapter(
                    lambda _: {'a': value}, lambda _, values, mask: branch
                )
                with self.assertRaisesRegex(ValueError, 'nested branch policy'):
                    agent.act(None, env)

    def test_adapter_selects_nested_branches_and_fills_inactive_selector(self):
        cases = ((0.75, 0, 0, 1.0), (0.25, 0, 1, 2.0), (-0.25, 1, 0, 3.0))
        for value, outer, inner, expected_y in cases:
            with self.subTest(value=value):
                env = self._make_guarded_choice_env(self._NESTED_MODEL)
                observation = object()
                calls = []

                def select_inner(obs, values, path, mask):
                    calls.append((obs, float(values['a']), path, mask.tolist()))
                    return int(np.flatnonzero(mask)[0])

                agent = GuardedChoiceAgentAdapter(
                    lambda _: {'a': value},
                    lambda _, values, mask: int(np.flatnonzero(mask)[0]),
                    nested_branch_policy=select_inner,
                )
                state = dict(env.current_state)
                action = agent.act(observation, env)
                self.assertEqual(env.current_state, state)
                self.assertEqual((action['branch'], action['branch_0']['branch']), (outer, inner))
                self.assertTrue(env.action_space.contains(action))
                expected_calls = [(observation, value, (0,), [inner == 0, inner == 1])]
                self.assertEqual(calls, expected_calls if outer == 0 else [])
                _, _, terminated, _, _ = env.step(action)
                self.assertFalse(terminated)
                self.assertEqual(env.current_state['y'], expected_y)

    def test_adapter_selects_nested_branch_on_either_outer_branch(self):
        model = self._NESTED_MODEL.replace(
            '?a < 0; x := -1; y := 3;',
            '?a < 0; x := -1; { { ?x < 0; y := 3; } ++ '
            '{ ?x >= 0; y := 4; } ++ { ?x < 0; y := 5; } }',
        )
        env = self._make_guarded_choice_env(model)
        calls = []

        def select_inner(_, values, path, mask):
            calls.append((path, mask.tolist()))
            return 2

        agent = GuardedChoiceAgentAdapter(
            lambda _: {'a': -0.25}, lambda _, values, mask: 1,
            nested_branch_policy=select_inner,
        )
        action = agent.act(None, env)
        self.assertEqual(calls, [((1,), [True, False, True])])
        self.assertEqual(action['branch_0'], {'branch': 0})
        self.assertEqual(action['branch_1'], {'branch': 2})
        self.assertTrue(env.action_space.contains(action))
        _, _, terminated, _, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertEqual(env.current_state['y'], 5.0)

    def test_adapter_rejects_invalid_inner_choices_and_empty_masks(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        for selection, message in ((1, 'disabled'), (2, 'out-of-range'), (True, 'integer')):
            with self.subTest(selection=selection):
                agent = GuardedChoiceAgentAdapter(
                    lambda _: {'a': 0.75}, lambda _, values, mask: 0,
                    nested_branch_policy=lambda _, values, path, mask: selection,
                )
                with self.assertRaisesRegex(ValueError, message):
                    agent.act(None, env)
        model = self._NESTED_MODEL.replace('?x >= 0.5;', '?x > 1;')
        model = model.replace('?x < 0.5;', '?x < 0;')
        env = self._make_guarded_choice_env(model)
        agent = GuardedChoiceAgentAdapter(
            lambda _: {'a': 0.75}, lambda _, values, mask: 0,
            nested_branch_policy=lambda _, values, path, mask: 0,
        )
        with self.assertRaisesRegex(ValueError, 'No guarded branch is enabled'):
            agent.act(None, env)

    def test_adapter_without_masks_leaves_nested_validation_to_environment(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        calls = []

        def select_inner(_, values, path, mask):
            calls.append((path, mask))
            return 1

        agent = GuardedChoiceAgentAdapter(
            lambda _: {'a': 0.75}, lambda _, values, mask: 0,
            use_action_mask=False, nested_branch_policy=select_inner,
        )
        with patch.object(env, 'action_masks', side_effect=AssertionError('unexpected mask')):
            action = agent.act(None, env)
        self.assertEqual(calls, [((0,), None)])
        _, _, terminated, _, info = env.step(action)
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'disabled_guard')

    def test_adapter_surfaces_nested_preview_failure(self):
        model = self._NESTED_MODEL.replace('x := a;', 'x := a; ?x < 0.5;')
        env = self._make_guarded_choice_env(model)
        state = dict(env.current_state)
        agent = GuardedChoiceAgentAdapter(
            lambda _: {'a': 0.75}, lambda _, values, mask: 0,
            nested_branch_policy=lambda _, values, path, mask: 0,
        )
        with self.assertRaisesRegex(ValueError, 'prefix failed'):
            agent.act(None, env)
        self.assertEqual(env.current_state, state)

    def test_nested_ppo_samples_active_mask_and_records_joint_probability(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        self.assertEqual(agent.policy.nested_branch_counts, {0: 2})
        for value, outer, inner, expected_y in ((0.75, 0, 0, 1.0), (0.25, 0, 1, 2.0),
                                                 (-0.25, 1, None, 3.0)):
            with self.subTest(value=value):
                env.current_state.update({'a': 0.0, 'x': 0.0, 'y': 0.0})
                with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[(value + 1) / 2]])):
                    transition, _ = self._collect_nested_transition(env, agent)
                self.assertEqual((transition.branch, transition.nested_branch), (outer, inner))
                if inner is None:
                    self.assertIsNone(transition.nested_mask)
                else:
                    self.assertTrue(transition.nested_mask[inner])
                self.assertFalse(transition.rejected)
                self.assertEqual(env.current_state['y'], expected_y)
                self.assertAlmostEqual(transition.log_probability, self._nested_ppo_log_probability(
                    agent, transition
                ), places=5)

    @staticmethod
    def _collect_nested_transition(env, agent):
        return collect_transition(env, agent, env._get_observation(), 0, 1)

    @staticmethod
    def _nested_ppo_log_probability(agent, transition):
        observations = torch.as_tensor(transition.observation).reshape(1, -1)
        unit_values = torch.tensor([[transition.unit_value]])
        branches = torch.tensor([transition.branch])
        masks = torch.as_tensor(transition.mask).reshape(1, -1)
        nested_branches = torch.tensor([
            transition.nested_branch if transition.nested_branch is not None else -1
        ])
        probabilities, _, _ = evaluate_actions(
            agent.policy, observations, unit_values, branches, masks, np.log(agent.scale),
            nested_branches, [transition.nested_mask],
        )
        return probabilities.item()

    def test_nested_ppo_trains_active_heads_with_different_branch_counts(self):
        model = self._NESTED_MODEL.replace('?x >= 0.5;', '?x >= 0;')
        model = model.replace('?x < 0.5;', '?x >= 0;')
        model = model.replace('?a < 0;', '?a <= 0;')
        model = model.replace('x := -1; y := 3;',
                              'x := -1; { { y := 3; } ++ { y := 4; } ++ { y := 5; } }')
        env = self._make_guarded_choice_env(model)
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        transitions = self._collect_forced_nested_transitions(env, agent)
        optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
        initial = {name: param.detach().clone() for name, param in agent.policy.named_parameters()
                   if 'nested_branch_heads' in name}
        ppo_update(agent.policy, optimizer, transitions, epochs=1, batch_size=5, scale=agent.scale)
        self.assertTrue(all(torch.isfinite(param).all() for param in agent.policy.parameters()))
        self.assertEqual(agent.policy.nested_branch_counts, {0: 2, 1: 3})
        for name, param in agent.policy.named_parameters():
            if name in initial:
                self.assertFalse(torch.equal(initial[name], param), name)

    def _collect_forced_nested_transitions(self, env, agent):
        transitions = []
        for outer, branch_count in ((0, 2), (1, 3)):
            for inner in range(branch_count):
                with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.5]])):
                    with patch('guarded_choice_ppo.Categorical.sample',
                               side_effect=[torch.tensor([outer]), torch.tensor([inner])]):
                        transition, _ = self._collect_nested_transition(env, agent)
                transitions.append(transition)
        return transitions

    def test_nested_ppo_without_masks_records_all_enabled_inner_options(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        agent = GuardedChoicePPOAgent(env, use_action_mask=False)
        with patch.object(env, 'action_masks', side_effect=AssertionError('unexpected mask')):
            with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.875]])):
                with patch('guarded_choice_ppo.Categorical.sample',
                           side_effect=[torch.tensor([0]), torch.tensor([1])]):
                    transition, _ = self._collect_nested_transition(env, agent)
        self.assertEqual(transition.branch, 0)
        self.assertEqual(transition.nested_mask.tolist(), [True, True])
        self.assertEqual(transition.nested_branch, 1)
        self.assertTrue(transition.rejected)

    def test_nested_ppo_ignores_inactive_inner_head_during_update(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        agent = GuardedChoicePPOAgent(env, use_action_mask=True)
        with patch('guarded_choice_ppo.Beta.sample', return_value=torch.tensor([[0.375]])):
            transition, _ = self._collect_nested_transition(env, agent)
        self.assertIsNone(transition.nested_branch)
        optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)
        ppo_update(agent.policy, optimizer, [transition], epochs=1, batch_size=1, scale=agent.scale)
        for param in agent.policy.nested_branch_heads.parameters():
            self.assertIsNone(param.grad)

    def test_nested_ppo_training_runs_end_to_end(self):
        env = self._make_guarded_choice_env(self._NESTED_MODEL)
        env.config['reward_function_body'] = 'y'
        agent, stats = train_guarded_choice_ppo(
            env, True, seed=3, updates=2, steps_per_update=4, horizon=1, epochs=1, batch_size=4
        )
        self.assertEqual([item['attempted_actions'] for item in stats], [4, 4])
        self.assertTrue(all(item['rejected_actions'] == 0 for item in stats))
        self.assertEqual(agent.policy.nested_branch_counts, {0: 2})

    def test_unguarded_branches_are_always_enabled_without_mutating_state(self):
        env = self._make_guarded_choice_env(self._UNGUARDED_MODEL)
        original_state = dict(env.current_state)
        for value, expected in ((-0.5, [True, True, True]), (0.5, [True, False, True]),
                                (1.0, [True, False, True])):
            with self.subTest(value=value):
                values = self._guarded_choice_action(0, value)['values']
                self.assertEqual(env.action_masks(values).tolist(), expected)
                self.assertEqual(env.current_state, original_state)

    def test_unguarded_branches_execute_with_other_guards_enabled(self):
        for branch, expected in ((0, 1.0), (1, 2.0), (2, 3.0)):
            with self.subTest(branch=branch):
                env = self._make_guarded_choice_env(self._UNGUARDED_MODEL)
                agent = GuardedChoiceAgentAdapter(
                    lambda _: {'a': -0.5}, lambda _, values, mask: branch,
                )
                _, _, terminated, _, info = env.step(agent.act(None, env))
                self.assertFalse(terminated)
                self.assertNotIn('invalid_action_stage', info)
                self.assertEqual(env.current_state['x'], expected)

    def test_middle_unguarded_branch_is_enabled_and_can_be_repaired_to(self):
        model = self._UNGUARDED_MODEL.replace('x := 1; ?a < 0.75;', '?a >= 0; x := 1;')
        model = model.replace('?a < 0; x := 2;', 'x := 2;')
        model = model.replace('x := 3;', '?a < 0; x := 3;')
        env = self._make_guarded_choice_env(model, invalid_action_mode='repair')
        values = self._guarded_choice_action(0, -0.5)['values']
        self.assertEqual(env.action_masks(values).tolist(), [False, True, True])
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, -0.5))
        self.assertFalse(terminated)
        self.assertTrue(info['action_repaired'])
        self.assertEqual(info['control_action'], 1)
        self.assertEqual(env.current_state['x'], 2.0)

    def test_choice_with_only_unguarded_branches(self):
        model = self._UNGUARDED_MODEL.replace('?a < 0; x := 2;', 'x := 2;')
        env = self._make_guarded_choice_env(model)
        values = self._guarded_choice_action(0, 0.5)['values']
        self.assertEqual(env.action_masks(values).tolist(), [True, True, True])
        _, _, terminated, _, _ = env.step(self._guarded_choice_action(1, 0.5))
        self.assertFalse(terminated)
        self.assertEqual(env.current_state['x'], 2.0)

    def test_unguarded_branch_later_test_is_validated_without_repair(self):
        env = self._make_guarded_choice_env(self._UNGUARDED_MODEL, invalid_action_mode='repair')
        values = self._guarded_choice_action(0, 1.0)['values']
        self.assertEqual(env.action_masks(values).tolist(), [True, False, True])
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, 1.0))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'later_test')
        self.assertFalse(info['action_repaired'])
        self.assertEqual(env.current_state['x'], 0.0)

    def test_repair_uses_first_unguarded_branch_and_checks_later_tests(self):
        env = self._make_guarded_choice_env(self._UNGUARDED_MODEL, invalid_action_mode='repair')
        _, _, terminated, _, info = env.step(self._guarded_choice_action(1, 0.5))
        self.assertFalse(terminated)
        self.assertTrue(info['action_repaired'])
        self.assertEqual(info['control_action'], 0)
        self.assertEqual(env.current_state['x'], 1.0)
        env = self._make_guarded_choice_env(self._UNGUARDED_MODEL, invalid_action_mode='repair')
        _, _, terminated, _, info = env.step(self._guarded_choice_action(1, 1.0))
        self.assertTrue(terminated)
        self.assertTrue(info['action_repaired'])
        self.assertEqual(info['invalid_action_stage'], 'later_test')
        self.assertEqual(env.current_state['x'], 0.0)

    def test_repair_can_select_a_final_unguarded_branch(self):
        model = self._UNGUARDED_MODEL.replace('x := 1; ?a < 0.75;', '?a < -0.75; x := 1;')
        env = self._make_guarded_choice_env(model, invalid_action_mode='repair')
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, 0.5))
        self.assertFalse(terminated)
        self.assertTrue(info['action_repaired'])
        self.assertEqual(info['control_action'], 2)
        self.assertEqual(env.current_state['x'], 3.0)

    def test_guarded_choice_mask_runs_prefix_without_changing_state(self):
        model_text = self._GUARDED_CHOICE_MODEL.replace(
            'a := *;', 'x := 0.25; a := *; ?x > 0;'
        ).replace('?a >= 0;', '?a >= x;')
        env = self._make_guarded_choice_env(model_text)
        original_handler = lambda name: -1.0
        env._nondeterministic_assignment_handler = original_handler
        values = self._guarded_choice_action(0, 0.5)['values']
        self.assertEqual(env.action_masks(values).tolist(), [True, False])
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.0, 0.0))
        self.assertIs(env._nondeterministic_assignment_handler, original_handler)

    def test_guarded_choice_mask_rejects_bad_values_and_restores_state_on_errors(self):
        env = self._make_guarded_choice_env()
        for values in (None, {}, {'a': np.asarray(2.0, dtype=np.float32)}):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    env.action_masks(values)
        model_text = self._GUARDED_CHOICE_MODEL.replace('?a >= 0;', '?1/a > 0;')
        env = self._make_guarded_choice_env(model_text)
        env.current_state['a'] = 0.5
        with self.assertRaisesRegex(RuntimeError, 'Error evaluating expression'):
            env.action_masks(self._guarded_choice_action(0, 0.0)['values'])
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.5, 0.0))
        self.assertFalse(hasattr(env, '_nondeterministic_assignment_handler'))

        model_text = self._GUARDED_CHOICE_MODEL.replace('a := *;', 'a := *; ?a < 0;')
        env = self._make_guarded_choice_env(model_text)
        with self.assertRaisesRegex(ValueError, 'prefix failed'):
            env.action_masks(self._guarded_choice_action(0, 0.5)['values'])
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.0, 0.0))

    def test_guarded_choice_mask_does_not_replace_final_validation(self):
        env = self._make_guarded_choice_env()
        values = self._guarded_choice_action(0, 0.5)['values']
        self.assertEqual(env.action_masks(values).tolist(), [True, False])
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, -0.5))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_reason'], 'test_condition_failed')

    def test_guarded_choice_executes_selected_valid_branch(self):
        env = self._make_guarded_choice_env()
        self.assertEqual(set(env.action_space.spaces), {'branch', 'values'})
        self.assertEqual(env.action_space['branch'].n, 2)
        self.assertEqual(set(env.action_space['values'].spaces), {'a'})

        for branch, value, expected in ((0, 0.5, 1.0), (1, -0.5, 2.0)):
            with self.subTest(value=value):
                env.current_state.update({'a': 0.0, 'x': 0.0})
                action = self._guarded_choice_action(branch, value)
                self.assertTrue(env.action_space.contains(action))
                _, _, terminated, truncated, info = env.step(action)
                self.assertFalse(terminated)
                self.assertFalse(truncated)
                self.assertNotIn('invalid_action_stage', info)
                self.assertEqual(env.current_state['a'], value)
                self.assertEqual(env.current_state['x'], expected)

    def test_guarded_choice_rejects_failed_safety_test(self):
        env = self._make_guarded_choice_env()
        _, reward, terminated, truncated, info = env.step(self._guarded_choice_action(0, 0.9))
        self.assertEqual((reward, terminated, truncated), (-100.0, True, False))
        self.assertEqual(info['invalid_action_reason'], 'test_condition_failed')
        self.assertEqual(info['invalid_action_stage'], 'later_test')
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.0, 0.0))

    def test_guarded_choice_agent_mode_retains_branch_selector(self):
        agent_env = self._make_guarded_choice_env(control_choice_mode='agent')
        self.assertEqual(agent_env.action_space['branch'].n, 2)

    def test_guarded_choice_validates_action_structure_and_bounds(self):
        env = self._make_guarded_choice_env()
        with self.assertRaisesRegex(ValueError, 'exactly the generated action-space keys'):
            env.step({'branch': 0})
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, 2.0))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_reason'], 'action_value_outside_space')
        self.assertNotIn('invalid_action_stage', info)

    def test_guarded_choice_allows_agent_to_choose_between_matching_guards(self):
        model_text = self._GUARDED_CHOICE_MODEL.replace('?a < 0;', '?a <= 1;')
        env = self._make_guarded_choice_env(model_text)
        for branch, expected in ((0, 1.0), (1, 2.0)):
            with self.subTest(branch=branch):
                env.current_state.update({'a': 0.0, 'x': 0.0})
                _, _, terminated, _, _ = env.step(self._guarded_choice_action(branch, 0.5))
                self.assertFalse(terminated)
                self.assertEqual(env.current_state['x'], expected)

    def test_guarded_choice_does_not_retry_after_failed_safety_test(self):
        model_text = self._GUARDED_CHOICE_MODEL.replace('?a < 0;', '?a <= 1;')
        env = self._make_guarded_choice_env(model_text)
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, 0.9))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_reason'], 'test_condition_failed')
        self.assertEqual(env.current_state['x'], 0.0)

    def test_guarded_choice_repair_rejects_when_no_guard_passes(self):
        model_text = self._GUARDED_CHOICE_MODEL.replace('?a < 0;', '?a < -0.25;')
        env = self._make_guarded_choice_env(model_text, invalid_action_mode='repair')
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, -0.125))
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_reason'], 'no_enabled_control_choice')
        self.assertEqual(info['invalid_action_stage'], 'disabled_guard')
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.0, 0.0))

    def test_guarded_choice_penalizes_disabled_selection(self):
        env = self._make_guarded_choice_env(invalid_action_penalty=-7.0)
        _, reward, terminated, truncated, info = env.step(self._guarded_choice_action(0, -0.5))
        self.assertEqual((reward, terminated, truncated), (-7.0, True, False))
        self.assertEqual(info['invalid_action_reason'], 'test_condition_failed')
        self.assertEqual(info['invalid_action_stage'], 'disabled_guard')
        self.assertFalse(info['action_repaired'])
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.0, 0.0))

    def test_repaired_guarded_choice_reports_later_test_failure(self):
        env = self._make_guarded_choice_env(invalid_action_mode='repair')
        _, _, terminated, _, info = env.step(self._guarded_choice_action(0, -0.9))
        self.assertTrue(terminated)
        self.assertTrue(info['action_repaired'])
        self.assertEqual(info['invalid_action_stage'], 'later_test')

    def test_guarded_choice_repairs_disabled_selection(self):
        env = self._make_guarded_choice_env(
            invalid_action_mode='repair', repair_penalty=-5.0
        )
        disabled = self._guarded_choice_action(0, -0.5)
        _, reward, terminated, truncated, info = env.step(disabled)
        self.assertEqual((reward, terminated, truncated), (-5.0, False, False))
        self.assertEqual((env.current_state['a'], env.current_state['x']), (-0.5, 2.0))
        self.assertEqual(info['attempted_action'], disabled)
        self.assertEqual(info['control_action'], 1)
        self.assertTrue(info['action_repaired'])

    def test_guarded_choice_rejects_unsafe_repair(self):
        env = self._make_guarded_choice_env(invalid_action_mode='repair')
        _, reward, terminated, truncated, info = env.step(self._guarded_choice_action(0, -0.9))
        self.assertEqual((reward, terminated, truncated), (-100.0, True, False))
        self.assertEqual(info['invalid_action_reason'], 'test_condition_failed')
        self.assertTrue(info['action_repaired'])
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.0, 0.0))

    def test_guarded_choice_does_not_repair_out_of_range_branch(self):
        env = self._make_guarded_choice_env(invalid_action_mode='repair')
        _, _, terminated, _, info = env.step(self._guarded_choice_action(2, 0.5))
        self.assertTrue(terminated)
        self.assertFalse(info['action_repaired'])

    def test_guarded_choice_rejects_unsupported_controller_and_mode(self):
        model_text = self._GUARDED_CHOICE_MODEL.replace('?a < 0;', '?a < 0; a := *;')
        with self.assertRaisesRegex(ValueError, 'agent values before the choice'):
            self._make_guarded_choice_env(model_text)
        with self.assertRaisesRegex(ValueError, 'Unsupported control_choice_mode'):
            self._make_guarded_choice_env(control_choice_mode='hybrid')

    def test_guarded_choice_restores_state_after_guard_evaluation_error(self):
        model_text = self._GUARDED_CHOICE_MODEL.replace('?a >= 0;', '?1/a > 0;')
        env = self._make_guarded_choice_env(model_text)
        env.current_state['a'] = 0.5
        with self.assertRaisesRegex(RuntimeError, 'Error evaluating expression'):
            env.step(self._guarded_choice_action(0, 0.0))
        self.assertEqual((env.current_state['a'], env.current_state['x']), (0.5, 0.0))
