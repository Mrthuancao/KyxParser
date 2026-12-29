import unittest
from pathlib import Path

import numpy as np
from gymnasium import spaces

from ast_config import Choice, FunctionCall, VarRef
from generator_core import GymnasiumEnvironmentGenerator
from keymaera_parser import KeYmaeraParser


class TestModelIntegration(unittest.TestCase):
    def test_car2_fixed_constant_metadata_drives_four_way_discrete_controller(self):
        model_text = Path('test/input/withBound/car2.txt').read_text(encoding='utf-8')
        model_ast = KeYmaeraParser(model_text).parse()
        generator = GymnasiumEnvironmentGenerator('Car2')
        generated_code = generator.generate_environment_code(model_ast)

        constants = {constant.name: constant.value for constant in generator.config.constants}
        self.assertEqual(
            {name: constants[name] for name in ('ep', 'b', 'A', 'Vmax', 'GDelta')},
            {'ep': '0.2', 'b': '1.0', 'A': '1.0', 'Vmax': '5.0', 'GDelta': '15.0'},
        )
        self.assertEqual(generator.config.action_space_type, 'discrete')
        self.assertEqual(generator.config.action_space_bounds, {'n': 4})
        self.assertIsNotNone(generator.config.control_flow_program_ast_json)

        namespace = {'__name__': 'generated_car2_controller_test'}
        exec(compile(generated_code, '<generated-car2-controller>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.assertEqual(env.action_space.n, 4)
        self._assert_car2_control_execution(env)
        env.close()

    def _assert_car2_control_execution(self, env):
        env.current_state.update({'xr': 36.0, 'vr': 0.0, 'xg': 50.0, 'ar': 0.0})
        self.assertFalse(env._execute_control_flow(0)['terminated'])
        self.assertEqual(env.current_state['ar'], -1.0)

        env.current_state.update({'xr': 36.0, 'vr': 0.0, 'ar': 0.0})
        self.assertFalse(env._execute_control_flow(1)['terminated'])
        self.assertEqual(env.current_state['ar'], 0.0)

        env.current_state.update({'xr': 0.0, 'vr': 0.0, 'ar': 0.0})
        self.assertFalse(env._execute_control_flow(2)['terminated'])
        self.assertEqual(env.current_state['ar'], 1.0)

        env.current_state.update({'xr': 0.0, 'vr': 5.0, 'ar': 0.0})
        self.assertFalse(env._execute_control_flow(3)['terminated'])
        self.assertEqual(env.current_state['ar'], 0.0)

        env.current_state.update({'xr': 0.0, 'vr': 0.0, 'xg': 50.0, 'ar': 0.0, 't': 0.0, 'T': 300.0})
        _, _, terminated, _, step_info = env.step(2)
        self.assertFalse(terminated)
        self.assertEqual(env.current_state['ar'], 1.0)

        env.current_state.update({'xr': 0.0, 'vr': 0.0, 'xg': 50.0, 'ar': 0.0, 't': 0.0, 'T': 300.0})
        _, _, terminated, _, step_info = env.step(0)
        self.assertTrue(terminated)
        self.assertEqual(step_info['control_action'], 0)
        self.assertEqual(step_info['termination_reason'], 'control_flow:test_condition_failed')

    def test_car2_invalid_action_modes_and_action_masks(self):
        model_ast = KeYmaeraParser(
            Path('test/input/withBound/car2.txt').read_text(encoding='utf-8')
        ).parse()
        generated_code = GymnasiumEnvironmentGenerator('Car2').generate_environment_code(model_ast)
        namespace = {'__name__': 'generated_car2_modes_test'}
        exec(compile(generated_code, '<generated-car2-modes>', 'exec'), namespace)
        env_class = namespace['KeYmaeraGymEnv']
        outside = {'xr': 0.0, 'vr': 0.0, 'xg': 50.0, 'ar': 0.0, 't': 0.0, 'T': 300.0}
        inside_moving = {'xr': 36.0, 'vr': 1.0, 'xg': 50.0, 'ar': 0.0, 't': 0.0, 'T': 300.0}

        env = env_class()
        env.current_state.update(outside)
        self.assertEqual(env.action_masks().tolist(), [False, False, True, False])
        env.current_state.update({'xr': 35.0, 'vr': 1.0})
        self.assertEqual(env.action_masks().tolist(), [False, False, True, False])
        env.current_state.update(inside_moving)
        self.assertEqual(env.action_masks().tolist(), [True, False, False, False])
        self.assertEqual(env.current_state['xr'], 36.0)
        env.close()
        self._assert_car2_invalid_action_modes(env_class, outside)

    def _assert_car2_invalid_action_modes(self, env_class, outside):
        env = env_class(config_override={'invalid_action_mode': 'penalize'})
        env.current_state.update(outside)
        _, _, terminated, _, info = env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(info['action_repaired'])
        env.close()

        env = env_class(config_override={'invalid_action_mode': 'repair', 'repair_penalty': -5.0})
        env.current_state.update(outside)
        _, reward, terminated, _, info = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(info['action_repaired'])
        self.assertEqual((info['attempted_action'], info['control_action']), (0, 2))
        env.close()

        env = env_class(config_override={'invalid_action_mode': 'repair'})
        env.current_state.update(outside)
        _, unpenalized_reward, _, _, _ = env.step(0)
        self.assertAlmostEqual(reward, unpenalized_reward - 5.0)
        env.close()

        env = env_class(config_override={'invalid_action_mode': 'bogus'})
        env.current_state.update(outside)
        with self.assertRaises(ValueError):
            env.step(0)
        env.close()

    def test_constant_ranges_are_solved_against_bounds_and_fixed_values_are_validated(self):
        model_text = Path('test/input/withBound/car2.txt').read_text(encoding='utf-8')
        range_metadata = {
            'bound=0.2; def="time limit for control decisions"':
                'bound=[0.1:0.5]; def="time limit for control decisions"',
            'bound=1.0; def="minimum braking capability of the robot"':
                'bound=[0.5:5.0]; def="minimum braking capability of the robot"',
            'bound=1.0; def="maximum acceleration"':
                'bound=[1.0:10.0]; def="maximum acceleration"',
            'bound=15.0; def="goal area size"':
                'bound=[1.0:40.0]; def="goal area size"',
            'bound=5.0; def="robot cannot go faster than this"':
                'bound=[5.0:30.0]; def="robot cannot go faster than this"',
        }
        for fixed_metadata, range_annotation in range_metadata.items():
            model_text = model_text.replace(fixed_metadata, range_annotation, 1)

        generator = GymnasiumEnvironmentGenerator('Car2Ranges')
        generated_code = generator.generate_environment_code(KeYmaeraParser(model_text).parse())
        namespace = {'__name__': 'generated_car2_range_constants_test'}
        exec(compile(generated_code, '<generated-car2-range-constants>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        sampled_constants = {
            name: env.current_state[name]
            for name in ('ep', 'b', 'A', 'Vmax', 'GDelta')
        }
        self.assertGreaterEqual(sampled_constants['ep'], 0.1)
        self.assertLessEqual(sampled_constants['ep'], 0.5)
        self.assertGreaterEqual(sampled_constants['b'], 0.5)
        self.assertLessEqual(sampled_constants['b'], 5.0)
        self.assertGreaterEqual(sampled_constants['A'], 0.5)
        self.assertLessEqual(sampled_constants['A'], 5.0)
        self.assertGreaterEqual(sampled_constants['Vmax'], 5.0)
        self.assertLessEqual(sampled_constants['Vmax'], 30.0)
        self.assertGreaterEqual(sampled_constants['GDelta'], 1.0)
        self.assertLessEqual(sampled_constants['GDelta'], 40.0)
        self.assertTrue(env.user_defined_functions['bounds']())
        env.close()
        self._assert_car2_rejects_invalid_fixed_constants()

    def _assert_car2_rejects_invalid_fixed_constants(self):
        invalid_fixed_model = Path('test/input/withBound/car2.txt').read_text(encoding='utf-8').replace(
            'bound=15.0; def="goal area size"',
            'bound=1.0; def="goal area size"',
            1,
        )
        invalid_generator = GymnasiumEnvironmentGenerator('Car2InvalidFixed')
        invalid_code = invalid_generator.generate_environment_code(
            KeYmaeraParser(invalid_fixed_model).parse()
        )
        invalid_namespace = {'__name__': 'generated_car2_invalid_fixed_test'}
        exec(compile(invalid_code, '<generated-car2-invalid-fixed>', 'exec'), invalid_namespace)
        with self.assertRaisesRegex(ValueError, 'Fixed @const values do not satisfy'):
            invalid_namespace['KeYmaeraGymEnv']()

    def test_train_safety_problem_extraction_keeps_modal_goal(self):
        model_text = Path('test/input/withBound/train_safety.kyx').read_text(encoding='utf-8')
        parser = KeYmaeraParser(model_text)
        model_ast = parser.parse()
        generator = GymnasiumEnvironmentGenerator('TrainSafety')
        generated_code = generator.generate_environment_code(model_ast)
        self._assert_train_safety_annotations(model_ast, generator)
        self._assert_train_safety_variable_bounds(generator)
        expected_ranges = self._assert_train_safety_sampling_config(generator)
        self._assert_train_safety_environment(generated_code, expected_ranges)

    def _assert_train_safety_annotations(self, model_ast, generator):
        self.assertNotEqual(generator.config.problem.goal, 'True')
        self.assertIn('safe', generator.config.problem.goal)
        self.assertNotEqual(generator.config.termination_condition_body, 'True')
        definitions = {definition.name: definition for definition in model_ast.entries[0].definitions.defs}
        self.assertEqual(
            definitions['loopInv'].annotations['safety'],
            {
                'shape': '{-0.05*v^2 - 0.05/(0.1 + max(m-z-brakeDist(v,d), 0))}',
                'reward': 0.25,
                'penalty': -100.0,
                'on_failure': 'terminate:status=failure',
            },
        )
        constant_bounds = {
            name: definitions[name].annotations['const']['bound']
            for name in ('ep', 'b', 'A')
        }
        self.assertEqual(
            constant_bounds,
            {'ep': [0.05, 0.2], 'b': [0.8, 1.2], 'A': [0.5, 1.5]},
        )

    def _assert_train_safety_variable_bounds(self, generator):
        variable_bounds = {
            variable.name: (variable.lower_bound, variable.upper_bound)
            for variable in generator.config.variables
        }
        self.assertEqual(
            variable_bounds,
            {
                'vdes': ('0.0', '3.0'),
                'sb': ('0.0', '10.0'),
                'mo': ('8.0', '12.0'),
                't': ('0.0', '0.2'),
                'a': ('-1.5', '1.5'),
                'v': ('0.0', '3.0'),
                'z': ('0.0', '12.0'),
                'm': ('8.0', '12.0'),
                'd': ('0.0', '3.0'),
                'do': ('0.0', '3.0'),
                'em': ('0.0', '1.0'),
            },
        )

    def _assert_train_safety_sampling_config(self, generator):
        expected_sampling_ranges = {
            name: (float(bounds[0]), float(bounds[1]))
            for name, bounds in {
                'vdes': (0, 3),
                'sb': (0, 10),
                'mo': (8, 12),
                't': (0, 0.2),
                'a': (-1.5, 1.5),
                'v': (0, 3),
                'z': (0, 12),
                'm': (8, 12),
                'd': (0, 3),
                'do': (0, 3),
            }.items()
        }
        self.assertEqual(
            {
                name: (float(config['min']), float(config['max']))
                for name, config in generator.config.initial_state_sampling_config.items()
                if 'min' in config and 'max' in config
            },
            expected_sampling_ranges,
        )
        self.assertEqual(
            generator.config.initial_state_sampling_config['em'],
            {'value': '0'},
        )
        self.assertIn('0.05', generator.config.reward_function_body)
        self.assertIn('100.0', generator.config.reward_function_body)
        return expected_sampling_ranges

    def _assert_train_safety_environment(self, generated_code, expected_sampling_ranges):
        namespace = {'__name__': 'generated_train_safety_bounds_test'}
        exec(compile(generated_code, '<generated-train-safety-bounds>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv'](config_override={
            'initial_state_buffer_config': {
                'enabled': True,
                'strategy': 'z3_diverse',
                'capacity': 4,
                'max_populate_attempts': 100,
            },
        })
        self.assertTrue(env.initial_state_buffer)
        for state in env.initial_state_buffer:
            for name, (low, high) in expected_sampling_ranges.items():
                self.assertGreaterEqual(state[name], low - 1e-8, name)
                self.assertLessEqual(state[name], high + 1e-8, name)
            self.assertEqual(state['em'], 0.0)
        self._assert_train_safety_control_choices(env)
        self._assert_train_safety_dynamics(env)
        env.close()

    def _assert_train_safety_control_choices(self, env):
        self.assertEqual(env.action_space.n, 5)
        self.assertEqual(len(env.control_choice_paths), 5)
        for speed, expected_mask, legal_actions, expected_accelerations in (
            (0.5, [True, True, True, False, False], [0, 1, 2], [-0.8, 0.0, 0.5]),
            (2.0, [False, False, False, True, True], [3, 4], [-0.8, 0.0]),
        ):
            env.current_state.update({
                'b': 0.8,
                'A': 0.5,
                'v': speed,
                'vdes': 1.0,
                'a': 0.0,
            })
            self.assertEqual(env.action_masks().tolist(), expected_mask)
            for action, expected_acceleration in zip(
                legal_actions, expected_accelerations
            ):
                env.current_state['a'] = 0.0
                status = env._execute_control_flow(action)
                self.assertFalse(status['terminated'])
                self.assertAlmostEqual(
                    env.current_state['a'], expected_acceleration
                )

    def _assert_train_safety_dynamics(self, env):
        env.time_step = 0.05
        env.current_state.update({
            'ep': 0.05,
            'b': 0.8,
            'a': -0.8,
            'v': 0.02,
            'z': 1.0,
            't': 0.0,
        })
        self.assertFalse(env._run_continuous_dynamics([]))
        self.assertIsNone(env.last_dynamics_failure_reason)
        self.assertAlmostEqual(env.current_state['v'], 0.0, places=10)
        self.assertAlmostEqual(env.current_state['t'], 0.025, places=8)
        self.assertAlmostEqual(env.current_state['z'], 1.00025, places=8)

        env.current_state.update({'a': -0.8, 'v': 0.0, 'z': 1.0})
        self.assertFalse(env._run_continuous_dynamics([]))
        self.assertEqual(env.current_state['v'], 0.0)
        self.assertLess(env.current_state['t'], 1e-7)

        env.current_state.update({'a': 0.0, 'v': 0.0, 'z': 1.0})
        self.assertFalse(env._run_continuous_dynamics([]))
        self.assertEqual(env.current_state['v'], 0.0)
        self.assertAlmostEqual(env.current_state['t'], 0.05, places=8)

    def test_car1_named_control_and_step_programs_are_extracted(self):
        model_text = Path('test/input/withBound/car1.txt').read_text(encoding='utf-8')
        model_ast = KeYmaeraParser(model_text).parse()
        definitions = {
            definition.name: definition
            for definition in model_ast.entries[0].definitions.defs
        }
        self.assertIn('safety', definitions['ensure'].annotations)
        self.assertNotIn('progress', definitions['ensure'].annotations)

        self.assertEqual(
            {name for name in ('obstacleFunc', 'controlFunc', 'stepFunc', 'dwwpdl') if name in definitions},
            {'obstacleFunc', 'controlFunc', 'stepFunc', 'dwwpdl'},
        )
        self.assertIsInstance(definitions['controlFunc'].body.program, Choice)

        generator = GymnasiumEnvironmentGenerator('Car1')
        generated_code = generator.generate_environment_code(model_ast)

        self.assertIsNotNone(generator.config.control_flow_program_ast_json)
        self.assertEqual(generator.config.control_flow_program_ast_json['_type'], 'Choice')
        self.assertIn("x' =", generator.config.problem.program)
        self.assertIn("xo' = vxo", generator.config.problem.program)
        self.assertTrue(generator.config.problem.loop_invariants)
        compile(generated_code, '<generated-car1>', 'exec')

        namespace = {'__name__': 'generated_car1_initial_state_test'}
        exec(compile(generated_code, '<generated-car1-initial-state>', 'exec'), namespace)
        env_class = namespace['KeYmaeraGymEnv']
        self._assert_car1_initial_state_and_actions(env_class)
        self._assert_car1_buffered_states(env_class)

    def _assert_car1_initial_state_and_actions(self, env_class):
        env = env_class()
        _, info = env.reset(seed=7)
        self.assertIsInstance(env.action_space, spaces.Dict)
        self.assertEqual(env.action_space['branch'].n, 5)
        self.assertNotIn('branch_0', env.action_space.spaces)
        self.assertEqual(set(env.action_space['branch_1'].spaces), {'r', 'xc', 'yc'})
        self.assertEqual(set(env.action_space['branch_2'].spaces), {'r', 'xc', 'yc'})
        self.assertEqual(
            set(env.action_space['branch_3'].spaces),
            {'a', 'w', 'r', 'xc', 'yc', 'xo', 'yo'},
        )
        self.assertTrue(env.action_space.contains(env.action_space.sample()))
        self.assertEqual(len(env.control_choice_paths), 5)
        first_path_status = env._execute_control_flow(0)
        self.assertFalse(first_path_status['terminated'])
        env.current_state['x'] = -3.0
        abs_term = FunctionCall('abs', [VarRef('x')])
        abs_expression = env._term_to_python_eval_str_env(abs_term)
        self.assertEqual(env._evaluate_expression(abs_expression, env.current_state), 3.0)
        self.assertTrue(
            env._evaluate_expression(
                env.config['problem']['initial_condition'],
                info['state'],
            )
        )
        env.close()

    def _assert_car1_buffered_states(self, env_class):
        buffered_env = env_class(config_override={
            'initial_state_buffer_config': {
                'enabled': True,
                'strategy': 'z3_diverse',
                'capacity': 4,
                'max_populate_attempts': 20,
            },
        })
        self.assertEqual(len(buffered_env.initial_state_buffer), 4)
        for state in buffered_env.initial_state_buffer:
            self.assertEqual(state['x'], 10.0)
            self.assertEqual(state['y'], 10.0)
            self.assertEqual(state['v'], 0.0)
            self.assertEqual(state['dx'], -1.0)
            self.assertEqual(state['dy'], 0.0)
            self.assertEqual(state['w'], 0.0)
            self.assertEqual(state['r'], 1.0)
            self.assertEqual(state['xc'], 10.0)
            self.assertEqual(state['yc'], 9.0)
        buffered_env.close()

    def test_car1_safe_curve_paths_both_assign_curve_values(self):
        variables = ('a', 'w', 'r', 'xc', 'yc', 'xo', 'yo')
        for fixture in ('main', 'withBound'):
            with self.subTest(fixture=fixture):
                model_text = Path(f'test/input/{fixture}/car1.txt').read_text(encoding='utf-8')
                model = KeYmaeraParser(model_text).parse()
                code = GymnasiumEnvironmentGenerator('Car1SafeCurve').generate_environment_code(model)
                namespace = {'__name__': 'car1_safe_curve_test'}
                exec(compile(code, '<car1-safe-curve>', 'exec'), namespace)
                env = namespace['KeYmaeraGymEnv']()
                self.addCleanup(env.close)
                env._run_continuous_dynamics = lambda action: False
                env.last_dynamics_failure_reason = None
                env.config['reward_function_body'] = '0.0'
                env.config['termination_condition_body'] = 'False'
                self.assertEqual(env.action_space['branch'].n, 5)
                for branch, acceleration in ((3, 0.5), (4, -0.5)):
                    with self.subTest(branch=branch):
                        self._assert_car1_safe_curve_branch(env, branch, acceleration, variables)

    def _assert_car1_safe_curve_branch(self, env, branch, acceleration, variables):
        self.assertEqual(set(env.action_space[f'branch_{branch}'].spaces), set(variables))
        initial_state = {
            'x': 10.0, 'y': 10.0, 'v': 0.0, 'dx': -1.0, 'dy': 0.0,
            'ep': 0.2, 'b': 1.0, 'A': 1.0, 'W': 1.0, 'V': 1.0,
        }
        supplied = dict(zip(
            variables, (acceleration, 0.0, 1.0, 10.0, 9.0, 0.0, 0.0)
        ))
        action = env.action_space.sample()
        action['branch'] = branch
        action[f'branch_{branch}'].update({
            name: np.asarray(value, dtype=np.float32)
            for name, value in supplied.items()
        })
        env.current_state.update(initial_state)
        _, _, terminated, truncated, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(
            {name: env.current_state[name] for name in variables}, supplied,
        )
        env.current_state.update(initial_state)
        action[f'branch_{branch}']['a'] = np.asarray(-acceleration, dtype=np.float32)
        _, _, terminated, _, info = env.step(action)
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_reason'], 'test_condition_failed')

    @unittest.expectedFailure  # The stopped branch has a choice before later commands.
    def test_car1_guarded_safe_curve_exposes_and_validates_inner_choices(self):
        model = KeYmaeraParser(Path('test/input/main/car1.txt').read_text(encoding='utf-8')).parse()
        code = GymnasiumEnvironmentGenerator('Car1Guarded').generate_environment_code(model)
        namespace = {'__name__': 'car1_guarded_safe_curve_test'}
        exec(compile(code, '<car1-guarded-safe-curve>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv'](config_override={'control_choice_mode': 'guarded'})
        self.addCleanup(env.close)
        env._run_continuous_dynamics = lambda _: False
        env.config.update({'reward_function_body': '0.0', 'termination_condition_body': 'False'})
        self.assertEqual(env.action_space['branch'].n, 3)
        self.assertEqual(env.action_space['branch_2']['branch'].n, 2)
        for acceleration, inner in ((0.5, 0), (-0.5, 1), (0.0, 0)):
            with self.subTest(acceleration=acceleration):
                self._assert_car1_guarded_safe_curve(env, acceleration, inner)

    def _assert_car1_guarded_safe_curve(self, env, acceleration, inner):
        env.current_state.update({
            'x': 10.0, 'y': 10.0, 'v': 0.0, 'dx': -1.0, 'dy': 0.0,
            'ep': 0.2, 'b': 1.0, 'A': 1.0, 'W': 1.0, 'V': 1.0,
        })
        action = env.action_space.sample()
        action['branch'] = 2
        action['branch_2']['branch'] = inner
        values = self._car1_guarded_values(action)
        values.update({name: np.asarray(value, dtype=np.float32) for name, value in {
            'a': acceleration, 'w': 0.0, 'r': 1.0, 'xc': 10.0, 'yc': 9.0,
            'xo': 0.0, 'yo': 0.0,
        }.items()})
        state = dict(env.current_state)
        mask = env.action_masks(values, branch_path=(2,))
        self.assertEqual(mask.tolist(), [inner == 0, inner == 1])
        self.assertEqual(env.current_state, state)
        self.assertTrue(env.action_space.contains(action))
        _, _, terminated, _, info = env.step(action)
        self.assertFalse(terminated, info)
        self.assertEqual(env.current_state['a'], acceleration)
        env.current_state.update(state)
        values['xo'] = np.asarray(10.0, dtype=np.float32)
        values['yo'] = np.asarray(10.0, dtype=np.float32)
        self.assertEqual(env.action_masks(values, branch_path=(2,)).tolist(), mask.tolist())
        _, _, terminated, _, info = env.step(action)
        self.assertTrue(terminated)
        self.assertEqual(info['invalid_action_stage'], 'later_test')

    @staticmethod
    def _car1_guarded_values(action):
        branch = action['branch_2']
        if 'values' in branch:
            return branch['values']
        if 'a' in branch:
            return branch
        return action['values']

    def test_train_essential_generates_dynamics_invariant_and_guarded_actions(self):
        model_text = Path('test/input/withBound/train_essential.kyx').read_text(encoding='utf-8')
        generator = GymnasiumEnvironmentGenerator('TrainEssential')
        generated_code = generator.generate_environment_code(KeYmaeraParser(model_text).parse())

        self.assertIn("z' = v", generator.config.problem.program)
        self.assertTrue(generator.config.problem.loop_invariants)
        self.assertIsNotNone(generator.config.control_flow_program_ast_json)
        variable_bounds = {
            variable.name: (variable.lower_bound, variable.upper_bound)
            for variable in generator.config.variables
        }
        self.assertEqual(variable_bounds['v'], ('0.0', '3.0'))
        self.assertEqual(variable_bounds['z'], ('0.0', '5.0'))
        self.assertIn('0.05 * v', generator.config.reward_function_body)
        self.assertIn('100.0', generator.config.reward_function_body)

        namespace = {'__name__': 'generated_train_essential_test'}
        exec(compile(generated_code, '<generated-train-essential>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv'](config_override={
            'constants': [
                {'name': 'ep', 'value': '0.1'},
                {'name': 'b', 'value': '1.0'},
                {'name': 'A', 'value': '1.0'},
                {'name': 'm', 'value': '10.0'},
            ]
        })
        self.assertEqual(env.action_space.n, 2)
        self.assertEqual(set(env.differential_equations), {'z', 'v', 't'})
        self.assertTrue(env.differential_domain_constraint)
        self._assert_train_essential_controls(env)
        env.close()

    def _assert_train_essential_controls(self, env):
        env.current_state.update({'z': 9.995, 'v': 1.0, 'a': 0.0, 't': 0.0})
        brake_status = env._execute_control_flow(0)
        self.assertFalse(brake_status['terminated'])
        self.assertEqual(env.current_state['a'], -1.0)

        env.current_state.update({'z': 9.0, 'v': 0.0, 'a': 0.0, 't': 0.0})
        accelerate_status = env._execute_control_flow(1)
        self.assertFalse(accelerate_status['terminated'])
        self.assertEqual(env.current_state['a'], 1.0)

    def test_fixed_authority_progress_terminates_with_success_reward(self):
        model_text = Path(
            'test/input/withBound/train_essential_fixed_authority.kyx'
        ).read_text(encoding='utf-8')
        generator = GymnasiumEnvironmentGenerator('FixedAuthorityTrain')
        generated_code = generator.generate_environment_code(KeYmaeraParser(model_text).parse())

        self.assertIn('self._reached_impl(m, z, v, d, delta)', generator.config.termination_condition_body)

        namespace = {'__name__': 'generated_fixed_authority_test'}
        exec(compile(generated_code, '<generated-fixed-authority>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv'](config_override={
            'constants': [
                {'name': 'ep', 'value': '0.1'},
                {'name': 'b', 'value': '1.0'},
                {'name': 'A', 'value': '1.0'},
                {'name': 'm', 'value': '10.0'},
                {'name': 'd', 'value': '0.2'},
                {'name': 'delta', 'value': '0.5'},
            ]
        })
        env.current_state.update({'z': 9.0, 'v': 0.5, 'a': 0.0, 't': 0.0})
        invalid_branch = env._execute_control_flow(0)
        self.assertTrue(invalid_branch['terminated'])
        self.assertEqual(invalid_branch['info'], 'test_condition_failed')
        self._assert_fixed_authority_reward_and_termination(env)
        self._assert_fixed_authority_reaches_goal(env)
        env.close()

    def _assert_fixed_authority_reward_and_termination(self, env):
        env.current_state.update({'z': 9.6, 'v': 0.1, 'a': 0.0, 't': 0.0})

        self.assertTrue(env._evaluate_expression(
            env.config['termination_condition_body'], env.current_state
        ))
        self.assertGreater(
            env._evaluate_expression(env.config['reward_function_body'], env.current_state),
            100.0,
        )

        env.current_state.update({'z': 9.0, 'v': 0.5})
        self.assertFalse(env._evaluate_expression(
            env.config['termination_condition_body'], env.current_state
        ))
        self.assertGreater(
            env._evaluate_expression(env.config['reward_function_body'], env.current_state),
            -100.0,
        )

    def _assert_fixed_authority_reaches_goal(self, env):
        env.reset(seed=3)
        terminated = truncated = False
        for _ in range(200):
            state = env.current_state
            braking_threshold = env.user_defined_functions['SB'](state['v'])
            action = 0 if state['m'] - state['z'] <= braking_threshold else 1
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        final_state = info['state']
        self.assertTrue(env.user_defined_functions['reached'](
            final_state['m'],
            final_state['z'],
            final_state['v'],
            final_state['d'],
            final_state['delta'],
        ))

    def test_generator_simulates_quantified_cruise_control_modal_program(self):
        model_path = (
            Path(__file__).resolve().parents[2]
            / "test"
            / "input"
            / "withBound"
            / "CruiseControlStability.txt"
        )
        model_ast = KeYmaeraParser(
            model_path.read_text(encoding="utf-8")
        ).parse()
        generator = GymnasiumEnvironmentGenerator("CruiseControlSimulation")
        generated_code = generator.generate_environment_code(model_ast)

        self.assertTrue(generator.config.simulation_mode)
        self.assertIn("nearZeroSpeed", generator.config.reward_function_body)
        self.assertEqual(generator.config.termination_condition_body, "False")
        self.assertEqual(
            generator.config.verification_formula_ast_json["_type"], "Quantifier"
        )
        self.assertIsNotNone(generator.config.simulation_initialization_ast_json)
        self.assertIsNotNone(generator.config.simulation_step_ast_json)

        namespace = {"__name__": "generated_cruise_control_simulation_test"}
        exec(
            compile(generated_code, "<generated-cruise-control-simulation>", "exec"),
            namespace,
        )
        env = namespace["KeYmaeraGymEnv"]()
        try:
            initial_observation, initial_info = env.reset(seed=7)
            self.assertEqual(env.action_space.n, len(env.control_choice_paths))
            self.assertEqual(env.action_space.n, 17)
            self.assertEqual(initial_info["state"]["mode"], 3.0)
            self.assertEqual(initial_info["simulation_elapsed_time"], 0.0)
            self._assert_cruise_simulation_steps(env, initial_observation, initial_info)
            self._assert_cruise_mode_transitions(env, initial_observation)
        finally:
            env.close()

    def _assert_cruise_simulation_steps(self, env, initial_observation, initial_info):
        initial_position = initial_info["state"]["x"]
        for _ in range(5):
            action_mask = env.action_masks()
            legal_actions = np.flatnonzero(action_mask)
            self.assertGreater(len(legal_actions), 0)
            action = int(legal_actions[0])
            observation, reward, terminated, truncated, info = env.step(action)
            self.assertEqual(info["control_action"], action)
            speed = abs(info["state"]["v"])
            self.assertAlmostEqual(reward, -speed + (10.0 if speed <= 1.0 else 0.0))
            self.assertFalse(terminated)
            self.assertFalse(truncated)
        self.assertNotEqual(info["state"]["x"], initial_position)
        self.assertGreater(info["simulation_elapsed_time"], 0.0)
        self.assertEqual(len(observation), len(initial_observation))

    def _assert_cruise_mode_transitions(self, env, initial_observation):
        env.current_state.update({"mode": 4.0, "v": 11.436, "t": 0.0, "x": 0.0})
        observation, _, terminated, truncated, info = env.step(8)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(info["simulation_elapsed_time"], 0.06)
        self.assertAlmostEqual(info["state"]["t"], 0.005)
        self.assertAlmostEqual(info["state"]["v"], 11.423975, places=6)
        self.assertEqual(len(observation), len(initial_observation))
        env.reset(seed=5)
        env.current_state.update({"mode": 1.0, "v": 39.99, "t": 2.49, "x": 0.0})
        for _ in range(8):
            legal_actions = np.flatnonzero(env.action_masks())
            self.assertGreater(len(legal_actions), 0)
            _, _, terminated, _, info = env.step(int(legal_actions[0]))
            self.assertFalse(terminated)
            if info["state"]["mode"] == 2.0:
                break
        self.assertEqual(info["state"]["mode"], 2.0)
        self.assertAlmostEqual(info["state"]["t"], 2.5)

    def test_cruise_control_annotations_drive_simulation_reward_and_safety(self):
        model_path = (
            Path(__file__).resolve().parents[2]
            / "test"
            / "input"
            / "withBound"
            / "CruiseControlStability.txt"
        )
        model_ast = KeYmaeraParser(
            model_path.read_text(encoding="utf-8")
        ).parse()
        self._assert_cruise_model_annotations(model_ast)
        generator = GymnasiumEnvironmentGenerator("CruiseControlAnnotated")
        generated_code = generator.generate_environment_code(model_ast)
        self.assertEqual(len(generator.config.simulation_reward_terms), 2)
        self.assertIn("abs(v)", generator.config.simulation_reward_terms[1])
        velocity_config = next(
            variable for variable in generator.config.variables if variable.name == "v"
        )
        self.assertEqual(
            (velocity_config.lower_bound, velocity_config.upper_bound),
            ("-20.0", "40.0"),
        )
        self.assertEqual(
            generator._parse_annotation_action("truncate:failure"),
            ("truncate", "failure"),
        )

        namespace = {"__name__": "generated_cruise_control_annotation_test"}
        exec(
            compile(generated_code, "<generated-cruise-control-annotations>", "exec"),
            namespace,
        )
        env = namespace["KeYmaeraGymEnv"]()
        try:
            self._assert_cruise_annotation_outcomes(env)
        finally:
            env.close()

    def _assert_cruise_model_annotations(self, model_ast):
        definitions = {
            definition.name: definition
            for definition in model_ast.entries[0].definitions.defs
        }
        self.assertEqual(
            definitions["cruiseSafe"].annotations["safety"]["on_failure"],
            "truncate:status=failure",
        )
        self.assertEqual(
            definitions["nearZeroSpeed"].annotations["progress"]["shape"],
            "{-abs(v)}",
        )

    def _assert_cruise_annotation_outcomes(self, env):
        env.reset(seed=11)
        env.current_state.update({"x": 0.0, "t": 0.0, "v": 0.5, "mode": 3.0})
        legal_actions = np.flatnonzero(env.action_masks())
        self.assertGreater(len(legal_actions), 0)
        _, reward, terminated, truncated, info = env.step(int(legal_actions[0]))
        self.assertAlmostEqual(reward, 10.0 - abs(info["state"]["v"]))
        self.assertFalse(terminated)
        self.assertFalse(truncated)

        env.current_state.update({"x": 501.0, "t": 0.0, "v": 0.5, "mode": 3.0})
        legal_actions = np.flatnonzero(env.action_masks())
        self.assertGreater(len(legal_actions), 0)
        _, reward, terminated, truncated, info = env.step(int(legal_actions[0]))
        self.assertAlmostEqual(reward, -90.5)
        self.assertTrue(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["status"], "failure")
        self.assertEqual(info["termination_reason"], "annotation:safety_failure")
