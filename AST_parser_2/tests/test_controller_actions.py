import unittest

import numpy as np

from ast_config import NondetAssignment, VarRef
from generator_core import GymnasiumEnvironmentGenerator
from keymaera_parser import KeYmaeraParser


class TestControllerActions(unittest.TestCase):
    _CONTROLLER_HANDLERS_MODEL = '''
        Theorem "controller handlers"
        Definitions
            HP controlFunc ::= {
                {x := *; ?x > 0; y := x;}
                ++ {y := -1;}
            };
        End.
        ProgramVariables
            Real x;
            Real y;
        End.
        Problem
            x = 0 & y = 0 -> [{x' = 0 & x >= -100}] true
        End.
        '''

    def test_controller_choices_respect_handlers_and_stop_on_failed_test(self):
        model_text = self._CONTROLLER_HANDLERS_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('ControllerHandlers').generate_environment_code(model)
        namespace = {'__name__': 'controller_handlers_test'}
        exec(compile(code, '<controller-handlers>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.current_state.update({'x': 0.0, 'y': 0.0})
        env._nondeterministic_assignment_handler = lambda name: 3.0
        env._assignment_handler = lambda name, value: value + 1
        self.assertFalse(env._execute_control_flow(0)['terminated'])
        self.assertEqual(env.current_state['x'], 3.0)
        self.assertEqual(env.current_state['y'], 4.0)

        env.current_state['y'] = 0.0
        env._controller_test_handler = lambda condition: False
        status = env._execute_control_flow(0)
        self.assertTrue(status['terminated'])
        self.assertEqual(status['reward_delta'], -100.0)
        self.assertEqual(status['info'], 'test_condition_failed')
        self.assertEqual(env.current_state['y'], 0.0)

        self.assertFalse(env._execute_control_flow(1)['terminated'])
        self.assertEqual(env.current_state['y'], 0.0)

        invalid_path = env._execute_controller_node(env.control_flow_program_ast)
        self.assertEqual(invalid_path['info'], 'invalid_control_choice_path')
        self.assertEqual(invalid_path['reward_delta'], -100.0)

        del env._nondeterministic_assignment_handler
        defaulted = env._execute_controller_node(NondetAssignment(VarRef('x')))
        self.assertEqual(defaulted['info'], 'nondet_assignment_defaulted')
        self.assertEqual(env.current_state['x'], 0.0)

    _CONTROLLER_DICT_ACTION_MODEL = '''
        Theorem "controller dict action"
        Definitions
            HP controlFunc ::= {
                { a := *; ?a >= 0 & a <= 1; }
                ++
                { a := 0; }
            };
        End.
        ProgramVariables
            // @var: bound=[-1:1]
            Real a;
            Real x;
        End.
        Problem
            a = 0 & x = 0 -> [{x' = 0}] true
        End.
        '''

    def test_controller_dict_action_uses_continuous_value_for_selected_branch(self):
        model_text = self._CONTROLLER_DICT_ACTION_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('ControllerDictAction').generate_environment_code(model)
        namespace = {'__name__': 'controller_dict_action_test'}
        exec(compile(code, '<controller-dict-action>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.config['reward_function_body'] = '0.0'
        env.config['termination_condition_body'] = 'False'
        env._run_continuous_dynamics = lambda action: False
        env.last_dynamics_failure_reason = None

        self.assertEqual(env.action_space.__class__.__name__, 'Dict')
        self.assertEqual(env.action_space['branch'].n, 2)
        self.assertEqual(float(env.action_space['branch_0']['a'].low), -1.0)
        self.assertEqual(float(env.action_space['branch_0']['a'].high), 1.0)
        self.assertNotIn('branch_1', env.action_space.spaces)

        action = {
            'branch': 0,
            'branch_0': {'a': np.asarray(0.75, dtype=np.float32)},
        }
        _, _, terminated, truncated, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(env.current_state['a'], 0.75)
        self._assert_invalid_and_unselected_continuous_values(env)

    def _assert_invalid_and_unselected_continuous_values(self, env):
        env.current_state['a'] = 0.0
        env.config['invalid_action_penalty'] = -7.0
        invalid_action = {
            'branch': 0,
            'branch_0': {'a': np.asarray(-0.5, dtype=np.float32)},
        }
        _, reward, terminated, truncated, info = env.step(invalid_action)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, -7.0)
        self.assertEqual(env.current_state['a'], 0.0)
        self.assertEqual(info['control_flow_info'], 'test_condition_failed')
        self.assertEqual(info['attempted_action'], invalid_action)
        self.assertEqual(info['selected_branch'], 0)
        self.assertFalse(info['action_repaired'])

        env.current_state['a'] = 0.5
        _, _, terminated, _, _ = env.step({
            'branch': 1,
            'branch_0': {'a': np.asarray(-0.5, dtype=np.float32)},
        })
        self.assertFalse(terminated)
        self.assertEqual(env.current_state['a'], 0.0)

    _BRANCH_SPECIFIC_ACTIONS_MODEL = '''
        Theorem "branch-specific actions"
        Definitions
            HP controlFunc ::= {
                common := *;
                { { a := *; ?a >= 0; } ++ { b := *; } };
                { { c := *; } ++ { d := *; } };
            };
        End.
        ProgramVariables
            // @var: bound=[-1:1]
            Real common;
            // @var: bound=[-1:1]
            Real a;
            // @var: bound=[-1:1]
            Real b;
            // @var: bound=[-1:1]
            Real c;
            // @var: bound=[-1:1]
            Real d;
        End.
        Problem
            common = 0 & a = 0 & b = 0 & c = 0 & d = 0 -> [{common' = 0}] true
        End.
        '''

    def test_controller_dict_action_uses_only_selected_path_payload(self):
        model_text = self._BRANCH_SPECIFIC_ACTIONS_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('BranchActions').generate_environment_code(model)
        namespace = {'__name__': 'branch_actions_test'}
        exec(compile(code, '<branch-actions>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.config['reward_function_body'] = '0.0'
        env.config['termination_condition_body'] = 'False'
        env._run_continuous_dynamics = lambda action: False
        env.last_dynamics_failure_reason = None

        self.assertEqual(env.action_space['branch'].n, 4)
        self.assertEqual(set(env.action_space['branch_0'].spaces), {'common', 'a', 'c'})
        self.assertEqual(set(env.action_space['branch_1'].spaces), {'common', 'a', 'd'})
        self.assertEqual(set(env.action_space['branch_2'].spaces), {'common', 'b', 'c'})
        self.assertEqual(set(env.action_space['branch_3'].spaces), {'common', 'b', 'd'})

        def scalar(value):
            return np.asarray(value, dtype=np.float32)

        action = {
            'branch': 3,
            'branch_0': {'common': scalar(-0.5), 'a': scalar(-0.5), 'c': scalar(-0.5)},
            'branch_1': {'common': scalar(-0.5), 'a': scalar(-0.5), 'd': scalar(-0.5)},
            'branch_2': {'common': scalar(-0.5), 'b': scalar(-0.5), 'c': scalar(-0.5)},
            'branch_3': {'common': scalar(0.25), 'b': scalar(0.5), 'd': scalar(0.75)},
        }
        self.assertTrue(env.action_space.contains(action))
        self._assert_missing_payloads_are_rejected(env, action, scalar)
        env.current_state.update({name: 0.0 for name in ('common', 'a', 'b', 'c', 'd')})
        _, _, terminated, truncated, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(
            {name: env.current_state[name] for name in ('common', 'a', 'b', 'c', 'd')},
            {'common': 0.25, 'a': 0.0, 'b': 0.5, 'c': 0.0, 'd': 0.75},
        )
        self._assert_other_branch_payloads(env, action, scalar)

    def _assert_missing_payloads_are_rejected(self, env, action, scalar):
        missing_payload = dict(action)
        del missing_payload['branch_2']
        with self.assertRaisesRegex(ValueError, 'exactly the generated action-space keys'):
            env.step(missing_payload)
        missing_value = dict(action, branch_2={'common': scalar(0.0)})
        with self.assertRaisesRegex(ValueError, 'missing or unexpected continuous-value keys'):
            env.step(missing_value)

    def _assert_other_branch_payloads(self, env, action, scalar):
        for branch, expected in (
            (0, {'common': 0.25, 'a': 0.5, 'b': 0.0, 'c': 0.75, 'd': 0.0}),
            (1, {'common': 0.25, 'a': 0.5, 'b': 0.0, 'c': 0.0, 'd': 0.75}),
            (2, {'common': 0.25, 'a': 0.0, 'b': 0.5, 'c': 0.75, 'd': 0.0}),
        ):
            with self.subTest(branch=branch):
                env.current_state.update({name: 0.0 for name in ('common', 'a', 'b', 'c', 'd')})
                action['branch'] = branch
                payload = action[f'branch_{branch}']
                payload['common'] = scalar(0.25)
                for name in set(payload) - {'common'}:
                    payload[name] = scalar(0.75 if name in ('c', 'd') else 0.5)
                _, _, terminated, _, _ = env.step(action)
                self.assertFalse(terminated)
                self.assertEqual(
                    {name: env.current_state[name] for name in expected}, expected
                )

        action['branch'] = 3
        action['branch_0']['a'] = scalar(2.0)
        _, reward, terminated, truncated, info = env.step(action)
        self.assertEqual((reward, terminated, truncated), (-100.0, True, False))
        self.assertEqual(info['invalid_action_reason'], 'action_value_outside_space')

    def test_controller_single_unbounded_action_path(self):
        model_text = '''
        Theorem "single action"
        Definitions
            HP controlFunc ::= { a := *; };
        End.
        ProgramVariables
            Real a;
        End.
        Problem
            a = 0 -> [{a' = 0}] true
        End.
        '''
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('SingleAction').generate_environment_code(model)
        namespace = {'__name__': 'single_action_test'}
        exec(compile(code, '<single-action>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.config['reward_function_body'] = '0.0'
        env.config['termination_condition_body'] = 'False'
        env._run_continuous_dynamics = lambda action: False
        env.last_dynamics_failure_reason = None

        value_space = env.action_space['branch_0']['a']
        self.assertTrue(np.isneginf(value_space.low))
        self.assertTrue(np.isposinf(value_space.high))
        action = {'branch': 0, 'branch_0': {'a': np.asarray(3.0, dtype=np.float32)}}
        self.assertTrue(env.action_space.contains(action))
        _, _, terminated, truncated, _ = env.step(action)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(env.current_state['a'], 3.0)
