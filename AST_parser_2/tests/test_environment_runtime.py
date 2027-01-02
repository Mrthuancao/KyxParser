import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import sympy

from ast_config import (
    ASTNode, Assignment, BooleanLiteral, Choice, Comparison, Literal, ODE,
    ODEEquation, Sequence, Test, VarRef,
)
from generator_core import GymnasiumEnvironmentGenerator
from keymaera_parser import KeYmaeraParser


class TestEnvironmentRuntime(unittest.TestCase):
    _RESET_STATE_MODEL = '''
        Theorem "reset state"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real x;
            Real y;
        End.
        Problem
            x = 0 & y = 0 -> [{x' = 0}] true
        End.
        '''

    def test_reset_handles_generated_buffered_and_fallback_states(self):
        model_text = self._RESET_STATE_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('ResetStates').generate_environment_code(model)
        namespace = {'__name__': 'reset_states_test'}
        exec(compile(code, '<reset-states>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv'](config_override={
            'initial_state_buffer_config': {
                'enabled': True,
                'populate_on_init': False,
                'capacity': 3,
            },
        })
        self.addCleanup(env.close)
        env._generate_valid_initial_state = MagicMock(return_value={
            'x': 2.0, 'y': 3.0, 't': 0.0, 'T': 8.0,
        })
        env.current_step_count = 5
        env.simulation_elapsed_time = 3.0
        env.time_step = 9.0
        observation, info = env.reset(seed=17)
        self.assertEqual((env.current_step_count, env.simulation_elapsed_time), (0, 0.0))
        self.assertEqual(env.time_step, 0.1)
        self.assertEqual(env.global_time_remaining, 8.0)
        self.assertEqual(info['state']['x'], 2.0)
        np.testing.assert_array_equal(observation, env._get_observation())
        self.assertEqual(len(env.initial_state_buffer), 1)

        env.current_state['x'] = 99.0
        env.initial_state_buffer[0]['ep'] = 0.3
        env.config['constants'] = [{'name': 'ep', 'value': '0.5'}]
        _, info = env.reset(seed=17)
        self.assertEqual(info['state']['x'], 2.0)
        self.assertEqual(env.time_step, 0.3)
        self.assertEqual(env.global_time_remaining, 8.0)
        self.assertEqual(len(env.initial_state_buffer), 0)
        env._generate_valid_initial_state.assert_called_once_with()
        self._assert_fallback_reset(env)

    def _assert_fallback_reset(self, env):
        env.config['constants'].append({'name': 'x', 'value': '7.0'})
        env._generate_valid_initial_state.side_effect = RuntimeError('sampling failed')
        output = StringIO()
        with redirect_stdout(output):
            _, info = env.reset(seed=17)
        self.assertIn('sampling failed', output.getvalue())
        self.assertEqual((info['state']['x'], info['state']['y']), (7.0, 0.0))
        self.assertEqual((info['state']['t'], info['state']['T']), (0.0, 10.0))
        self.assertEqual(env.time_step, 0.5)
        self.assertEqual(env.global_time_remaining, 10.0)
        self.assertEqual(len(env.initial_state_buffer), 0)

    _Z3_BUFFER_RETRIES_MODEL = '''
        Theorem "Z3 buffer retries"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real x;
        End.
        Problem
            x = 0 -> [{x' = 0}] true
        End.
        '''

    def test_z3_initial_state_buffer_retries_unknown_and_stops_on_unsat(self):
        model_text = self._Z3_BUFFER_RETRIES_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('Z3BufferRetries').generate_environment_code(model)
        namespace = {'__name__': 'z3_buffer_retries_test'}
        exec(compile(code, '<z3-buffer-retries>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv'](config_override={
            'initial_state_buffer_config': {
                'enabled': False,
                'strategy': 'z3_diverse',
                'capacity': 2,
                'max_populate_attempts': 5,
            },
        })
        self.addCleanup(env.close)
        env.config['constants'] = [{'name': 'ep', 'value': '0.1'}]
        env.current_state['preserved'] = 7.0
        z3 = namespace['z3']
        optimizer = MagicMock()
        optimizer.check.side_effect = [z3.unknown, z3.sat, z3.unsat]
        optimizer.model.return_value.evaluate.return_value = z3.RealVal('2')
        stdout, stderr = StringIO(), StringIO()
        with patch.object(z3, 'Optimize', return_value=optimizer):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                env._populate_initial_state_buffer_diverse_z3()

        self.assertEqual(len(env.initial_state_buffer), 1)
        state = env.initial_state_buffer[0]
        self.assertEqual((state['x'], state['t'], state['T']), (2.0, 0.0, 10.0))
        self.assertEqual((state['ep'], state['preserved']), (0.1, 7.0))
        self.assertEqual(optimizer.push.call_count, 3)
        self.assertEqual(optimizer.pop.call_count, 3)
        self.assertIn('Z3 UNKNOWN', stdout.getvalue())
        self.assertIn('Z3 UNSAT', stdout.getvalue())
        self.assertIn('filled to 1/2 after 3 attempts', stdout.getvalue())
        self.assertIn('1/2 states | attempts 3/5', stderr.getvalue())
        self._assert_invalid_initial_condition_leaves_buffer_empty(env)

    def _assert_invalid_initial_condition_leaves_buffer_empty(self, env):
        env.initial_state_buffer.clear()
        env.config['problem']['initial_condition'] = 'x +'
        output = StringIO()
        with redirect_stdout(output):
            env._populate_initial_state_buffer_diverse_z3()
        self.assertIn('CRITICAL ERROR: Failed to convert initial condition to Z3', output.getvalue())
        self.assertEqual(len(env.initial_state_buffer), 0)

    _Z3_EXPRESSIONS_MODEL = '''
        Theorem "Z3 expressions"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real x;
        End.
        Problem
            x = 0 -> [{x' = 0}] true
        End.
        '''

    def test_expr_to_z3_translates_functions_and_reports_unsupported_expressions(self):
        model_text = self._Z3_EXPRESSIONS_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('Z3Expressions').generate_environment_code(model)
        namespace = {'__name__': 'z3_expression_test'}
        exec(compile(code, '<z3-expressions>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.config['function_definitions'] = [
            {'name': 'shift', 'args': ['a'], 'body': 'a + offset'},
            {'name': 'positive', 'args': ['v'], 'body': 'self._shift_impl(v) > limit'},
            {'name': 'two', 'args': [], 'body': '2'},
            {'name': 'outer', 'args': ['a'], 'body': 'a + shift(a)'},
        ]
        z3 = namespace['z3']
        x = z3.Real('x')
        symbols = {'x': x}
        constants = {'offset': 2, 'limit': 5}
        cases = (
            ('', z3.BoolVal(True)),
            (
                '0 <= self._shift_impl(x) < limit and not (positive(-x) or x == 3)',
                z3.And(0 <= x + 2, x + 2 < 5, z3.Not(z3.Or(-x + 2 > 5, x == 3))),
            ),
            (
                'min(x, limit) + self._max_impl(x, offset) == pow(x, 2)',
                z3.If(x <= 5, x, 5) + z3.If(x >= 2, x, 2) == x ** 2,
            ),
            ('self._two_impl() == two() and self.offset == offset', z3.BoolVal(True)),
            ('outer(x) == 2 * x + 2 and self._x_impl() == x', z3.BoolVal(True)),
            ('min(x, 5, 7) == self._max_impl(x, 5, 7)', z3.BoolVal(True)),
            ('unknown(x) or missing() > 0', z3.Or(z3.Bool('unknown'), z3.Real('missing') > 0)),
        )
        for expression, expected in cases:
            with self.subTest(expression=expression):
                actual = env._expr_to_z3(expression, symbols, constants)
                solver = z3.Solver()
                solver.add(z3.Xor(actual, expected))
                self.assertEqual(solver.check(), z3.unsat)
        self._assert_unsupported_z3_expressions(env, symbols, constants)

    def _assert_unsupported_z3_expressions(self, env, symbols, constants):
        for expression, detail in (
            ('x // 2', 'Unsupported binary operator'),
            ('x is 1', 'Unsupported comparison operator'),
            ('x.real', 'Unsupported attribute access'),
            ('self._unknown_impl(x)', 'Unsupported method call'),
            ('x +', 'invalid syntax'),
        ):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(ValueError, detail):
                    env._expr_to_z3(expression, symbols, constants)

    _CONTINUOUS_DYNAMICS_MODEL = '''
        Theorem "continuous dynamics"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real ar;
            Real x;
            Real t;
        End.
        Problem
            ar = 0 & x = 0 & t = 0 -> [{x' = ar, t' = 1 & x <= 1}] true
        End.
        '''

    def test_continuous_dynamics_domain_and_solver_failures(self):
        model_text = self._CONTINUOUS_DYNAMICS_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('ContinuousDynamics').generate_environment_code(model)
        namespace = {'__name__': 'continuous_dynamics_test'}
        exec(compile(code, '<continuous-dynamics>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.current_state.update({'x': 0.0, 't': 0.0, 'ar': 0.0})
        env.time_step = 2.0
        self.assertFalse(env._run_continuous_dynamics([1.0]))
        self.assertAlmostEqual(env.current_state['x'], 1.0)
        self.assertAlmostEqual(env.current_state['t'], 1.0)

        env.current_state['x'] = 2.0
        self.assertTrue(env._run_continuous_dynamics([1.0]))
        self.assertEqual(env.last_dynamics_failure_reason, 'ode_domain_violation')

        env.current_state['x'] = 0.0
        env.time_step = 0.5
        env.differential_domain_constraint = None
        self.assertFalse(env._run_continuous_dynamics([1.0]))
        self.assertAlmostEqual(env.current_state['x'], 0.5)
        self.assertAlmostEqual(env.current_state['t'], 0.5)

        env.current_state['x'] = 0.0
        env.differential_domain_constraint = 'sympy.Or(sympy.Le(x, -1), sympy.Ge(x, 0))'
        self.assertTrue(env._run_continuous_dynamics([-1.0]))
        self.assertEqual(env.last_dynamics_failure_reason, 'ode_domain_violation')

        env.current_state['x'] = 0.0
        env.differential_domain_constraint = 'x <= 1'
        namespace['solve_ivp'] = lambda *args, **kwargs: SimpleNamespace(
            status=-1, message='test solver failure'
        )
        self.assertTrue(env._run_continuous_dynamics([1.0]))
        self.assertEqual(env.last_dynamics_failure_reason, 'ode_solver_failure')

    def test_ode_system_uses_solver_state_and_time_without_mutating_current_state(self):
        model_text = '''
        Theorem "ODE derivatives"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real ar;
            Real x;
            Real t;
        End.
        Problem
            ar = 0 & x = 0 & t = 0 -> [{x' = ar, t' = 1}] true
        End.
        '''
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('OdeDerivatives').generate_environment_code(model)
        namespace = {'__name__': 'ode_derivatives_test'}
        exec(compile(code, '<ode-derivatives>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.current_state.update({'x': 10.0, 't': 9.0, 'ar': 4.0})
        env.differential_variables = ['x', 't']
        x, t, ar = (env.sympy_symbols[name] for name in ('x', 't', 'ar'))
        env.user_defined_functions['double'] = lambda value: value * 2
        env.differential_equations = {
            'x': x + t + ar + sympy.Function('double')(x),
            't': sympy.Integer(1),
        }
        state_before = dict(env.current_state)
        self.assertEqual(env._get_ode_system(0.25, [2.0, 3.0]), [10.25, 1.0])
        self.assertEqual(env.current_state, state_before)

    _MODAL_STEP_MODEL = '''
        Theorem "modal step"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real ar;
            Real x;
        End.
        Problem
            ar = 0 & x = 0 -> [{x' = ar}] true
        End.
        '''

    def test_modal_step_restores_failed_program_and_applies_annotations(self):
        model_text = self._MODAL_STEP_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('ModalStep').generate_environment_code(model)
        namespace = {'__name__': 'modal_step_test'}
        exec(compile(code, '<modal-step>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv'](config_override={
            'action_space_type': 'discrete',
            'action_space_bounds': {'n': 1},
        })
        self.addCleanup(env.close)
        env.current_state['x'] = 1.0
        env.config['simulation_reward_terms'] = ['x']
        env.simulation_step_ast = Sequence([
            Assignment(VarRef('x'), Literal(5)),
            Test(BooleanLiteral(False)),
        ])
        _, reward, terminated, truncated, info = env._step_modal_simulation(0)
        self.assertEqual(reward, 1.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info['termination_reason'], 'no_enabled_hybrid_program_execution')
        self.assertEqual(env.current_state['x'], 1.0)

        env.simulation_step_ast = Sequence([
            Assignment(VarRef('x'), Literal(5)),
            VarRef('unexpanded'),
        ])
        with self.assertRaisesRegex(ValueError, 'Unexpanded hybrid-program reference'):
            env._step_modal_simulation(0)
        self.assertEqual(env.current_state['x'], 1.0)
        self._assert_modal_annotations(env)
        self._assert_modal_control_failure(env)

    def _assert_modal_annotations(self, env):
        env.simulation_step_ast = Assignment(VarRef('x'), Literal(2))
        env.config['simulation_predicate_rules'] = [
            {
                'predicate': 'x == 2', 'kind': 'progress',
                'on_success': 'terminate', 'on_failure': 'continue',
                'success_status': 'success', 'failure_status': 'none',
            },
            {
                'predicate': 'False', 'kind': 'safety',
                'on_success': 'continue', 'on_failure': 'truncate',
                'success_status': 'none', 'failure_status': 'none',
            },
        ]
        _, reward, terminated, truncated, info = env._step_modal_simulation(0)
        self.assertEqual(reward, 2.0)
        self.assertTrue(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['status'], 'success')
        self.assertEqual(info['termination_reason'], 'annotation:safety_failure')

    def _assert_modal_control_failure(self, env):
        def fail_control(_action):
            env.current_state['x'] = 7.0
            return {'terminated': True, 'reward_delta': -100.0, 'info': 'test_condition_failed'}

        env.current_state['x'] = 1.0
        env.config['simulation_predicate_rules'] = []
        env.control_flow_program_ast = Test(BooleanLiteral(False))
        env._execute_control_flow = fail_control
        _, reward, terminated, truncated, info = env._step_modal_simulation(0)
        self.assertEqual(reward, -99.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info['control_flow_info'], 'test_condition_failed')
        self.assertEqual(info['control_action'], 0)
        self.assertEqual(env.current_state['x'], 1.0)

    _SIMULATION_CHOICES_MODEL = '''
        Theorem "simulation choices"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real ar;
            Real x;
            Real y;
        End.
        Problem
            ar = 0 & x = 0 & y = 0 -> [{x' = ar}] true
        End.
        '''

    def test_simulation_choices_probe_branches_without_leaking_state(self):
        model_text = self._SIMULATION_CHOICES_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('SimulationChoices').generate_environment_code(model)
        namespace = {'__name__': 'simulation_choices_test'}
        exec(compile(code, '<simulation-choices>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.current_state.update({'x': 0.0, 'y': 0.0})

        rejected = Sequence([
            Assignment(VarRef('x'), Literal(10)),
            Test(BooleanLiteral(False)),
        ])
        accepted = Sequence([
            Test(Comparison('=', VarRef('x'), Literal(0))),
            Assignment(VarRef('y'), Literal(5)),
        ])
        choice = Choice(rejected, Choice(rejected, accepted))
        self.assertTrue(env._execute_simulation_program(choice))
        self.assertEqual(env.current_state['x'], 0.0)
        self.assertEqual(env.current_state['y'], 5.0)

        self.assertFalse(env._execute_simulation_program(Choice(rejected, rejected)))
        self.assertEqual(env.current_state['x'], 0.0)

        invalid = Sequence([Assignment(VarRef('x'), Literal(10)), VarRef('unexpanded')])
        with self.assertRaisesRegex(ValueError, 'Unexpanded hybrid-program reference'):
            env._execute_simulation_program(Choice(invalid, accepted))
        self.assertEqual(env.current_state['x'], 0.0)

    _ODE_BOUNDARIES_MODEL = '''
        Theorem "ODE boundaries"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real ar;
            Real x;
        End.
        Problem
            ar = 0 & x = 0 -> [{x' = ar}] true
        End.
        '''

    def test_modal_ode_stops_at_domain_and_rejects_invalid_initial_state(self):
        model_text = self._ODE_BOUNDARIES_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('OdeBoundaries').generate_environment_code(model)
        namespace = {'__name__': 'ode_boundaries_test'}
        exec(compile(code, '<ode-boundaries>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        domain = Comparison('<=', VarRef('x'), Literal(1))
        ode = ODE([ODEEquation(VarRef('x'), Literal(1))], domain)
        env.time_step = 2.0
        env.current_state['x'] = 0.0
        self.assertTrue(env._integrate_simulation_ode(ode))
        self.assertAlmostEqual(env.current_state['x'], 1.0)
        self.assertAlmostEqual(env.simulation_elapsed_time, 1.0)

        env.current_state['x'] = 2.0
        self.assertFalse(env._integrate_simulation_ode(ode))
        self.assertEqual(env.current_state['x'], 2.0)
        self.assertAlmostEqual(env.simulation_elapsed_time, 1.0)

        env.current_state['x'] = 1.0 - 1e-10
        env.time_step = 0.5
        inward = ODE([ODEEquation(VarRef('x'), Literal(-1))], domain)
        self.assertTrue(env._integrate_simulation_ode(inward))
        self.assertAlmostEqual(env.current_state['x'], 0.5)
        self.assertAlmostEqual(env.simulation_elapsed_time, 1.5)

        env.current_state['x'] = 0.0
        unconstrained = ODE([ODEEquation(VarRef('x'), Literal(1))], None)
        self.assertTrue(env._integrate_simulation_ode(unconstrained))
        self.assertAlmostEqual(env.current_state['x'], 0.5)
        self.assertAlmostEqual(env.simulation_elapsed_time, 2.0)

        env.current_state['x'] = 0.0
        true_domain = ODE([ODEEquation(VarRef('x'), Literal(1))], BooleanLiteral(True))
        self.assertTrue(env._integrate_simulation_ode(true_domain))
        self.assertAlmostEqual(env.current_state['x'], 0.5)
        self.assertAlmostEqual(env.simulation_elapsed_time, 2.5)

    def test_expression_evaluation_supports_context_ast_and_numeric_results(self):
        model_text = '''
        Theorem "expression evaluation"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real ar;
            Real x;
        End.
        Problem
            ar = 0 & x = 0 -> [{x' = ar}] true
        End.
        '''
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('ExpressionTest').generate_environment_code(model)
        namespace = {'__name__': 'expression_evaluation_test'}
        exec(compile(code, '<expression-evaluation>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.current_state['x'] = 2.0

        self.assertEqual(env._evaluate_expression('x + 1', {'x': 4.0}), 5.0)
        self.assertEqual(env._evaluate_expression(VarRef('x'), {'x': 4.0}), 2.0)
        self.assertTrue(env._evaluate_expression(Comparison('>', VarRef('x'), Literal(1)), {}))
        self.assertIs(env._evaluate_expression('np.bool_(True)', {}), True)
        self.assertIsInstance(env._evaluate_expression('np.int64(3)', {}), float)
        self.assertEqual(env._evaluate_expression('sympy.Rational(1, 2)', {}), 0.5)
        with self.assertRaisesRegex(ValueError, 'Unsupported AST node type'):
            env._evaluate_expression(ASTNode(), {})
        with self.assertRaisesRegex(RuntimeError, 'Error evaluating expression'):
            env._evaluate_expression('1 / 0', {})

    def test_sympy_evaluation_recurses_through_functions_and_substitutions(self):
        model_text = '''
        Theorem "sympy evaluation"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real ar;
            Real x;
        End.
        Problem
            ar = 0 & x = 0 -> [{x' = ar}] true
        End.
        '''
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('SympyTest').generate_environment_code(model)
        namespace = {'__name__': 'sympy_evaluation_test'}
        exec(compile(code, '<sympy-evaluation>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.user_defined_functions['triple'] = lambda value: value * 3
        x, y = sympy.symbols('x y')
        triple = sympy.Function('triple')
        expr = triple(x + 1) + x

        self.assertEqual(env._evaluate_sympy_function_calls(expr, {x: 2.0}), 11.0)
        self.assertEqual(env._evaluate_sympy_function_calls(y, {x: 2.0}), y)
        self.assertTrue(env._evaluate_sympy_function_calls(sympy.Lt(x, 3), {x: 2.0}))
        self.assertEqual(env._evaluate_sympy_function_calls(sympy.sin(x), {x: 0}), 0)
        self.assertEqual(env._evaluate_sympy_function_calls(sympy.Rational(1, 2), {}), sympy.Rational(1, 2))
        self.assertEqual(env._evaluate_sympy_function_calls(7, {}), 7)

    _GENERIC_SPACES_MODEL = '''
        Theorem "generic spaces"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real ar;
            Real x;
        End.
        Problem
            ar = 0 & x = 0 -> [{x' = ar}] true
        End.
        '''

    def test_generic_action_and_observation_spaces_without_controller(self):
        model_text = self._GENERIC_SPACES_MODEL
        model = KeYmaeraParser(model_text).parse()
        generated_code = GymnasiumEnvironmentGenerator(
            'GenericSpaces'
        ).generate_environment_code(model)
        namespace = {'__name__': 'generic_spaces_test'}
        exec(compile(generated_code, '<generic-spaces>', 'exec'), namespace)
        env_class = namespace['KeYmaeraGymEnv']

        continuous_env = env_class(config_override={
            'action_space_bounds': {'ar': {'min': '-1', 'max': '1'}},
            'observation_space_bounds': {
                'ar': {'min': '-2', 'max': '2'},
                'x': {'min': '-5', 'max': '5'},
            },
        })
        self.addCleanup(continuous_env.close)
        self.assertEqual(continuous_env.action_space.shape, (1,))
        self.assertEqual(continuous_env.action_variable_names, ['ar'])
        self.assertEqual(continuous_env.observation_variable_names, ['ar', 'x'])
        self.assertEqual(continuous_env.observation_space.shape, (2,))

        discrete_env = env_class(config_override={
            'action_space_type': 'discrete',
            'action_space_bounds': {'n': 3},
            'observation_space_bounds': {
                'ar': {'min': '-2', 'max': '2'},
                'x': {'min': '-5', 'max': '5'},
            },
        })
        self.addCleanup(discrete_env.close)
        self.assertEqual(discrete_env.action_space.n, 3)
        self.assertEqual(discrete_env.action_variable_names, [])
        self.assertEqual(discrete_env.observation_space.shape, (2,))

    _STEP_OUTCOMES_MODEL = '''
        Theorem "step outcomes"
        Definitions
            Real ep = 0.1;
        End.
        ProgramVariables
            Real ar;
            Real x;
        End.
        Problem
            ar = 0 & x = 0 -> [{x' = ar}] true
        End.
        '''

    def test_step_preserves_dynamics_reward_and_termination_precedence(self):
        model_text = self._STEP_OUTCOMES_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('StepOutcomes').generate_environment_code(model)
        namespace = {'__name__': 'step_outcomes_test'}
        exec(compile(code, '<step-outcomes>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv'](config_override={
            'action_space_bounds': {'ar': {'min': '-1', 'max': '1'}},
            'max_episode_steps': 1,
        })
        self.addCleanup(env.close)
        env.config['reward_function_body'] = '7.0'
        action = np.array([0.5], dtype=np.float32)

        cases = (
            (True, '1 / 0', 'False', ['False'], -93.0, True, 'ode_solver_failure'),
            (False, 'True', 'False', ['1 / 0'], 7.0, True, 'model_safety_postcondition_violation'),
            (False, 'True', 'True', ['False'], 7.0, True, 'model_loop_invariant_violation'),
            (False, 'True', 'True', ['True'], 7.0, True, 'model_termination_condition'),
            (False, 'False', '1 / 0', ['False'], 7.0, False, 'time_limit_truncation'),
        )
        for case in cases:
            with self.subTest(reason=case[-1]):
                self._assert_step_outcome(env, action, *case)

    def _assert_step_outcome(
        self, env, action, failed, termination, goal, invariants,
        expected_reward, expected_terminated, reason,
    ):
        env.current_step_count = 0
        env.current_state['T'] = 4.0
        env.config['termination_condition_body'] = termination
        env.config['problem']['goal'] = goal
        env.config['problem']['loop_invariants'] = invariants
        received_actions = []

        def run_dynamics(received_action):
            received_actions.append(received_action)
            env.last_dynamics_failure_reason = 'ode_solver_failure' if failed else None
            return failed

        env._run_continuous_dynamics = run_dynamics
        _, reward, terminated, truncated, info = env.step(action)
        self.assertIs(received_actions[0], action)
        self.assertEqual(reward, expected_reward)
        self.assertEqual(terminated, expected_terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['termination_reason'], reason)
        self.assertEqual(info['ode_failure_reason'], 'ode_solver_failure' if failed else None)
        expected_category = {
            'ode_solver_failure': 'ode_solver',
            'model_safety_postcondition_violation': 'safety_postcondition',
            'model_loop_invariant_violation': 'loop_invariant',
            'model_termination_condition': 'model_termination',
        }.get(reason)
        self.assertEqual(info.get('failure_category'), expected_category)
        if reason == 'model_loop_invariant_violation':
            self.assertEqual(info['failure_expression'], 'False')
        self.assertEqual(env.current_step_count, 1)
        self.assertEqual(env.global_time_remaining, 4.0)

    def test_model_failures_report_named_postcondition_and_invariant(self):
        model = KeYmaeraParser(self._STEP_OUTCOMES_MODEL).parse()
        code = GymnasiumEnvironmentGenerator('NamedFailures').generate_environment_code(model)
        namespace = {'__name__': 'named_failures_test'}
        exec(compile(code, '<named-failures>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv'](config_override={
            'action_space_bounds': {'ar': {'min': '-1', 'max': '1'}},
        })
        self.addCleanup(env.close)
        env.current_state.update({'x': 0.0, 'ar': 0.0})
        env.last_dynamics_failure_reason = None
        env._run_continuous_dynamics = lambda action: False
        env.config['termination_condition_body'] = 'True'
        env.config['problem']['goal'] = 'self._safe_impl(x)'
        env._safe_impl = lambda x: False
        _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        self.assertEqual(info['failure_category'], 'safety_postcondition')
        self.assertEqual(info['failure_predicate'], 'safe')
        self.assertEqual(info['failure_expression'], 'safe(x)')
        env.config['problem']['goal'] = 'True'
        env.config['problem']['loop_invariants'] = ['self._loop_impl(x)']
        env._loop_impl = lambda x: False
        _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        self.assertEqual(info['failure_category'], 'loop_invariant')
        self.assertEqual(info['failure_predicate'], 'loop')
        self.assertEqual(info['failure_expression'], 'loop(x)')

    _STEP_CONTROL_MODEL = '''
        Theorem "step control"
        Definitions
            HP controlFunc ::= {{?x > 0; y := 1;} ++ {y := -1;}};
        End.
        ProgramVariables
            Real x;
            Real y;
        End.
        Problem
            x = 0 & y = 0 -> [{x' = 0}] true
        End.
        '''

    def test_step_handles_failed_and_repaired_controller_actions(self):
        model_text = self._STEP_CONTROL_MODEL
        model = KeYmaeraParser(model_text).parse()
        code = GymnasiumEnvironmentGenerator('StepControl').generate_environment_code(model)
        namespace = {'__name__': 'step_control_test'}
        exec(compile(code, '<step-control>', 'exec'), namespace)
        env = namespace['KeYmaeraGymEnv']()
        self.addCleanup(env.close)
        env.current_state.update({'x': 0.0, 'y': 0.0})
        env.config['reward_function_body'] = '7.0'
        env.config['termination_condition_body'] = 'False'
        dynamics_calls = []

        def run_dynamics(action):
            dynamics_calls.append(action)
            env.last_dynamics_failure_reason = None
            return False

        env._run_continuous_dynamics = run_dynamics
        env.config['invalid_action_mode'] = 'penalize'
        _, reward, terminated, truncated, info = env.step(0)
        self.assertEqual((reward, terminated, truncated), (-100.0, True, False))
        self.assertEqual(info['termination_reason'], 'control_flow:test_condition_failed')
        self.assertEqual(info['control_flow_info'], 'test_condition_failed')
        self.assertEqual(info['failure_category'], 'controller_test')
        self.assertEqual(info['failure_expression'], 'x > 0')
        self.assertEqual(env.current_step_count, 0)
        self.assertEqual(dynamics_calls, [])
        self._assert_repaired_and_invalid_actions(env, dynamics_calls)

    def _assert_repaired_and_invalid_actions(self, env, dynamics_calls):
        env.config['invalid_action_mode'] = 'repair'
        env.config['repair_penalty'] = -5.0
        _, reward, terminated, truncated, info = env.step(0)
        self.assertEqual((reward, terminated, truncated), (2.0, False, False))
        self.assertEqual((info['attempted_action'], info['control_action']), (0, 1))
        self.assertTrue(info['action_repaired'])
        self.assertEqual(env.current_state['y'], -1.0)
        self.assertEqual(dynamics_calls, [[]])
        self.assertEqual(env.current_step_count, 1)

        _, reward, terminated, truncated, info = env.step(9)
        self.assertEqual((reward, terminated, truncated), (-100.0, True, False))
        self.assertEqual(info['termination_reason'], 'control_flow:invalid_control_choice')
        self.assertEqual(info['failure_category'], 'invalid_action')
        self.assertFalse(info['action_repaired'])
        self.assertEqual(env.current_step_count, 1)

        env.config['invalid_action_mode'] = 'bogus'
        with self.assertRaisesRegex(ValueError, 'Unsupported invalid_action_mode'):
            env.step(0)
