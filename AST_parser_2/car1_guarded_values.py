def car1_guarded_value_provider(observation, env, branch, name, learned):
    state = env.current_state
    radius = float(learned['r'])
    if name == 'w':
        return state['v'] / radius
    if name == 'xc':
        return state['x'] - radius * state['dy']
    if name == 'yc':
        return state['y'] + radius * state['dx']
    if name in ('xo', 'yo'):
        return _sample_measurement(env, name)
    raise ValueError(f"Unsupported Car1 guarded value: {name}")


def _sample_measurement(env, name):
    sampler = env.initial_state_samplers.get(name)
    if sampler is not None:
        return float(sampler())
    config = env.config.get('initial_state_sampling_config', {}).get(name, {})
    if 'min' in config and 'max' in config:
        low = float(env._evaluate_expression(config['min'], {}))
        high = float(env._evaluate_expression(config['max'], {}))
        return float(env.np_random.uniform(low, high))
    return float(env.current_state.get(name, 0.0))
