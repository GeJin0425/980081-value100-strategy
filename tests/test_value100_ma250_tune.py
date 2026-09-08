from pipeline.ma250_transfer_research import PARAMS_510880
from pipeline.value100_ma250_tune import _random_params, _train_score


def test_random_params_preserve_signal_ordering():
    import random

    for seed in range(20):
        params = _random_params(random.Random(seed))
        assert params['b1'] < params['b2']
        assert params['s1'] > params['s2']
        assert params['b3lo'] == 0.0


def test_baseline_is_a_valid_parameter_set():
    assert PARAMS_510880['b1'] < PARAMS_510880['b2']
    assert PARAMS_510880['s1'] > PARAMS_510880['s2']
