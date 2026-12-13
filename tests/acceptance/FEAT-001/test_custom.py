# -*- coding: utf-8 -*-
"""FEAT-001 AC-12 (a child with no backward) and AC-13 (a custom composite written with build_sublayer). The layer classes are
defined here, with only the public layer contract: create_parameters, forward, add_parameter and build_sublayer."""

import numpy as np
import pytest

import f1common as common


def scale_class():
    from ztlearn import backend as B
    from ztlearn.dl.layers import Layer

    class Scale(Layer):
        """ y = x * w with one learnable w per feature; no backward """
        def create_parameters(self):
            self.add_parameter('w', B.ones((1, self.input_shape[0])))

        def forward(self, inputs, training = False):
            return inputs * self.w.value

    return Scale


def pair_class():
    from ztlearn import backend as B
    from ztlearn.dl.layers import Layer, Dense

    class Pair(Layer):
        """ y = second(first(x)) * s, with a parameter s of its own created after the sublayers; no backward """
        def __init__(self, units, input_shape = None):
            self.units       = units
            self.input_shape = input_shape

        @property
        def output_shape(self):
            return (self.units,)

        def create_parameters(self):
            self.build_sublayer('first',  Dense(self.units), self.input_shape)
            self.build_sublayer('second', Dense(self.units), (self.units,))
            self.add_parameter('scale', B.ones((1, self.units)))

        def forward(self, inputs, training = False):
            hidden = self.sublayers()[0].forward(inputs, training)
            return self.sublayers()[1].forward(hidden, training) * self.scale.value

    return Pair


def two_class_data(n = 8, seed = 90):
    rng = np.random.RandomState(seed)
    return rng.randn(n, 4), np.eye(2)[rng.randint(0, 2, n)]


def scale_model(weight_seed = 91):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Residual
    Scale = scale_class()
    model = Sequential()
    model.add(Dense(4, input_shape = (4,)))
    model.add(Residual(Dense(4), Scale()))
    model.add(Dense(2, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = common.optimizer())
    common.seed_params(model.parameters(), weight_seed, scale = 0.6)
    return model


# ------------------------------------------------------------------ AC-12

def test_ac12_manual_mode_raises_not_implemented_naming_the_childs_full_path():
    """AC-12: a model with a child layer class that defines only parameters and forward raises NotImplementedError naming the child's full path in manual mode."""
    common.setup('numpy', 'manual', 'float64')
    model = scale_model()
    assert [p.name for p in model.parameters()][-3:-2] == ['residual_1/scale_1/w']
    x, y = two_class_data()
    with pytest.raises(NotImplementedError) as info:
        model.train_on_batch(x, y)
    assert 'residual_1/scale_1' in str(info.value)


def test_ac12_auto_gradients_agree_with_central_differences():
    """AC-12: the same model trains in auto mode on numpy with gradients within 1e-6 of central differences (of the loss that test_on_batch returns)."""
    common.setup('numpy', 'auto', 'float64')
    model = scale_model()
    x, y  = two_class_data()
    loss, grads = common.engine_grads(model, x, y)
    assert len(grads) == 7 and 'residual_1/scale_1/w' in grads
    assert loss == pytest.approx(model.test_on_batch(x, y)[0], rel = 1e-9)
    for p in model.parameters():
        numeric = common.central_difference(lambda: model.test_on_batch(x, y)[0], p.value)
        assert np.allclose(grads[p.name], numeric, rtol = 1e-6, atol = 1e-6), '{} max diff {:.3g}'.format(p.name, np.max(np.abs(grads[p.name] - numeric)))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac12_auto_training_changes_every_parameter(backend_name):
    """AC-12: the model trains in auto mode on both backends: finite losses, every parameter (the child's included) changes."""
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    model  = scale_model()
    x, y   = two_class_data()
    before = common.param_values(model)
    stats  = common.train_steps(model, x, y, 3)
    assert all(np.isfinite(l) for l, a in stats)
    after = common.param_values(model)
    assert all(not np.array_equal(before[n], after[n]) for n in before)


def test_ac12_torch_auto_gradients_equal_numpy_auto():
    """AC-12 (cross-check): on torch the gradients of the same model (same weights) equal those on numpy within 1e-9 relative plus 1e-12 absolute."""
    common.need('torch')
    common.setup('numpy', 'auto', 'float64')
    x, y = two_class_data()
    loss_n, ref = common.engine_grads(scale_model(), x, y)
    common.setup('torch', 'auto', 'float64')
    loss_t, got = common.engine_grads(scale_model(), x, y)
    assert loss_t == pytest.approx(loss_n, rel = 1e-9)
    assert list(got) == list(ref)
    for name in ref:
        common.assert_close(got[name], ref[name], 1e-9, 1e-12, name)


# ------------------------------------------------------------------ AC-13

def pair_model():
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    Pair  = pair_class()
    model = Sequential()
    model.add(Dense(4, input_shape = (4,)))
    model.add(Pair(4))
    model.add(Dense(2, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = common.optimizer())
    common.seed_params(model.parameters(), 95, scale = 0.6)
    return model


PAIR_PARAMS = ['pair_1/scale', 'pair_1/first/weights', 'pair_1/first/bias', 'pair_1/second/weights', 'pair_1/second/bias']


def test_ac13_names_order_and_sublayers_of_a_custom_composite():
    """AC-13: the custom composite has the parameter order of 4.1 (own parameter first, although created last, then each sublayer's), names '<name>/first/...', and sublayers first and second."""
    common.setup()
    model = pair_model()
    pair  = model.layers[1]
    assert pair.name == 'pair_1'
    assert [p.name for p in pair.parameters()] == PAIR_PARAMS
    assert [c.name for c in pair.sublayers()] == ['pair_1/first', 'pair_1/second']
    assert [l.name for l in model.all_layers()] == ['dense_1', 'pair_1', 'pair_1/first', 'pair_1/second', 'dense_2', 'activation_1']
    assert [p.name for p in model.parameters()] == ['dense_1/weights', 'dense_1/bias'] + PAIR_PARAMS + ['dense_2/weights', 'dense_2/bias']


def test_ac13_building_twice_leaves_the_same_number_of_parameters_and_sublayers():
    """AC-13: building the composite twice leaves 5 parameters and 2 sublayers."""
    common.setup()
    pair = pair_class()(4)
    pair.name = 'pair_1'
    pair.build((4,))
    assert len(pair.parameters()) == 5 and len(pair.sublayers()) == 2
    pair.build((4,))
    assert len(pair.parameters()) == 5 and len(pair.sublayers()) == 2
    assert [p.name for p in pair.parameters()] == PAIR_PARAMS


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac13_trains_in_auto_mode(backend_name):
    """AC-13: the custom composite, with no backward, trains in auto mode: finite losses, every parameter (own and nested) changes, nothing traced is kept."""
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    model  = pair_model()
    x, y   = two_class_data()
    before = common.param_values(model)
    stats  = common.train_steps(model, x, y, 3)
    assert all(np.isfinite(l) for l, a in stats)
    after = common.param_values(model)
    assert list(after) == list(before) and all(not np.array_equal(before[n], after[n]) for n in before)
    assert common.leftovers(model.all_layers(), backend_name) == []


def test_ac13_gradients_agree_with_central_differences():
    """AC-13: in auto mode the gradients of the custom composite's own and nested parameters agree with central differences within 1e-6."""
    common.setup('numpy', 'auto', 'float64')
    model = pair_model()
    x, y  = two_class_data()
    loss, grads = common.engine_grads(model, x, y)
    for p in model.parameters():
        numeric = common.central_difference(lambda: model.test_on_batch(x, y)[0], p.value)
        assert np.allclose(grads[p.name], numeric, rtol = 1e-6, atol = 1e-6), p.name


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac13_saves_and_loads(tmp_path, backend_name):
    """AC-13: the custom composite's parameters (own and nested) are saved under their full names and a new model loads them: same predictions, bit-for-bit."""
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    model = pair_model()
    x, y  = two_class_data()
    common.train_steps(model, x, y, 2)
    path = model.save_weights(str(tmp_path / 'w'), optimizer = True)
    with np.load(path, allow_pickle = False) as f:
        keys = set(f.files)
    assert set(PAIR_PARAMS) <= keys and {'__optimizer__/' + n + '/t' for n in PAIR_PARAMS} <= keys
    fresh = pair_model()
    common.seed_params(fresh.parameters(), 5)
    fresh.load_weights(path, optimizer = True)
    common.assert_equal(fresh.predict(x), model.predict(x), 'predictions')
