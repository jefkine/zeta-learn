# -*- coding: utf-8 -*-
"""REFAC-006 AC-14 to AC-21: training in auto mode, checked against manual mode and against its own contract."""

import gc

import numpy as np
import pytest

import a6common as common

KINDS = common.MODEL_KINDS
OPTIMIZERS = ['sgd', 'adam', 'adamax', 'adagrad', 'rmsprop', 'adadelta', 'sgd_momentum', 'nestrov']


# ------------------------------------------------------------------ AC-14

@pytest.mark.parametrize('kind', KINDS)
def test_ac14_one_batch_gives_the_same_parameters_in_both_modes(f64, kind):
    """AC-14: same B.seed, identical initial weights, one train_on_batch in each mode: every parameter agrees
    within 1e-9 relative plus 1e-9 absolute."""
    m_model, m_stats = common.run_mode(kind, 'manual', count = 1)
    a_model, a_stats = common.run_mode(kind, 'auto',   count = 1)
    common.assert_close_dicts(common.param_values(m_model), common.param_values(a_model), rtol = 1e-9, atol = 1e-9)
    assert a_stats[0][0] == pytest.approx(m_stats[0][0], rel = 1e-9)


@pytest.mark.parametrize('kind', KINDS)
def test_ac14_ten_batches_give_the_same_losses(f64, kind):
    """AC-14: after 10 batches the losses of both modes agree within 1e-6 relative."""
    _, m_stats = common.run_mode(kind, 'manual', count = 10)
    _, a_stats = common.run_mode(kind, 'auto',   count = 10)
    for (ml, _), (al, _) in zip(m_stats, a_stats):
        assert al == pytest.approx(ml, rel = 1e-6)


@pytest.mark.parametrize('optimizer', OPTIMIZERS)
def test_ac14_mlp_for_each_optimizer(f64, optimizer):
    """AC-14: for the MLP the one-batch parameters and the 10-batch losses agree for each optimizer."""
    m1, _      = common.run_mode('mlp', 'manual', count = 1, optimizer_name = optimizer)
    a1, _      = common.run_mode('mlp', 'auto',   count = 1, optimizer_name = optimizer)
    common.assert_close_dicts(common.param_values(m1), common.param_values(a1), rtol = 1e-9, atol = 1e-9)
    _, m_stats = common.run_mode('mlp', 'manual', count = 10, optimizer_name = optimizer)
    _, a_stats = common.run_mode('mlp', 'auto',   count = 10, optimizer_name = optimizer)
    assert a_stats[-1][0] == pytest.approx(m_stats[-1][0], rel = 1e-6)


def test_ac14_optimizer_registry_is_covered():
    """Guard: the optimizers above are exactly the registry."""
    from ztlearn.optimizers import OptimizationFunction
    assert set(OptimizationFunction._optimizers) == set(OPTIMIZERS)


@pytest.mark.parametrize('kind', ['mlp', 'cnn'])
def test_ac14_buffers_generator_and_optimizer_state_behave_the_same(f64, kind):
    """4.4: batch-normalisation buffers (plain arrays), the backend generator and the optimizer state are the
    same after training in both modes."""
    from ztlearn import backend as B
    m_model, _ = common.run_mode(kind, 'manual', count = 4)
    m_draw     = np.array(B.uniform(size = (3,)), copy = True)
    a_model, _ = common.run_mode(kind, 'auto',   count = 4)
    a_draw     = np.array(B.uniform(size = (3,)), copy = True)
    assert np.array_equal(m_draw, a_draw)
    mb, ab = common.buffer_values(m_model), common.buffer_values(a_model)
    assert mb and any(v is not None for v in mb.values())
    common.assert_close_dicts(mb, ab)
    for layer in a_model.layers:
        for v in layer.buffers().values():
            assert v is None or common.is_plain(v)
    ms, as_ = m_model.optimizer.state_dict(), a_model.optimizer.state_dict()
    assert ms['optimizer'] == as_['optimizer'] and ms['parameters'].keys() == as_['parameters'].keys()
    for name in ms['parameters']:
        assert ms['parameters'][name]['t'] == as_['parameters'][name]['t']
        common.assert_close_dicts(ms['parameters'][name]['state'], as_['parameters'][name]['state'], rtol = 1e-9, atol = 1e-9)


# ------------------------------------------------------------------ AC-15

@pytest.mark.parametrize('kind', KINDS)
def test_ac15_auto_training_calls_no_hand_written_backward(f64, monkeypatch, kind):
    """AC-15: in auto mode with every layer backward, activation backward and derivative and objective backward
    replaced by functions that raise, training succeeds and the loss after 20 batches on a fixed batch is lower
    than after the first."""
    common.set_mode('auto')
    from ztlearn import backend as B
    B.seed(3)
    model = common.make_model(kind)
    common.forbid_manual_backward(monkeypatch, model)
    stats = common.train_fixed(model, kind, 20)
    assert stats[-1][0] < stats[0][0], [s[0] for s in stats]


def test_ac15_the_guard_really_breaks_manual_mode(f64, monkeypatch):
    """Guard for AC-15: the same patches make manual training fail, so they do cover the hand-written path."""
    common.set_mode('manual')
    from ztlearn import backend as B
    B.seed(3)
    model = common.make_model('mlp')
    common.forbid_manual_backward(monkeypatch, model)
    with pytest.raises(AssertionError):
        common.train_fixed(model, 'mlp', 1)


# ------------------------------------------------------------------ AC-16

@pytest.mark.parametrize('kind', KINDS)
def test_ac16_inference_builds_no_variable_and_matches_manual(f64, kind):
    """AC-16: in auto mode predict, test_on_batch and evaluate construct no Variable and return the same values,
    bit-for-bit, as in manual mode for the same weights."""
    from ztlearn import backend as B
    x, y = common.make_data(kind)

    def prepared():
        common.set_mode('manual')
        B.seed(4)
        model = common.make_model(kind)
        common.train(model, kind, 0, 2)
        return model

    def inference(model):
        pred = np.array(model.predict(x), copy = True)
        test = model.test_on_batch(x, y)
        ev   = model.evaluate(x, y, batch_size = 8, shuffle_data = False)
        return pred, test, ev

    m_pred, m_test, m_ev = inference(prepared())

    model = prepared()
    common.set_mode('auto')
    with common.VariableCounter() as counter:
        a_pred, a_test, a_ev = inference(model)
    assert counter.count == 0
    assert common.same_exactly(a_pred, m_pred)
    assert a_test == m_test
    assert a_ev['valid_loss'] == m_ev['valid_loss'] and a_ev['valid_acc'] == m_ev['valid_acc']


# ------------------------------------------------------------------ AC-17

def values_by_name(model):
    return {p.name: p.value for p in model.parameters()}


def assert_clean(model):
    from ztlearn import autodiff
    for p in model.parameters():
        assert type(p.value) is np.ndarray, p.name
    assert common.live_variables() == 0
    with autodiff.record():                      # no record is open
        pass


@pytest.mark.parametrize('kind', KINDS)
def test_ac17_nothing_survives_a_training_batch(f64, kind):
    """AC-17: after train_on_batch in auto mode every p.value is a plain array, gc leaves zero live Variables,
    no record is open and a following batch works."""
    common.set_mode('auto')
    from ztlearn import backend as B
    B.seed(3)
    model = common.make_model(kind)
    common.train(model, kind, 0, 1)
    assert_clean(model)
    common.train(model, kind, 1, 1)
    assert_clean(model)


@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac17_frozen_parameters_keep_their_value_object(f64, kind):
    """AC-17: parameters without a gradient step keep the identical value object."""
    common.set_mode('auto')
    from ztlearn import backend as B
    B.seed(3)
    model = common.make_model(kind)
    model.layers[0].trainable = False
    frozen_before = {p.name: p.value for p in model.layers[0].parameters()}
    snap          = common.param_values(model)
    common.train(model, kind, 0, 2)
    for p in model.layers[0].parameters():
        assert p.value is frozen_before[p.name]
        assert np.array_equal(p.value, snap[p.name])
    assert_clean(model)


@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac17_a_forward_pass_that_raises_leaves_nothing_behind(f64, kind):
    """AC-17: when a layer raises in the forward pass of train_on_batch, every p.value is the identical plain object
    as before, gc leaves zero live Variables, no record is open, and the next train_on_batch works."""
    common.set_mode('auto')
    from ztlearn import backend as B
    B.seed(3)
    model  = common.make_model(kind)
    before = values_by_name(model)
    victim = model.layers[-1]

    def boom(*args, **kwargs):
        raise RuntimeError('boom in forward')

    victim.forward = boom
    raised = None
    try:
        common.train(model, kind, 0, 1)
    except RuntimeError as error:
        raised = str(error)
    assert raised == 'boom in forward'
    del victim.forward
    after = values_by_name(model)
    for name, value in before.items():
        assert after[name] is value, name
    assert_clean(model)
    assert all(p.grad is None for p in model.parameters())
    common.train(model, kind, 0, 1)
    assert_clean(model)


def test_ac17_a_forward_that_raises_after_traced_layers_restores_values(f64):
    """AC-17: a failure in the middle of the model, after traced layers ran, also restores the values."""
    common.set_mode('auto')
    from ztlearn import backend as B
    B.seed(3)
    model  = common.make_model('mlp')
    before = values_by_name(model)
    model.layers[2].forward = lambda *a, **k: (_ for _ in ()).throw(ValueError('middle'))
    try:
        common.train(model, 'mlp', 0, 1)
    except ValueError:
        pass
    del model.layers[2].forward
    for name, value in before.items():
        assert values_by_name(model)[name] is value
    assert_clean(model)


# ------------------------------------------------------------------ AC-18

def user_layer_class():
    from ztlearn import backend as B
    from ztlearn.dl.layers import Layer

    class ScaledTanhDense(Layer):
        """ only build / create_parameters, forward and parameters; no backward """

        def __init__(self, units, scale = 1.5, input_shape = None):
            self.units       = units
            self.scale       = scale
            self.input_shape = input_shape

        @property
        def output_shape(self):
            return (self.units,)

        def create_parameters(self):
            self.add_parameter('weights', self.initial_weights((self.input_shape[0], self.units)))
            self.add_parameter('bias', B.zeros((1, self.units)))

        def forward(self, inputs, training = False):
            return self.scale * B.tanh(B.matmul(inputs, self.weights.value) + self.bias.value)

    return ScaledTanhDense


def user_model():
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.optimizers import register_opt
    model = Sequential(init_method = 'he_uniform')
    model.add(user_layer_class()(6, input_shape = (6,)))
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.02))
    return model


def test_ac18_user_layer_trains_in_auto_mode(f64):
    """AC-18: a layer with only build/create_parameters, forward and parameters trains in auto mode: 30 batches
    lower the loss and its parameters change."""
    common.set_mode('auto')
    from ztlearn import backend as B
    B.seed(3)
    model  = user_model()
    before = common.param_values(model)
    stats  = common.train_fixed(model, 'mlp', 30)
    assert stats[-1][0] < stats[0][0]
    after = common.param_values(model)
    mine  = [p.name for p in model.layers[0].parameters()]
    assert len(mine) == 2
    for name in mine:
        assert not np.array_equal(before[name], after[name]), name


def test_ac18_user_layer_in_manual_mode_raises_not_implemented(f64):
    """AC-18: in manual mode train_on_batch raises NotImplementedError naming the class and mentioning auto."""
    common.set_mode('manual')
    from ztlearn import backend as B
    B.seed(3)
    model = user_model()
    with pytest.raises(NotImplementedError) as info:
        common.train(model, 'mlp', 0, 1)
    assert 'ScaledTanhDense' in str(info.value) and 'auto' in str(info.value)
    assert all(p.grad is None for p in model.parameters())


def test_ac18_base_layer_backward_message(f64):
    """4.4: Layer.backward of the base class raises NotImplementedError naming the class and mentioning auto."""
    layer = user_layer_class()(3, input_shape = (4,))
    layer.build()
    with pytest.raises(NotImplementedError) as info:
        layer.backward(np.ones((2, 3)))
    assert 'ScaledTanhDense' in str(info.value) and 'auto' in str(info.value)


# ------------------------------------------------------------------ AC-19

def test_ac19_frozen_first_layers_stay_unchanged_in_auto_mode(f64):
    """AC-19: frozen first layers keep their values bit-for-bit while the others change; gradients reach the
    trainable part."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.optimizers import register_opt
    from ztlearn import backend as B
    common.set_mode('auto')
    B.seed(3)
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(8, activation = 'relu', input_shape = (6,)))
    model.add(Dense(6, activation = 'relu'))
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    dense = [l for l in model.layers if type(l).__name__ == 'Dense']
    dense[0].trainable = False
    dense[1].trainable = False
    before = common.param_values(model)
    common.train(model, 'mlp', 0, 3)
    after = common.param_values(model)
    for layer in dense[:2]:
        for p in layer.parameters():
            assert np.array_equal(before[p.name], after[p.name]) and before[p.name].dtype == after[p.name].dtype
    for p in dense[2].parameters():
        assert not np.array_equal(before[p.name], after[p.name]), p.name


def stacked(mode):
    """ generator then frozen discriminator in one stacked model (the GAN pattern) """
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.optimizers import register_opt
    from ztlearn import backend as B
    common.set_mode(mode)
    B.seed(8)
    generator     = Sequential(init_method = 'he_uniform', layer_prefix = 'g_')
    generator.add(Dense(8, activation = 'relu', input_shape = (6,)))
    generator.add(Dense(6, activation = 'tanh'))
    discriminator = Sequential(init_method = 'he_uniform', layer_prefix = 'd_')
    discriminator.add(Dense(8, activation = 'relu', input_shape = (6,)))
    discriminator.add(Dense(3, activation = 'softmax'))
    combined        = Sequential(init_method = 'he_uniform', layer_prefix = 's_')
    combined.layers = list(generator.layers) + list(discriminator.layers)
    discriminator.trainable = False
    combined.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    return combined, generator, discriminator


def test_ac19_stacked_model_with_frozen_discriminator(f64):
    """AC-19: a stacked model (generator then frozen discriminator, different layer_prefix) gives the generator's
    parameters the same updates as manual mode within 1e-9 relative plus 1e-9 absolute and leaves the discriminator unchanged."""
    results = {}
    for mode in ('manual', 'auto'):
        combined, generator, discriminator = stacked(mode)
        before = common.param_values(combined)
        common.train(combined, 'mlp', 0, 3)
        results[mode] = (before, common.param_values(combined), generator, discriminator)
    for mode in ('manual', 'auto'):
        before, after, generator, discriminator = results[mode]
        for p in discriminator.parameters():
            assert np.array_equal(before[p.name], after[p.name]), (mode, p.name)
        for p in generator.parameters():
            assert not np.array_equal(before[p.name], after[p.name]), (mode, p.name)
    _, m_after, generator, _ = results['manual']
    _, a_after, _, _         = results['auto']
    for p in generator.parameters():
        assert np.allclose(a_after[p.name], m_after[p.name], rtol = 1e-9, atol = 1e-9), p.name


def test_ac19_unused_trainable_parameter_gets_zero_gradient(f64):
    """8: a trainable parameter the loss does not depend on gets a zero gradient and the optimizer steps it with zeros
    (sgd: the value does not change)."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.parameter import Parameter
    from ztlearn.optimizers import register_opt
    from ztlearn import backend as B
    common.set_mode('auto')
    B.seed(3)
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(3, activation = 'softmax', input_shape = (6,)))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'sgd', lr = 0.1))
    extra = model.layers[0].add_parameter('extra', B.ones((2, 2)))
    assert isinstance(extra, Parameter) and extra in model.parameters()
    before = np.array(extra.value, copy = True)
    common.train(model, 'mlp', 0, 1)
    assert np.array_equal(extra.value, before)
    assert extra.grad is None                    # cleared after the step, as in manual mode


# ------------------------------------------------------------------ AC-20

@pytest.mark.parametrize('kind', KINDS)
def test_ac20_float32_stays_float32(kind):
    """AC-20: under float32 in auto mode every parameter stays float32 after 3 batches; loss and accuracy are Python floats."""
    from ztlearn import backend as B
    assert B.floatx() == 'float32'
    common.set_mode('auto')
    B.seed(3)
    model = common.make_model(kind)
    stats = common.train(model, kind, 0, 3)
    for p in model.parameters():
        assert p.value.dtype == np.float32, p.name
    for layer in model.layers:
        for v in layer.buffers().values():
            assert v is None or v.dtype == np.float32
    for loss, acc in stats:
        assert type(loss) is float and type(acc) is float


# ------------------------------------------------------------------ AC-21

@pytest.mark.parametrize('optimizer', ['adam', 'sgd_momentum'])
@pytest.mark.parametrize('kind', ['mlp', 'cnn'])
def test_ac21_save_and_resume_in_auto_mode_is_bit_exact(tmp_path, kind, optimizer):
    """AC-21: save_weights(p, optimizer = True) after 3 batches, load into a fresh compiled model, 3 more batches:
    parameters bit-for-bit equal to 6 uninterrupted batches (no dropout)."""
    from ztlearn import backend as B
    common.set_mode('auto')
    B.seed(3)
    straight = common.make_model(kind, optimizer, dropout = False)
    common.train(straight, kind, 0, 6)

    B.seed(3)
    first = common.make_model(kind, optimizer, dropout = False)
    common.train(first, kind, 0, 3)
    path = first.save_weights(str(tmp_path / 'ckpt'), optimizer = True)

    B.seed(99)
    resumed = common.make_model(kind, optimizer, dropout = False)
    resumed.load_weights(path, optimizer = True)
    common.train(resumed, kind, 3, 3)

    a, b = common.param_values(straight), common.param_values(resumed)
    assert a.keys() == b.keys()
    for name in a:
        assert common.same_exactly(a[name], b[name]), name
