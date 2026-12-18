# -*- coding: utf-8 -*-
"""FEAT-014 AC-06: composition and training. The composite of section 8 is defined in f14common.composite_class (a Layer subclass with
create_parameters using build_sublayer, a forward and a hand-written backward): x (N, T, D) goes through a TransformerBlock (the encoder part)
to give the memory, and through a DecoderBlock as [x, memory]; its backward adds the two gradient paths. It takes one array, so it is added to
a Sequential. Before it is used with the new layers, its own backward is checked here against finite differences with a stand-in two-input
layer that has a known backward (so a failure of that test points at the composite, not at DecoderBlock).

Checked: the composite trains with fit in both modes on both backends (the loss after training is below the loss before; manual and auto give
the same first-step gradients within 1e-9); two blocks given the same context give context gradients whose sum is the finite-difference gradient;
save_weights then load_weights into a fresh model gives equal outputs; after a training step no traced value is found on any layer, and the
input pair is not kept as a list attribute."""

import numpy as np
import pytest

import f14common as common

HEADS, T, D, N = 2, 4, 4, 8
KW = dict(units = 8)


def build_model(seed = 5, decoder = None, **kwargs):
    """ a compiled Sequential with the composite as its first layer, weights seeded by name """
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = 'he_uniform')
    model.add(common.composite_class()(HEADS, input_shape = (T, D), decoder = decoder, **dict(KW, **kwargs)))
    model.compile(loss = 'mean_squared_error', optimizer = common.optimizer(0.02))
    common.seed_random(model, seed)
    return model


def data(n = N):
    x = common.formula_input((n, T, D), 0.4, 1.0)
    y = 0.5 * np.roll(x, 1, axis = 1) + 0.1
    return x, y


def engine_grads(model, x, y):
    """ (loss, {parameter name: gradient}) of the engine of the active mode for one batch """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine = get_engine()
    loss, _ = engine.gradients(model, model.objective, B.asarray(x, dtype = B.floatx()), B.asarray(y, dtype = B.floatx()))
    grads = {p.name: common.to_np(p.grad) for p in model.parameters() if p.trainable and p.grad is not None}
    for p in model.parameters():
        p.grad = None
    engine.release(model)
    return float(loss), grads


# ------------------------------------------------------------------ the composite itself

@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_the_composite_backward_is_right_with_a_stand_in_two_input_layer(backend_name):
    """AC-06 (control of the test composite): with a stand-in two-input layer y = x * c + c @ W in place of the DecoderBlock (and the existing
    TransformerBlock as the encoder), the composite's hand-written backward agrees with central finite differences (float64, relative 1e-6) for
    the input and every parameter of both sublayers, on both backends. This uses none of the new layers."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.composite_class()(HEADS, input_shape = (T, D), decoder = common.standin_class())
    layer.name = 'probe'
    layer.build(None)
    common.seed_random(layer, 9)
    x = common.formula_input((3, T, D), 0.3)
    r = common.formula_input((3, T, D), 1.9)
    for p in layer.parameters():
        p.grad = None
    layer.forward(common.arr(x), True)
    dx = common.to_np(layer.backward(common.arr(r)))
    f  = lambda v: float(np.sum(common.to_np(layer.forward(common.arr(v), False)) * r))
    common.assert_rel(dx, common.fd_grad(f, x), 1e-6, 'dx')
    grads = {p.name: common.to_np(p.grad) for p in layer.parameters()}
    assert grads
    for p in layer.parameters():
        original = common.to_np(p.value)

        def probe(v, p = p):
            p.value[...] = common.arr(v)
            return f(x)

        num = common.fd_grad(probe, original)
        p.value[...] = common.arr(original)
        common.assert_rel(grads[p.name], num, 1e-6, p.name)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_the_composite_with_a_decoder_block_agrees_with_finite_differences(backend_name):
    """AC-06: the composite (encoder TransformerBlock, then DecoderBlock on [x, memory]) in manual mode: the input gradient (the sum of the two
    paths) and every parameter gradient equal central finite differences (float64, relative 1e-6): the context gradient of the block reaches
    the encoder."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.composite_class()(HEADS, input_shape = (T, D), **KW)
    layer.name = 'probe'
    layer.build(None)
    common.seed_random(layer, 9)
    x = common.formula_input((2, T, D), 0.3)
    r = common.formula_input((2, T, D), 1.9)
    for p in layer.parameters():
        p.grad = None
    layer.forward(common.arr(x), True)
    dx = common.to_np(layer.backward(common.arr(r)))
    f  = lambda v: float(np.sum(common.to_np(layer.forward(common.arr(v), False)) * r))
    common.assert_rel(dx, common.fd_grad(f, x), 1e-6, 'dx')
    grads = {p.name: common.to_np(p.grad) for p in layer.parameters()}
    assert sorted(grads) == sorted(p.name for p in layer.parameters())
    for p in layer.parameters():
        original = common.to_np(p.value)

        def probe(v, p = p):
            p.value[...] = common.arr(v)
            return f(x)

        num = common.fd_grad(probe, original)
        p.value[...] = common.arr(original)
        common.assert_rel(grads[p.name], num, 1e-6, p.name)


def test_ac06_the_composite_is_a_composite_of_the_two_blocks():
    """AC-06 / section 8: the composite model has the sublayers encoder (TransformerBlock) and decoder (DecoderBlock), a Sequential finds
    them through all_layers(), and the parameters of the decoder are named below the composite (<composite>/decoder/cross_attention/key/weights)."""
    from ztlearn.dl.layers import DecoderBlock, TransformerBlock
    common.setup('numpy', 'manual', 'float32')
    model = build_model()
    classes = [type(l) for l in model.all_layers()]
    assert TransformerBlock in classes and DecoderBlock in classes
    names = [p.name for p in model.parameters()]
    assert any(n.endswith('/decoder/cross_attention/key/weights') for n in names), names
    assert all(n.startswith(model.layers[0].name + '/') for n in names)


# ------------------------------------------------------------------ training

@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_fit_lowers_the_loss(config):
    """AC-06: the composite model trained with fit (adam, 40 epochs, batches of 4, no shuffling) has a lower loss afterwards than before, in
    numpy and torch, manual and auto; the weights changed, including those of the cross-attention key and value sublayers (the context
    path is trained), and the loss is finite."""
    backend_name, mode = config
    common.setup(backend_name, mode, 'float32')
    model = build_model()
    x, y  = data()
    before = model.test_on_batch(x, y)[0]
    keys   = {n: v for n, v in common.param_values(model).items() if '/cross_attention/key/' in n or '/cross_attention/value/' in n}
    assert keys
    model.fit(x, y, batch_size = 4, epochs = 40, shuffle_data = False)
    after = model.test_on_batch(x, y)[0]
    assert np.isfinite(before) and np.isfinite(after) and after < before, (before, after)
    now = common.param_values(model)
    assert all(not np.array_equal(now[n], v) for n, v in keys.items())


@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_manual_and_auto_give_the_same_first_step_gradients(config):
    """AC-06: from the same weights, the loss and every parameter gradient of the first step (the engine of the mode, one batch) equal those
    of numpy-manual within 1e-9 (float64) in numpy-auto, torch-manual and torch-auto, for the composite model."""
    backend_name, mode = config
    x, y = data(4)
    common.setup('numpy', 'manual', 'float64')
    ref_loss, ref = engine_grads(build_model(), x, y)
    common.setup(backend_name, mode, 'float64')
    loss, grads = engine_grads(build_model(), x, y)
    assert abs(loss - ref_loss) <= 1e-9, (loss, ref_loss)
    assert sorted(grads) == sorted(ref) and grads
    for name, want in ref.items():
        common.assert_close(grads[name], want, 1e-9, name)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_in_auto_mode_a_composite_with_only_a_forward_trains(backend_name):
    """AC-06 / D2: in auto mode the gradients come from forward alone: a composite that has no backward method (only create_parameters and
    forward, defined here) holding an encoder TransformerBlock and a DecoderBlock on [x, memory] gives a gradient for every parameter, and the
    same gradients as the composite with a hand-written backward (same layer names, so the same weights) in manual mode, within 1e-9."""
    from ztlearn.dl.layers import Layer, TransformerBlock, DecoderBlock
    from ztlearn.dl.models import Sequential

    class ForwardOnly(Layer):
        def __init__(self):
            self.input_shape = (T, D)

        def create_parameters(self):
            shape = tuple(self.input_shape)
            self.encoder_layer = self.build_sublayer('encoder', TransformerBlock(HEADS), shape)
            self.decoder_layer = self.build_sublayer('decoder', DecoderBlock(HEADS, **KW), [shape, shape])

        def forward(self, inputs, training = False):
            return self.decoder_layer.forward([inputs, self.encoder_layer.forward(inputs, training)], training)

    x, y = data(4)

    def model_of(layer):
        model = Sequential(init_method = 'he_uniform')
        model.add(layer)
        model.compile(loss = 'mean_squared_error', optimizer = common.optimizer(0.02))
        for p in model.parameters():          # the same values whatever the class name: keyed by the name below the layer
            tail = p.name.split('/', 1)[1]
            rng  = np.random.RandomState(sum(map(ord, tail)))
            a    = rng.uniform(-0.6, 0.6, tuple(p.value.shape)) + (1.0 if tail.endswith('gamma') else 0.0)
            p.value[...] = common.arr(a)
        return model

    common.setup(backend_name, 'manual', 'float64')
    ref_loss, ref = engine_grads(model_of(common.composite_class()(HEADS, input_shape = (T, D), **KW)), x, y)
    common.setup(backend_name, 'auto', 'float64')
    model = model_of(ForwardOnly())
    loss, grads = engine_grads(model, x, y)
    assert abs(loss - ref_loss) <= 1e-9 and len(grads) == len(model.parameters())
    tails = lambda d: {n.split('/', 1)[1]: v for n, v in d.items()}
    assert sorted(tails(grads)) == sorted(tails(ref))
    for name, want in tails(ref).items():
        common.assert_close(tails(grads)[name], want, 1e-9, name)


# ------------------------------------------------------------------ the same context given to two blocks

@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_two_blocks_given_the_same_context_sum_to_the_finite_difference_gradient(backend_name):
    """AC-06 / section 4: two blocks A and B that are both given the same context array c, out = A([x1, c]) + B([x2, c]): the sum of the two
    context gradients that backward returns is the finite-difference gradient of sum(out * r) with respect to c (float64, relative 1e-6),
    and each block's own gradient is its own."""
    common.setup(backend_name, 'manual', 'float64')
    case = common.BLOCK_CASES['layer_causal']
    a, b = common.make_decoder(case, name = 'a', seed = 3), common.make_decoder(case, name = 'b', seed = 4)
    x1, c = common.inputs_for(case)
    x2    = common.formula_input(x1.shape, 2.2)
    r     = common.upstream_for(case)
    cs    = common.arr(c)
    a.forward([common.arr(x1), cs], True)
    b.forward([common.arr(x2), cs], True)
    ga, gb = a.backward(common.arr(r)), b.backward(common.arr(r))
    total  = common.to_np(ga[1]) + common.to_np(gb[1])
    f = lambda cv: float(np.sum((common.forward_np(a, x1, cv) + common.forward_np(b, x2, cv)) * r))
    common.assert_rel(total, common.fd_grad(f, c), 1e-6, 'sum of the context gradients')
    common.assert_rel(ga[1], common.fd_grad(lambda cv: float(np.sum(common.forward_np(a, x1, cv) * r)), c), 1e-6, 'A alone')
    common.assert_rel(gb[1], common.fd_grad(lambda cv: float(np.sum(common.forward_np(b, x2, cv) * r)), c), 1e-6, 'B alone')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_two_stacked_blocks_with_the_same_context_agree_with_finite_differences(backend_name):
    """AC-06 / section 4: stacked blocks out = B([A([x, c]), c]): backward through B and then A, with the context gradients added by the
    caller, gives grad_x and grad_c equal to finite differences (float64, relative 1e-6)."""
    common.setup(backend_name, 'manual', 'float64')
    case = common.BLOCK_CASES['rms_causal']
    case = dict(case, c = case['d'])
    a, b = common.make_decoder(case, name = 'a', seed = 3), common.make_decoder(case, name = 'b', seed = 4)
    x, c = common.inputs_for(case)
    r    = common.upstream_for(case)
    cs   = common.arr(c)
    hidden = a.forward([common.arr(x), cs], True)
    b.forward([hidden, cs], True)
    gx_b, gc_b = b.backward(common.arr(r))
    gx_a, gc_a = a.backward(gx_b)
    f = lambda xv, cv: float(np.sum(common.to_np(b.forward([common.arr(common.forward_np(a, xv, cv)), common.arr(cv)], False)) * r))
    common.assert_rel(gx_a, common.fd_grad(lambda v: f(v, c), x), 1e-6, 'grad_x')
    common.assert_rel(common.to_np(gc_a) + common.to_np(gc_b), common.fd_grad(lambda v: f(x, v), c), 1e-6, 'grad_context')


# ------------------------------------------------------------------ save and load

@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_save_and_load_weights_restore_the_outputs(backend_name, tmp_path):
    """AC-06: save_weights of a trained composite model and load_weights into a fresh model with other weights give equal outputs
    (within 1e-12) and equal parameters; the file holds an array for every parameter name (the attention weights are not saved) and no
    other array than the format marker."""
    common.setup(backend_name, 'manual', 'float64')
    model = build_model(seed = 5)
    x, y  = data()
    model.fit(x, y, batch_size = 4, epochs = 3, shuffle_data = False)
    want  = common.to_np(model.predict(x))
    path  = model.save_weights(str(tmp_path / 'weights'))
    with np.load(path, allow_pickle = False) as saved:
        keys = set(saved.files)
    names = {p.name for p in model.parameters()}
    assert names <= keys and not {k for k in keys - names if not k.startswith('__ztlearn__')}, sorted(keys ^ names)
    fresh = build_model(seed = 99)
    assert not np.allclose(common.to_np(fresh.predict(x)), want, atol = 1e-6)
    fresh.load_weights(path)
    common.assert_close(fresh.predict(x), want, 1e-12, 'predictions')
    for name, value in common.param_values(model).items():
        common.assert_close(common.param_values(fresh)[name], value, 1e-12, name)


# ------------------------------------------------------------------ nothing traced is left

@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_after_a_training_step_no_traced_value_is_found_on_any_layer(config):
    """AC-06 / section 6: after train_on_batch (and a second one) in each configuration, no layer of all_layers() (the decoder, the
    cross_attention sublayer and their Dense sublayers included) has an attribute that is a numpy-tape Variable or a torch tensor that
    requires grad or has a grad_fn, also inside list, tuple or dict attributes; no parameter value or gradient is traced either (the
    gradients are cleared after the step), and the attention weights kept for inspection are untraced."""
    backend_name, mode = config
    common.setup(backend_name, mode, 'float64')
    model = build_model()
    x, y  = data(4)
    for step in range(2):
        loss, _ = model.train_on_batch(x, y, epoch_num = 0, batch_num = step + 1, batch_size = 4)
        assert np.isfinite(loss)
        assert common.traced_values(model) == []
    from ztlearn.dl.layers import CrossAttention, DecoderBlock
    layers = [l for l in model.all_layers() if isinstance(l, (CrossAttention, DecoderBlock))]
    assert len(layers) == 2
    for layer in layers:
        assert layer.attention_weights is not None and common.is_plain(layer.attention_weights)
    decoder = [l for l in layers if isinstance(l, DecoderBlock)][0]
    assert common.is_plain(decoder.cross_attention_weights)


@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', ['cross', 'decoder'])
def test_ac06_the_input_pair_is_not_kept_as_a_list_attribute(config, kind):
    """AC-06 / section 6: after a forward pass (no step, so no release) neither layer, nor any of its sublayers, keeps the given list of two
    arrays, or a list or tuple holding one of the two arrays, as an attribute; and the attention weights kept for inspection are untraced
    (not Variables, not tensors with a graph). Run with plain arrays (manual), with tape Variables inside a record (numpy auto) and with
    tensors that require grad (torch auto)."""
    backend_name, mode = config
    B = common.setup(backend_name, mode, 'float64')
    if kind == 'cross':
        case  = common.CROSS_CASES['h2_spec']
        layer = common.make_cross(case)
    else:
        case  = common.BLOCK_CASES['layer_causal']
        layer = common.make_decoder(case, dropout = 0.2)
    x, c = common.inputs_for(case)
    if mode == 'manual':
        given = common.pair(x, c)
        layer.forward(given, True)
    elif backend_name == 'numpy':
        from ztlearn import autodiff
        given = [autodiff.Variable(np.array(x)), autodiff.Variable(np.array(c))]
        with autodiff.record(layer.parameters()):
            layer.forward(given, True)
    else:
        import torch
        given = [torch.tensor(x).requires_grad_(True), torch.tensor(c).requires_grad_(True)]
        layer.forward(given, True)
    assert common.kept_pairs(layer, given) == []
    # the weights kept for inspection are untraced copies, also straight after a traced forward pass (no release has run)
    assert common.is_plain(layer.attention_weights)
    if kind == 'decoder':
        assert common.is_plain(layer.cross_attention_weights)
