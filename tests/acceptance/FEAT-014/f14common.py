# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-014 acceptance tests. Only the public interface of the library is used. Expected values come from the spec
(section 4): the formulas of CrossAttention and DecoderBlock are written here with numpy from the layer's weights (not copied from library
code); finite differences; agreement of modes and backends; stored values taken from commit 6b848b0 (gen_stored.py). numpy is used here to
build inputs and to compare (allowed in tests); torch is imported lazily. Nothing in this file imports ztlearn at module level, so
gen_stored.py can import it under the library of 6b848b0. The sizes of the tests are the named constants below."""

import math
import os
import re
import subprocess
import sys
import zlib

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

COMMIT     = '6b848b0'
BACKENDS   = ['numpy', 'torch']
CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]
WEIGHT_SCALE = 0.6

# ------------------------------------------------------------------ sizes (spec section 8)
# CrossAttention: heads, batch, T, S, D, C and the (T, S) it is built with. C is not divisible by the head count in several cases (C maps to D)
CROSS_CASES = {
    'h1_equal'      : dict(heads = 1, n = 2, t = 4, s = 4,  d = 4,  c = 4,  built = (4, 4)),
    'h2_spec'       : dict(heads = 2, n = 3, t = 5, s = 7,  d = 8,  c = 6,  built = (5, 7)),
    'h2_other_len'  : dict(heads = 2, n = 3, t = 2, s = 11, d = 8,  c = 6,  built = (5, 7)),
    'h4_s1'         : dict(heads = 4, n = 2, t = 3, s = 1,  d = 8,  c = 5,  built = (3, 4)),
    'h2_t1'         : dict(heads = 2, n = 2, t = 1, s = 6,  d = 8,  c = 8,  built = (4, 6)),
    'h3_batch1'     : dict(heads = 3, n = 1, t = 4, s = 5,  d = 12, c = 7,  built = (6, 3)),
    'h2_t_eq_s'     : dict(heads = 2, n = 2, t = 6, s = 6,  d = 8,  c = 3,  built = (6, 6)),
    'h4_c_gt_d'     : dict(heads = 4, n = 2, t = 3, s = 5,  d = 8,  c = 13, built = (3, 5)),
}
CROSS_IDS = list(CROSS_CASES)

# DecoderBlock: heads, batch, T, S, D, C, built (T, S), normalization, causal, units, activation
BLOCK_CASES = {
    'layer_causal'   : dict(heads = 2, n = 2, t = 4, s = 5, d = 4, c = 6, built = (3, 3), norm = 'layer', causal = True,  units = None, act = 'gelu'),
    'rms_causal'     : dict(heads = 2, n = 2, t = 3, s = 4, d = 4, c = 4, built = (5, 2), norm = 'rms',   causal = True,  units = 6,    act = 'gelu'),
    'layer_noncausal': dict(heads = 2, n = 2, t = 3, s = 3, d = 4, c = 5, built = (3, 3), norm = 'layer', causal = False, units = 6,    act = 'relu'),
    'rms_h1_t1_s1'   : dict(heads = 1, n = 2, t = 1, s = 1, d = 4, c = 3, built = (2, 2), norm = 'rms',   causal = True,  units = None, act = 'gelu'),
    'layer_h4'       : dict(heads = 4, n = 1, t = 3, s = 2, d = 8, c = 5, built = (4, 4), norm = 'layer', causal = True,  units = 8,    act = 'gelu'),
}
BLOCK_IDS = list(BLOCK_CASES)


def run(cmd, timeout = 6000, extra_env = None, drop_env = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED'), cwd = None):
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = cwd or ROOT, timeout = timeout)


def pytest_cmd(targets, extra = ()):
    return [sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider'] + list(extra)


# ------------------------------------------------------------------ configuration and conversion

def need(backend_name):
    if backend_name == 'torch':
        pytest.importorskip('torch')


def setup(backend_name = 'numpy', mode = 'manual', floatx = 'float64', seed = 11):
    from ztlearn import backend as B
    need(backend_name)
    B.set_backend(backend_name)
    B.set_floatx(floatx)
    B.set_differentiation(mode)
    B.seed(seed)
    return B


def to_np(x):
    if hasattr(x, 'detach') and hasattr(x, 'cpu'):
        return np.array(x.detach().cpu().numpy(), copy = True)
    return np.array(x, copy = True)


def arr(a):
    """ a numpy array as an array of the active backend, in the active floatx """
    from ztlearn import backend as B
    return B.asarray(np.asarray(a), dtype = B.floatx())


def dtype_name(x):
    return to_np(x).dtype.name


def is_plain(a):
    """ True for a numpy array or a torch tensor with no graph; False for a numpy-tape Variable """
    from ztlearn import autodiff
    if isinstance(a, autodiff.Variable):
        return False
    if isinstance(a, np.ndarray):
        return True
    if hasattr(a, 'detach') and hasattr(a, 'requires_grad'):
        return (not a.requires_grad) and a.grad_fn is None
    return False


def assert_close(got, ref, atol, label = ''):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = 0.0, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


def assert_rel(got, ref, tol, label = ''):
    """ max |got - ref| <= tol * max(1, max |ref|): a relative tolerance on the scale of the array (floor 1, so that near-zero arrays are fine) """
    g, r = to_np(got).astype(np.float64), np.asarray(ref, dtype = np.float64)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    scale = max(1.0, float(np.max(np.abs(r)))) if r.size else 1.0
    err   = float(np.max(np.abs(g - r))) if g.size else 0.0
    assert err <= tol * scale, '{} max abs diff {:.3g} > {:g} * {:.3g}'.format(label, err, tol, scale)


def fd_grad(scalar_fn, x, h = 1e-6):
    """ central differences of scalar_fn (a function of a float64 numpy array) at x """
    x    = np.array(x, dtype = np.float64, copy = True)
    grad = np.zeros_like(x)
    flat = x.reshape(-1)
    g    = grad.reshape(-1)
    for i in range(flat.size):
        old     = flat[i]
        flat[i] = old + h
        up      = scalar_fn(x.copy())
        flat[i] = old - h
        down    = scalar_fn(x.copy())
        flat[i] = old
        g[i]    = (up - down) / (2 * h)
    return grad


# ------------------------------------------------------------------ weights and inputs from formulas

def formula_values(name, shape):
    """ 0.5 * sin(0.37 * k + phase(name)) for the flat index k = 1, 2, ...; gains (names ending in gamma) are 1 + 0.4 * that """
    size  = int(np.prod(shape))
    k     = np.arange(size, dtype = np.float64) + 1.0
    phase = (zlib.crc32(name.encode()) % 1000) / 100.0
    a     = 0.5 * np.sin(0.37 * k + phase)
    if name.endswith('gamma'):
        a = 1.0 + 0.4 * a
    return a.reshape(tuple(shape))


def formula_input(shape, phase = 0.0, scale = 1.0):
    """ scale * sin(0.53 k + phase) + 0.2 cos(1.3 k) over the flat index k """
    size = int(np.prod(shape))
    k    = np.arange(size, dtype = np.float64) + 1.0
    return (scale * np.sin(0.53 * k + phase) + 0.2 * np.cos(1.3 * k)).reshape(tuple(shape))


def set_formula(model):
    from ztlearn import backend as B
    for p in model.parameters():
        p.value[...] = B.asarray(formula_values(p.name, tuple(p.value.shape)), dtype = B.dtype(p.value))


def seed_random(model, seed = 7, scale = WEIGHT_SCALE):
    """ every parameter gets seeded numpy values keyed by its name (gains are 1 + uniform): same names, same values on any backend """
    from ztlearn import backend as B
    for p in model.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
        a   = rng.uniform(-scale, scale, tuple(p.value.shape))
        if p.name.endswith('gamma'):
            a = a + 1.0
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def param_values(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def same_values(a, b):
    return sorted(a) == sorted(b) and all(np.array_equal(a[n], b[n]) for n in a)


def short(layer, p):
    """ 'attention/query/weights' from 'lyr/attention/query/weights' """
    return p.name[len(layer.name) + 1:]


def param_arrays(layer):
    return {short(layer, p): to_np(p.value).astype(np.float64) for p in layer.parameters()}


def grad_arrays(layer):
    return {short(layer, p): (None if p.grad is None else to_np(p.grad)) for p in layer.parameters()}


def inputs_for(case, phase = 0.3):
    """ (x, context) numpy float64 arrays of a CROSS_CASES / BLOCK_CASES entry """
    x = formula_input((case['n'], case['t'], case['d']), phase, 1.2)
    c = formula_input((case['n'], case['s'], case['c']), phase + 1.7, 1.0)
    return x, c


def upstream_for(case, phase = 2.9):
    return formula_input((case['n'], case['t'], case['d']), phase, 1.0)


# ------------------------------------------------------------------ the layers

def make_cross(case, name = 'crs', seed = 7, formula = False):
    """ a built CrossAttention named `name`, weights seeded by name (or from the closed formula) """
    from ztlearn.dl.layers import CrossAttention
    layer = CrossAttention(case['heads'])
    layer.name = name
    layer.build([(case['built'][0], case['d']), (case['built'][1], case['c'])])
    set_formula(layer) if formula else seed_random(layer, seed)
    return layer


def make_decoder(case, name = 'dec', seed = 7, dropout = 0.0, causal = None, norm = None, units = 'case', formula = False):
    from ztlearn.dl.layers import DecoderBlock
    layer = DecoderBlock(case['heads'], units = case['units'] if units == 'case' else units, activation = case['act'], dropout = dropout,
                         causal = case['causal'] if causal is None else causal, normalization = norm or case['norm'])
    layer.name = name
    layer.build([(case['built'][0], case['d']), (case['built'][1], case['c'])])
    set_formula(layer) if formula else seed_random(layer, seed)
    return layer


def make_mha(heads = 2, dim = 8, built_len = 6, causal = True, rotary = False, name = 'att'):
    from ztlearn.dl.layers import MultiHeadAttention
    layer = MultiHeadAttention(heads, causal = causal, rotary = rotary)
    layer.name = name
    layer.build((built_len, dim))
    set_formula(layer)
    return layer


def make_block(heads = 2, dim = 8, built_len = 6, causal = True, rotary = False, normalization = 'layer', units = None, name = 'blk'):
    from ztlearn.dl.layers import TransformerBlock
    layer = TransformerBlock(heads, units = units, causal = causal, normalization = normalization, rotary = rotary)
    layer.name = name
    layer.build((built_len, dim))
    set_formula(layer)
    return layer


def optimizer(lr = 0.01, name = 'adam'):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = name, lr = lr)


# ------------------------------------------------------------------ numpy references of section 4

def dense_ref(x, p, name):
    """ y = x @ weights + bias over the last axis """
    return np.asarray(x, dtype = np.float64) @ p[name + '/weights'] + p[name + '/bias'].reshape(-1)


def split_heads(a, heads):
    n, t, f = a.shape
    return a.reshape(n, t, heads, f // heads).transpose(0, 2, 1, 3)


def join_heads(a):
    n, h, t, d = a.shape
    return a.transpose(0, 2, 1, 3).reshape(n, t, h * d)


def softmax_ref(scores, mask = None):
    """ softmax over the last axis; with a mask (1 = allowed) the masked entries get weight 0 """
    if mask is not None:
        scores = np.where(mask > 0, scores, -np.inf)
    e = np.exp(scores - np.max(scores, axis = -1, keepdims = True))
    return e / np.sum(e, axis = -1, keepdims = True)


def attend_ref(q, k, v, mask = None):
    """ q (N, h, T, d), k and v (N, h, S, d): A = softmax(q k^T / sqrt(d)), returns (A v, A) """
    d = q.shape[-1]
    a = softmax_ref(q @ k.transpose(0, 1, 3, 2) / math.sqrt(d), mask)
    return a @ v, a


def cross_ref(x, c, p, heads, prefix = ''):
    """ (output (N, T, D), weights (N, h, T, S)) of CrossAttention: queries from x, keys and values from the context, no mask """
    q = split_heads(dense_ref(x, p, prefix + 'query'), heads)
    k = split_heads(dense_ref(c, p, prefix + 'key'), heads)
    v = split_heads(dense_ref(c, p, prefix + 'value'), heads)
    o, a = attend_ref(q, k, v)
    return dense_ref(join_heads(o), p, prefix + 'output'), a


def mha_ref(x, p, heads, causal, prefix = ''):
    """ (output, weights) of MultiHeadAttention (self-attention, the optional causal mask) """
    q = split_heads(dense_ref(x, p, prefix + 'query'), heads)
    k = split_heads(dense_ref(x, p, prefix + 'key'), heads)
    v = split_heads(dense_ref(x, p, prefix + 'value'), heads)
    t = q.shape[2]
    o, a = attend_ref(q, k, v, np.tril(np.ones((t, t))) if causal else None)
    return dense_ref(join_heads(o), p, prefix + 'output'), a


def norm_ref(x, p, prefix, kind):
    """ LayerNormalization (eps 1e-5): gamma * (x - mu) / sqrt(var + eps) + beta; RMSNorm (eps 1e-6): gamma * x / sqrt(mean(x^2) + eps) """
    x     = np.asarray(x, dtype = np.float64)
    gamma = p[prefix + 'gamma'].reshape(-1)
    if kind == 'layer':
        mu  = np.mean(x, axis = -1, keepdims = True)
        var = np.mean((x - mu) ** 2, axis = -1, keepdims = True)
        return gamma * (x - mu) / np.sqrt(var + 1e-5) + p[prefix + 'beta'].reshape(-1)
    return gamma * x / np.sqrt(np.mean(x ** 2, axis = -1, keepdims = True) + 1e-6)


def act_ref(name, a):
    f = {'gelu': lambda v: v * 0.5 * (1.0 + math.erf(v / math.sqrt(2.0))), 'relu': lambda v: v if v > 0.0 else 0.0,
         'tanh': math.tanh}[name]
    a = np.asarray(a, dtype = np.float64)
    return np.array([f(v) for v in a.reshape(-1).tolist()], dtype = np.float64).reshape(a.shape)


def ff_ref(x, p, activation, prefix = 'feed_forward/'):
    return dense_ref(act_ref(activation, dense_ref(x, p, prefix + 'hidden')), p, prefix + 'output')


def block_ref(x, c, p, heads, causal, norm, activation, masks = None):
    """ the three lines of section 4 with numpy; masks is None or three arrays (drop_i(h) = h * mask_i); returns (y, self weights, cross weights) """
    x  = np.asarray(x, dtype = np.float64)
    m  = masks or [1.0, 1.0, 1.0]
    h, wa = mha_ref(norm_ref(x, p, 'norm_1/', norm), p, heads, causal, 'attention/')
    a  = x + h * m[0]
    h, wc = cross_ref(norm_ref(a, p, 'norm_2/', norm), np.asarray(c, dtype = np.float64), p, heads, 'cross_attention/')
    b  = a + h * m[1]
    h  = ff_ref(norm_ref(b, p, 'norm_3/', norm), p, activation)
    return b + h * m[2], wa, wc


# ------------------------------------------------------------------ passes of a two-input layer

def pair(x, c):
    return [arr(x), arr(c)]


def manual_pass(layer, x, c, r, training = True, seed = None):
    """ forward on the pair and the hand-written backward: (output, grad_x, grad_context, {short name: parameter gradient}) as numpy """
    from ztlearn import backend as B
    for p in layer.parameters():
        p.grad = None
    if seed is not None:
        B.seed(seed)
    out = to_np(layer.forward(pair(x, c), training))
    res = layer.backward(arr(r))
    assert isinstance(res, (list, tuple)) and len(res) == 2, 'backward must return [grad_x, grad_context], got {!r}'.format(type(res))
    return out, to_np(res[0]), to_np(res[1]), grad_arrays(layer)


def auto_pass(layer, x, c, r, backend_name, training = True, seed = None):
    """ gradient of sum(forward([x, c]) * r) with respect to x, c and the parameters from the automatic engine of the backend (the numpy
    tape, torch.autograd): (output, grad_x, grad_context, {short name: gradient}) as numpy """
    from ztlearn import backend as B
    for p in layer.parameters():
        p.grad = None
    if seed is not None:
        B.seed(seed)
    if backend_name == 'numpy':
        from ztlearn import autodiff
        params = layer.parameters()
        dt     = np.dtype(B.floatx())
        xv     = autodiff.Variable(np.array(x, dtype = dt, copy = True))
        cv     = autodiff.Variable(np.array(c, dtype = dt, copy = True))
        with autodiff.record(params):
            out = layer.forward([xv, cv], training)
            s   = B.sum(out * np.array(r, dtype = dt))
        autodiff.backward(s, list(params) + [xv, cv])
        result = (to_np(out.value), to_np(xv.grad), to_np(cv.grad),
                  {short(layer, p): (None if p.grad is None else to_np(p.grad)) for p in params})
        for p in params:
            p.grad = None
        return result
    import torch
    dtype     = getattr(torch, B.floatx())
    params    = layer.parameters()
    originals = [p.value for p in params]
    try:
        for p in params:
            p.value = p.value.detach().clone().requires_grad_(True)
        xt    = torch.tensor(np.array(x), dtype = dtype).requires_grad_(True)
        ct    = torch.tensor(np.array(c), dtype = dtype).requires_grad_(True)
        out   = layer.forward([xt, ct], training)
        s     = (out * torch.tensor(np.array(r), dtype = out.dtype)).sum()
        grads = torch.autograd.grad(s, [xt, ct] + [p.value for p in params], allow_unused = True)
        return (to_np(out), to_np(grads[0]), to_np(grads[1]),
                {short(layer, p): (None if g is None else to_np(g)) for p, g in zip(params, grads[2:])})
    finally:
        for p, v in zip(params, originals):
            p.value = v


def pass_for(mode, layer, x, c, r, backend_name, training = True, seed = None):
    return manual_pass(layer, x, c, r, training, seed) if mode == 'manual' else auto_pass(layer, x, c, r, backend_name, training, seed)


def forward_np(layer, x, c, training = False):
    return to_np(layer.forward(pair(x, c), training))


def fd_check(layer, x, c, r, gx, gc, pg, tol = 1e-6, training = False, label = ''):
    """ gx, gc and every parameter gradient pg against central differences of sum(forward([x, c]) * r) (float64) """
    f = lambda xv, cv: float(np.sum(forward_np(layer, xv, cv, training) * r))
    assert_rel(gx, fd_grad(lambda v: f(v, c), x), tol, label + ' grad_x vs finite differences')
    assert_rel(gc, fd_grad(lambda v: f(x, v), c), tol, label + ' grad_context vs finite differences')
    for p in layer.parameters():
        original = to_np(p.value)

        def probe(v, p = p):
            p.value[...] = arr(v)
            return f(x, c)

        num = fd_grad(probe, original)
        p.value[...] = arr(original)
        assert_rel(pg[short(layer, p)], num, tol, '{} {} vs finite differences'.format(label, p.name))


# ------------------------------------------------------------------ a composite layer defined here (spec section 8)

_COMPOSITES = {}


def composite_class():
    """ the test composite: x (N, T, D) goes through a TransformerBlock (the encoder part) to give the memory, and through a two-input layer
    (a DecoderBlock by default) as [x, memory]. Its backward adds the two gradient paths: dx = grad_x + encoder.backward(grad_memory).
    Sublayers: encoder, decoder. It takes one array, so it can be added to a Sequential. """
    if 'cls' in _COMPOSITES:
        return _COMPOSITES['cls']
    from ztlearn.dl.layers import Layer, TransformerBlock, DecoderBlock

    class EncoderDecoderProbe(Layer):
        def __init__(self, num_heads, input_shape = None, decoder = None, **kwargs):
            self.num_heads   = num_heads
            self.input_shape = input_shape
            self.decoder     = decoder
            self.kwargs      = kwargs

        def create_parameters(self):
            shape = tuple(self.input_shape)
            self.encoder_layer = self.build_sublayer('encoder', TransformerBlock(self.num_heads), shape)
            decoder = self.decoder() if self.decoder is not None else DecoderBlock(self.num_heads, **self.kwargs)
            self.decoder_layer = self.build_sublayer('decoder', decoder, [shape, tuple(self.encoder_layer.output_shape)])

        def forward(self, inputs, training = False):
            memory = self.encoder_layer.forward(inputs, training)
            return self.decoder_layer.forward([inputs, memory], training)

        def backward(self, grad):
            grad_x, grad_memory = self.decoder_layer.backward(grad)
            return grad_x + self.encoder_layer.backward(grad_memory)

    _COMPOSITES['cls'] = EncoderDecoderProbe
    return EncoderDecoderProbe


def standin_class():
    """ a two-input layer with a known hand-written backward, to check the composite on its own: y = x * c + c @ W (T = S, C = D),
    one parameter W (D, D) from the closed formula """
    if 'standin' in _COMPOSITES:
        return _COMPOSITES['standin']
    from ztlearn import backend as B
    from ztlearn.dl.layers import Layer

    class PairProduct(Layer):
        def create_parameters(self):
            d = self.input_shape[0][-1]
            self.add_parameter('weights', B.asarray(formula_values('weights', (d, d)), dtype = B.floatx()))

        @property
        def output_shape(self):
            return tuple(self.input_shape[0])

        def forward(self, inputs, training = False):
            self.x, self.c = inputs[0], inputs[1]
            return self.x * self.c + B.matmul(self.c, self.weights.value)

        def backward(self, grad):
            rows_c = B.reshape(self.c, (-1, self.c.shape[-1]))
            rows_g = B.reshape(grad, (-1, grad.shape[-1]))
            self.weights.grad = B.matmul(B.transpose(rows_c), rows_g)
            return [grad * self.c, grad * self.x + B.matmul(grad, B.transpose(self.weights.value))]

    _COMPOSITES['standin'] = PairProduct
    return PairProduct


# ------------------------------------------------------------------ traced values

def traced_values(model):
    """ names of layer attributes (all layers, sublayers included; values inside lists, tuples and dicts too) and parameter values and
    gradients that hold a traced value: a numpy-tape Variable, or a torch tensor that requires grad or has a grad_fn """
    from ztlearn import autodiff
    bad = []

    def walk(value, where):
        if isinstance(value, autodiff.Variable):
            bad.append(where)
        elif hasattr(value, 'requires_grad') and hasattr(value, 'grad_fn') and (value.requires_grad or value.grad_fn is not None):
            bad.append(where)
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                walk(item, '{}[{}]'.format(where, i))
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(item, '{}[{!r}]'.format(where, key))

    for layer in model.all_layers():
        for key, value in vars(layer).items():
            walk(value, '{}.{}'.format(layer.name, key))
    for p in model.parameters():
        walk(p.value, p.name + '.value')
        walk(p.grad, p.name + '.grad')
    return bad


def kept_pairs(layer, given):
    """ names of attributes (of the layer and every descendant) that are the given list itself, or a list or tuple that holds one of the
    given arrays (by identity): the input pair kept as a list """
    bad = []
    for sub in layer.iter_layers():
        for key, value in vars(sub).items():
            if value is given:
                bad.append('{}.{}'.format(sub.name, key))
            elif isinstance(value, (list, tuple)) and any(item is g for item in value for g in given):
                bad.append('{}.{}'.format(sub.name, key))
    return bad


# ------------------------------------------------------------------ reading files

STDLIB = set(sys.stdlib_module_names)


def read(path):
    with open(path, encoding = 'utf-8') as f:
        return f.read()


def whole_word(name):
    return re.compile(r'(?<![A-Za-z0-9_])' + name + r'(?![A-Za-z0-9_])')


# ------------------------------------------------------------------ passes of the unchanged layers and models (AC-09)

GPT_SIZES = dict(vocab_size = 5, max_length = 4, embedding_dim = 4, num_layers = 2, num_heads = 2, units = 8)
GPT_CASES = {'learned'            : dict(positional = 'learned'),
             'sinusoidal_rms'     : dict(positional = 'sinusoidal', normalization = 'rms'),
             'rotary'             : dict(positional = 'rotary'),
             'rotary_experts_tied': dict(positional = 'rotary', num_experts = 2, expert_top_k = 1, tie_weights = True)}
LAYER_CASES = ['mha_plain', 'mha_causal', 'mha_rotary_causal', 'block_layer_causal', 'block_rms_rotary', 'block_noncausal_units']
LAYER_N, LAYER_T, LAYER_D, LAYER_BUILT = 2, 5, 8, 6


def build_single(case):
    """ one of the LAYER_CASES: a built MultiHeadAttention or TransformerBlock named att / blk, weights from the closed formula """
    if case == 'mha_plain':
        return make_mha(2, LAYER_D, LAYER_BUILT, causal = False)
    if case == 'mha_causal':
        return make_mha(2, LAYER_D, LAYER_BUILT, causal = True)
    if case == 'mha_rotary_causal':
        return make_mha(2, LAYER_D, LAYER_BUILT, causal = True, rotary = True)
    if case == 'block_layer_causal':
        return make_block(2, LAYER_D, LAYER_BUILT, causal = True)
    if case == 'block_rms_rotary':
        return make_block(2, LAYER_D, LAYER_BUILT, causal = True, rotary = True, normalization = 'rms')
    return make_block(4, LAYER_D, LAYER_BUILT, causal = False, units = 12)


def single_pass(layer, x, r):
    """ forward (training) and hand-written backward of a one-input layer: (output, input gradient, {short name: parameter gradient}) """
    for p in layer.parameters():
        p.grad = None
    out = to_np(layer.forward(arr(x), True))
    dx  = to_np(layer.backward(arr(r)))
    return out, dx, grad_arrays(layer)


def gpt_tokens(vocab, length, n = 3):
    x = [[(3 * i + 2 * t + 1) % vocab for t in range(length)] for i in range(n)]
    y = [[(4 * i + 3 * t + 2) % vocab for t in range(length)] for i in range(n)]
    return x, y


def int_grads(model, x, y):
    """ (loss, {parameter name: gradient}) of the engine of the active mode for one batch of integer tokens and labels """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine = get_engine()
    data   = B.asarray(np.array(x), dtype = B.floatx())
    label  = B.asarray(np.array(y), dtype = model.objective.label_dtype or B.floatx())
    loss, _ = engine.gradients(model, model.objective, data, label)
    grads  = {p.name: to_np(p.grad) for p in model.parameters() if p.trainable and p.grad is not None}
    for p in model.parameters():
        p.grad = None
    engine.release(model)
    return float(loss), grads
