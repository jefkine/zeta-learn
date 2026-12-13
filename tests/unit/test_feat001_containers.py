import numpy as np
import pytest

from gradcheck import tensor, to_np

from ztlearn import backend as B
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Layer, Dense, Dropout, Activation, Stack, Residual


def set_weights(layer, seed = 0):
    rng = np.random.RandomState(seed)
    for parameter in layer.parameters():
        parameter.value = tensor(rng.uniform(-1, 1, tuple(B.shape(parameter.value))) * 0.5)


def make_residual():
    layer = Residual(Dense(4, activation = 'relu'), Dense(4))
    layer.name = 'residual_1'
    layer.build((4,))
    set_weights(layer)
    return layer


def test_children_and_parameter_names_follow_the_naming_rule():
    layer = make_residual()
    assert [l.name for l in layer.iter_layers()] == ['residual_1', 'residual_1/dense_1', 'residual_1/activation_1', 'residual_1/dense_2']
    assert [p.name for p in layer.parameters()] == ['residual_1/dense_1/weights', 'residual_1/dense_1/bias',
                                                    'residual_1/dense_2/weights', 'residual_1/dense_2/bias']
    assert Dense(3).sublayers() == []


def test_residual_forward_is_input_plus_chain_by_hand():
    layer = make_residual()
    x     = np.random.RandomState(1).randn(3, 4)
    w1, b1, w2, b2 = [to_np(p.value) for p in layer.parameters()]
    expected = x + np.maximum(x @ w1 + b1, 0.) @ w2 + b2
    assert np.allclose(to_np(layer.forward(tensor(x))), expected)


def test_residual_backward_is_grad_plus_chain_gradient_by_hand():
    layer = make_residual()
    rng   = np.random.RandomState(2)
    x, g  = rng.randn(3, 4), rng.randn(3, 4)
    w1, b1, w2, b2 = [to_np(p.value) for p in layer.parameters()]
    layer.forward(tensor(x))
    got = to_np(layer.backward(tensor(g)))
    hidden_grad = (g @ w2.T) * ((x @ w1 + b1) > 0)
    assert np.allclose(got, g + hidden_grad @ w1.T)
    assert np.allclose(to_np(layer.parameters()[2].grad), np.maximum(x @ w1 + b1, 0.).T @ g)


def test_stack_output_shape_is_the_last_child_and_residual_keeps_input_shape():
    stack = Stack(Dense(5), Dense(2))
    stack.name = 'stack_1'
    stack.build((3,))
    assert stack.output_shape == (2,)
    assert make_residual().output_shape == (4,)


def test_trainable_reaches_every_descendant_and_parameter():
    outer = Residual(Stack(Dense(4)), Dropout(0.0))
    outer.name = 'residual_1'
    outer.build((4,))
    outer.trainable = False
    assert all(not l.trainable for l in outer.iter_layers())
    assert all(not p.trainable for p in outer.parameters())
    outer.trainable = True
    assert all(p.trainable for p in outer.parameters())


def test_build_twice_gives_fresh_objects_and_no_duplicates():
    layer = make_residual()
    first = layer.parameters()
    layer.build((4,))
    assert len(layer.parameters()) == 4 and len(layer.sublayers()) == 3
    assert all(a is not b for a, b in zip(first, layer.parameters()))


def test_failed_build_leaves_nothing_registered():
    layer = Residual(Dense(3))
    layer.name = 'res_x'
    with pytest.raises(ValueError, match = 'res_x'):
        layer.build((4,))
    assert layer.sublayers() == [] and layer.parameters() == []


def test_constructor_errors():
    with pytest.raises(ValueError):
        Stack()
    with pytest.raises(TypeError):
        Residual(Dense(2, input_shape = (2,)), 'dense')


def test_build_sublayer_refuses_activation_shorthand_and_bad_names():
    class Parent(Layer):
        def create_parameters(self):
            self.build_sublayer(self.arguments[0], self.arguments[1], (4,))

        def forward(self, inputs, training = False):
            return inputs

    for short_name, child in [('a', Dense(4, activation = 'relu')), ('', Dense(4)), ('a/b', Dense(4)), ('__x', Dense(4))]:
        parent = Parent()
        parent.name, parent.arguments = 'parent_1', (short_name, child)
        with pytest.raises(ValueError, match = 'parent_1'):
            parent.build((4,))
        assert parent.sublayers() == []


def test_model_init_method_reaches_nested_layers_and_nested_names_are_unique():
    model = Sequential(init_method = 'glorot_uniform')
    model.add(Dense(4, input_shape = (4,)))
    model.add(Residual(Stack(Dense(4, activation = 'tanh'))))
    model.add(Residual(Dense(4)))
    model.compile(loss = 'mean_squared_error', optimizer = 'sgd')
    dense_layers = [l for l in model.all_layers() if isinstance(l, Dense)]
    assert len(dense_layers) == 3 and all(l.weight_initializer == 'glorot_uniform' for l in dense_layers)
    assert [l.name for l in model.all_layers() if type(l) is Stack] == ['residual_1/stack_1']


def test_save_and_load_nested_weights_and_optimizer_state(tmp_path):
    def build():
        model = Sequential()
        model.add(Dense(4, input_shape = (4,)))
        model.add(Residual(Dense(4, activation = 'relu'), Dense(4)))
        model.compile(loss = 'mean_squared_error', optimizer = 'adam')
        return model
    rng   = np.random.RandomState(3)
    x, y  = rng.randn(5, 4), rng.randn(5, 4)
    model = build()
    model.train_on_batch(x, y)
    path  = model.save_weights(str(tmp_path / 'w'), optimizer = True)
    with np.load(path, allow_pickle = False) as saved:
        keys = set(saved.files)
    assert 'residual_1/dense_2/weights' in keys and '__optimizer__/residual_1/dense_2/weights/t' in keys
    fresh = build()
    fresh.load_weights(path, optimizer = True)
    assert np.array_equal(to_np(fresh.predict(x)), to_np(model.predict(x)))


def test_manual_mode_without_backward_names_the_child():
    class Scale(Layer):
        def create_parameters(self):
            self.add_parameter('w', B.ones((1, self.input_shape[0])))

        def forward(self, inputs, training = False):
            return inputs * self.w.value

    model = Sequential()
    model.add(Dense(4, input_shape = (4,)))
    model.add(Residual(Scale()))
    model.compile(loss = 'mean_squared_error', optimizer = 'sgd')
    x = np.random.RandomState(4).randn(3, 4)
    if B.get_differentiation() == 'manual':
        with pytest.raises(NotImplementedError, match = 'residual_1/scale_1'):
            model.train_on_batch(x, x)


def test_rebuild_keeps_given_instances_and_resets_their_parameters():
    first, second = Dense(4), Dense(4)
    layer = Residual(first, Activation('relu'), second)
    layer.name = 'residual_1'
    layer.build((4,))
    old = layer.parameters()
    layer.build((4,))
    assert layer.sublayers() == [first, layer.sublayers()[1], second]
    assert layer.sublayers()[1] is not None and len(layer.parameters()) == 4
    assert all(a is not b for a, b in zip(old, layer.parameters()))
    assert first.name == 'residual_1/dense_1' and second.name == 'residual_1/dense_2'
