# -*- coding: utf-8 -*-
"""FEAT-001 AC-11: the error cases of specification section 9."""

import pytest

import f1common as common


def make_parent(script):
    """ a Layer subclass whose create_parameters runs script(parent): build_sublayer is called from there, as in the contract """
    from ztlearn.dl.layers import Layer

    class Parent(Layer):
        def create_parameters(self):
            script(self)

        def forward(self, inputs, training = False):
            return inputs

    parent = Parent()
    parent.name = 'parent_1'
    return parent


# ------------------------------------------------------------------ construction

@pytest.mark.parametrize('cls_name', ['Stack', 'Residual'])
def test_ac11_container_without_a_layer_is_a_value_error_at_construction(cls_name):
    """AC-11: Stack() / Residual() with no layer raises ValueError at construction, naming the layer."""
    from ztlearn.dl import layers
    with pytest.raises(ValueError) as info:
        getattr(layers, cls_name)()
    assert cls_name.lower() in str(info.value).lower()


@pytest.mark.parametrize('cls_name', ['Stack', 'Residual'])
@pytest.mark.parametrize('bad', [3, 'dense', None, object(), [1, 2]])
def test_ac11_non_layer_argument_is_a_type_error(cls_name, bad):
    """AC-11: an argument that is not a Layer raises TypeError at construction (and not ValueError)."""
    from ztlearn.dl import layers
    with pytest.raises(TypeError):
        getattr(layers, cls_name)(layers.Dense(2, input_shape = (2,)), bad)


@pytest.mark.parametrize('cls_name', ['Stack', 'Residual'])
def test_ac11_a_list_of_layers_is_not_accepted(cls_name):
    """AC-11 (section 15): layers are positional arguments; a list of layers is a non-Layer argument, TypeError."""
    from ztlearn.dl import layers
    with pytest.raises(TypeError):
        getattr(layers, cls_name)([layers.Dense(2, input_shape = (2,))])


# ------------------------------------------------------------------ build

def test_ac11_residual_shape_mismatch_names_the_layer_and_both_shapes():
    """AC-11: a Residual whose chain output shape differs from its input shape raises ValueError at build, naming the layer and giving both shapes."""
    from ztlearn.dl.layers import Residual, Dense
    common.setup()
    res = Residual(Dense(5))
    res.name = 'res_x'
    with pytest.raises(ValueError) as info:
        res.build((8,))
    message = str(info.value)
    assert 'res_x' in message and '(8,)' in message and '(5,)' in message
    assert res.sublayers() == [] and res.parameters() == []


def test_ac11_failed_residual_inside_add_leaves_the_model_unchanged():
    """AC-11: after a failed Residual build inside Sequential.add, the model has no new layer and no new parameter."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Residual, Stack
    common.setup()
    model = Sequential()
    model.add(Dense(8, input_shape = (8,)))
    names_before  = [p.name for p in model.parameters()]
    layers_before = list(model.layers)
    with pytest.raises(ValueError) as info:
        model.add(Residual(Dense(8, activation = 'relu'), Dense(5)))
    assert 'residual_1' in str(info.value)
    assert model.layers == layers_before and len(model.all_layers()) == 1
    assert [p.name for p in model.parameters()] == names_before
    # the model is still usable: the next add gets the name the failed layer would have had
    model.add(Residual(Dense(8)))
    assert model.layers[-1].name == 'residual_1'
    assert [p.name for p in model.parameters()] == names_before + ['residual_1/dense_1/weights', 'residual_1/dense_1/bias']


def test_ac11_failed_nested_build_leaves_the_model_without_the_inner_failure():
    """AC-11: a mismatch deep inside (Residual in a Stack) also raises ValueError and registers nothing in the model."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Residual, Stack
    common.setup()
    model = Sequential()
    model.add(Dense(8, input_shape = (8,)))
    with pytest.raises(ValueError):
        model.add(Stack(Dense(4), Residual(Dense(3))))
    assert len(model.layers) == 1 and len(model.parameters()) == 2


@pytest.mark.parametrize('cls_name', ['Stack', 'Residual'])
def test_ac11_no_input_shape_is_a_value_error_naming_the_layer(cls_name):
    """AC-11: no input shape from build, the container or its first child raises ValueError at build with the message of resolve_input_shape."""
    from ztlearn.dl import layers
    container = getattr(layers, cls_name)(layers.Dense(3))
    container.name = 'cont_y'
    with pytest.raises(ValueError) as info:
        container.build()
    assert 'cont_y' in str(info.value) and 'input shape' in str(info.value)


def test_ac11_first_container_in_a_model_without_input_shape_is_a_value_error_and_adds_nothing():
    """AC-11: Sequential.add of a container with no input shape anywhere raises ValueError and the model stays empty."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Residual, Dense
    common.setup()
    model = Sequential()
    with pytest.raises(ValueError) as info:
        model.add(Residual(Dense(3)))
    assert 'input shape' in str(info.value) and model.layers == [] and model.parameters() == []


# ------------------------------------------------------------------ build_sublayer

@pytest.mark.parametrize('short_name', ['', 'a/b', '/x', 'x/', '__hidden', '__'])
def test_ac11_build_sublayer_rejects_bad_short_names(short_name):
    """AC-11: build_sublayer with a short_name that is empty, contains '/', or starts with '__' raises ValueError naming the layer; the layer is not registered."""
    from ztlearn.dl.layers import Dense
    common.setup()
    child = Dense(4)
    parent = make_parent(lambda self: self.build_sublayer(short_name, child, (4,)))
    with pytest.raises(ValueError) as info:
        parent.build((4,))
    assert 'parent_1' in str(info.value)
    assert child not in parent.sublayers() and parent.parameters() == []


def test_ac11_build_sublayer_rejects_a_name_already_used_by_a_sibling():
    """AC-11: build_sublayer with a short_name already used by a sibling raises ValueError naming the layer; the first sublayer stays and the second is not registered."""
    from ztlearn.dl.layers import Dense
    common.setup()
    first, second = Dense(4), Dense(4)

    def script(self):
        self.build_sublayer('same', first, (4,))
        self.build_sublayer('same', second, (4,))

    parent = make_parent(script)
    with pytest.raises(ValueError) as info:
        parent.build((4,))
    assert 'parent_1' in str(info.value) and 'same' in str(info.value)
    assert second not in parent.sublayers()


def test_ac11_build_sublayer_valid_call_registers_names_and_returns_the_layer():
    """AC-11 (control, 4.1): a valid call names the layer '<parent>/<short_name>', builds it, registers it and returns it."""
    from ztlearn.dl.layers import Dense
    common.setup()
    child = Dense(3)
    seen  = {}

    def script(self):
        seen['returned'] = self.build_sublayer('first', child, (4,))

    parent = make_parent(script)
    parent.build((4,))
    assert seen['returned'] is child and child.name == 'parent_1/first'
    assert parent.sublayers() == [child] and [p.name for p in parent.parameters()] == ['parent_1/first/weights', 'parent_1/first/bias']
    assert child.weights.value.shape == (4, 3)


def test_ac11_build_sublayer_rejects_a_layer_that_already_belongs_to_another_layer():
    """AC-11: build_sublayer with a layer that is already a sublayer of another layer raises ValueError naming the layer."""
    from ztlearn.dl.layers import Dense
    common.setup()
    child  = Dense(4)
    owner  = make_parent(lambda self: self.build_sublayer('mine', child, (4,)))
    owner.build((4,))
    thief  = make_parent(lambda self: self.build_sublayer('stolen', child, (4,)))
    thief.name = 'thief_1'
    with pytest.raises(ValueError) as info:
        thief.build((4,))
    assert 'thief_1' in str(info.value)
    assert owner.sublayers() == [child] and child.name == 'parent_1/mine' and thief.sublayers() == []


@pytest.mark.parametrize('cls_name', ['Stack', 'Residual'])
def test_ac11_the_same_instance_twice_in_one_container_is_a_value_error(cls_name):
    """AC-11: the same instance passed twice to one container raises ValueError (at construction or at build), naming the layer."""
    from ztlearn.dl import layers
    common.setup()
    dense = layers.Dense(4)
    with pytest.raises(ValueError) as info:
        container = getattr(layers, cls_name)(dense, dense)
        container.name = 'twice_1'
        container.build((4,))
    assert cls_name.lower() in str(info.value).lower() or 'twice_1' in str(info.value)


@pytest.mark.parametrize('cls_name', ['Stack', 'Residual'])
def test_ac11_one_instance_in_two_containers_is_a_value_error(cls_name):
    """AC-11: a layer instance used by a second container after the first one was built raises ValueError."""
    from ztlearn.dl import layers
    common.setup()
    dense = layers.Dense(4)
    first = getattr(layers, cls_name)(dense)
    first.build((4,))
    with pytest.raises(ValueError):
        second = getattr(layers, cls_name)(dense)
        second.build((4,))
    assert first.sublayers() == [dense]


def test_ac11_build_sublayer_rejects_a_layer_with_an_activation_shorthand():
    """AC-11: build_sublayer called directly with a layer whose layer_activation is not None raises ValueError naming the layer; nothing is registered."""
    from ztlearn.dl.layers import Dense
    common.setup()
    child = Dense(4, activation = 'relu')
    parent = make_parent(lambda self: self.build_sublayer('first', child, (4,)))
    with pytest.raises(ValueError) as info:
        parent.build((4,))
    assert 'parent_1' in str(info.value)
    assert parent.sublayers() == [] and parent.parameters() == []


def test_ac11_a_layer_without_activation_attribute_is_accepted():
    """AC-11 (control): a layer whose layer_activation is None (Dense(4)) or that has none (Dropout) is accepted by build_sublayer."""
    from ztlearn.dl.layers import Dense, Dropout
    common.setup()
    parent = make_parent(lambda self: (self.build_sublayer('a', Dense(4), (4,)), self.build_sublayer('b', Dropout(0.5), (4,))))
    parent.build((4,))
    assert [c.name for c in parent.sublayers()] == ['parent_1/a', 'parent_1/b']
