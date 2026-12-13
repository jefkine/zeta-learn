# -*- coding: utf-8 -*-
"""FEAT-001 AC-01: names and structure of composite layers (specification 4.1, 4.2, 4.3 and the edge cases of section 8)."""

import pytest

import f1common as common


def names(model):
    return [(l.name, type(l).__name__) for l in model.all_layers()]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac01_m1_names_classes_and_depth_first_order(backend_name):
    """AC-01: for M1, all_layers() gives the names and classes of 4.2 in depth-first order (parents before children)."""
    common.need(backend_name)
    common.setup(backend_name)
    model = common.build_model('m1')
    assert names(model) == common.M1_ALL
    assert [l.name for l in model.layers] == ['dense_1', 'residual_1', 'residual_2', 'dense_2', 'activation_1']


def test_ac01_m2_names_and_classes():
    """AC-01: for M2 (BatchNormalization inside a Residual) all_layers() follows the same naming rule."""
    common.setup()
    model = common.build_model('m2')
    assert names(model) == common.M2_ALL


def test_ac01_parameter_names_unique_in_order_and_each_object_once():
    """AC-01: parameters() names are unique, in the order of 4.1 (own first, then sublayers in registration order), each object once."""
    common.setup()
    model = common.build_model('m1')
    params = model.parameters()
    assert [p.name for p in params] == common.M1_PARAMS
    assert len({id(p) for p in params}) == len(params)
    top = [p for layer in model.layers for p in layer.parameters()]
    assert [id(p) for p in top] == [id(p) for p in params]
    # a composite answers for its descendants
    assert [p.name for p in common.find(model, 'residual_1').parameters()] == [
        'residual_1/dense_1/weights', 'residual_1/dense_1/bias', 'residual_1/dense_2/weights', 'residual_1/dense_2/bias']
    assert [p.name for p in common.find(model, 'residual_2').parameters()] == [
        'residual_2/stack_1/dense_1/weights', 'residual_2/stack_1/dense_1/bias']


def test_ac01_m2_parameter_names_in_order():
    """AC-01: parameter names of M2, BatchNormalization gamma and beta included, in order."""
    common.setup()
    assert [p.name for p in common.build_model('m2').parameters()] == common.M2_PARAMS


def test_ac01_specification_example_children_and_parameters():
    """AC-01 (4.2 example): the first Residual(Dense(8, activation = 'relu'), Dense(8)) in a model has the three children and four parameters of the spec."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Residual
    common.setup()
    model = Sequential()
    model.add(Dense(8, input_shape = (8,)))
    model.add(Residual(Dense(8, activation = 'relu'), Dense(8)))
    layer = model.layers[1]
    assert layer.name == 'residual_1'
    assert [c.name for c in layer.sublayers()] == ['residual_1/dense_1', 'residual_1/activation_1', 'residual_1/dense_2']
    assert [p.name for p in layer.parameters()] == ['residual_1/dense_1/weights', 'residual_1/dense_1/bias',
                                                     'residual_1/dense_2/weights', 'residual_1/dense_2/bias']
    assert layer.output_shape == (8,)
    assert len(model.layers) == 2


def test_ac01_sublayers_of_a_leaf_is_empty_and_iter_layers_of_a_leaf_is_itself():
    """AC-01: sublayers() of a leaf is []; iter_layers() of a leaf is [leaf]."""
    from ztlearn.dl.layers import Dense, Activation, BatchNormalization
    common.setup()
    for leaf in (Dense(3, input_shape = (4,)), Activation('relu'), BatchNormalization()):
        assert leaf.sublayers() == []
    dense = Dense(3, input_shape = (4,))
    dense.build()
    assert dense.sublayers() == []
    assert dense.iter_layers() == [dense]


def test_ac01_iter_layers_is_depth_first_parents_before_children():
    """AC-01 (4.1): iter_layers() lists the layer, then every descendant depth first, parents before children, siblings in registration order."""
    common.setup()
    model = common.build_model('m1')
    outer = common.find(model, 'residual_2')
    assert [l.name for l in outer.iter_layers()] == ['residual_2', 'residual_2/stack_1', 'residual_2/stack_1/dense_1',
                                                      'residual_2/stack_1/activation_1', 'residual_2/dropout_1']
    assert outer.iter_layers()[0] is outer
    assert [l.name for l in outer.sublayers()] == ['residual_2/stack_1', 'residual_2/dropout_1']
    assert outer.sublayers()[0].sublayers()[0] is common.find(model, 'residual_2/stack_1/dense_1')


def test_ac01_container_output_shapes():
    """AC-01: Residual.output_shape is its input shape; Stack.output_shape is the last child's output shape."""
    common.setup()
    model = common.build_model('m1')
    for name in ('residual_1', 'residual_2', 'residual_2/stack_1'):
        assert common.find(model, name).output_shape == (8,), name
    assert model.layers[-1].output_shape == (3,)
    assert common.find(model, 'residual_1').input_shape == (8,)
    model2 = common.build_model('m2')
    assert common.find(model2, 'residual_1').output_shape == (2, 6, 6)


def test_ac01_stack_output_shape_is_the_last_childs():
    """AC-01: Stack(Dense(5), Dense(4)) built from (7,) has output_shape (4,); the second child is built from (5,)."""
    from ztlearn.dl.layers import Stack, Dense
    common.setup()
    stack = Stack(Dense(5), Dense(4))
    stack.build((7,))
    assert stack.output_shape == (4,)
    first, second = stack.sublayers()
    assert first.weights.value.shape == (7, 5) and second.weights.value.shape == (5, 4)


def test_ac01_compile_succeeds_on_m1_and_m2():
    """AC-01: compile succeeds (parameter names unique) for M1 and M2."""
    common.setup()
    for kind in ('m1', 'm2'):
        model = common.build_model(kind, compile_model = False)
        model.compile(loss = 'categorical_crossentropy', optimizer = common.optimizer())
        assert model.optimizer is not None


def test_ac01_layer_names_for_summary():
    """AC-01 (4.2): layer_name is 'Stack' / 'Residual'; summary() shows a composite as one row whose parameter count includes its descendants."""
    from ztlearn.dl.layers import Stack, Dense
    common.setup()
    assert Stack(Dense(2, input_shape = (2,))).layer_name == 'Stack'
    model = common.build_model('m1')
    assert model.layers[1].layer_name == 'Residual'
    assert model.layers[2].layer_name == 'Residual'
    text = str(model)
    assert text.count('Residual') == 2
    assert 'residual_1/dense_1' not in text
    total = sum(int(p.value.size) for p in model.parameters())
    assert 'TOTAL PARAMETERS: {:,}'.format(total) in text
    row = [line for line in text.splitlines() if 'Residual' in line][0]
    assert '{:,}'.format(8 * 8 + 8 + 8 * 8 + 8) in row


def test_ac01_two_containers_of_one_class_have_unique_names():
    """AC-01 (section 8): two Residual and two Stack in one model give unique layer and parameter names."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Residual, Stack
    common.setup()
    model = Sequential()
    model.add(Dense(4, input_shape = (4,)))
    model.add(Stack(Dense(4), Dense(4)))
    model.add(Stack(Dense(4), Dense(4)))
    model.add(Residual(Dense(4)))
    model.add(Residual(Dense(4)))
    model.compile(loss = 'categorical_crossentropy', optimizer = common.optimizer())
    all_names = [l.name for l in model.all_layers()]
    assert len(set(all_names)) == len(all_names)
    assert 'stack_2/dense_2' in all_names and 'residual_2/dense_1' in all_names
    pnames = [p.name for p in model.parameters()]
    assert len(set(pnames)) == len(pnames)


def test_ac01_two_submodels_with_different_prefixes_combine_without_duplicates():
    """AC-01 (section 8): two sub-models with different layer_prefix values holding containers have disjoint parameter names."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Residual
    common.setup()
    models = []
    for prefix in ('a_', 'b_'):
        sub = Sequential(layer_prefix = prefix)
        sub.add(Dense(4, input_shape = (4,)))
        sub.add(Residual(Dense(4)))
        models.append(sub)
    combined = Sequential()
    combined.layers = models[0].layers + models[1].layers
    names_ = [p.name for p in combined.parameters()]
    assert len(set(names_)) == len(names_) == 8
    assert 'a_residual_1/dense_1/weights' in names_ and 'b_residual_1/dense_1/weights' in names_
    assert len({l.name for l in combined.all_layers()}) == len(combined.all_layers())
    combined.compile(loss = 'categorical_crossentropy', optimizer = common.optimizer())


def test_ac01_three_deep_nesting_names():
    """AC-01 (section 8): Residual in Stack in Residual has the full path as name, to any depth."""
    from ztlearn.dl.layers import Stack, Residual, Dense
    common.setup()
    outer = Residual(Stack(Residual(Dense(4, activation = 'tanh'), Dense(4)), Dense(4)))
    outer.name = 'outer'
    outer.build((4,))
    assert [l.name for l in outer.iter_layers()] == [
        'outer', 'outer/stack_1', 'outer/stack_1/residual_1', 'outer/stack_1/residual_1/dense_1',
        'outer/stack_1/residual_1/activation_1', 'outer/stack_1/residual_1/dense_2', 'outer/stack_1/dense_1']
    assert [p.name for p in outer.parameters()] == [
        'outer/stack_1/residual_1/dense_1/weights', 'outer/stack_1/residual_1/dense_1/bias',
        'outer/stack_1/residual_1/dense_2/weights', 'outer/stack_1/residual_1/dense_2/bias',
        'outer/stack_1/dense_1/weights', 'outer/stack_1/dense_1/bias']


def test_ac01_container_with_one_layer_and_with_parameter_free_layers():
    """AC-01 (section 8): a container holding one layer, and one holding only Dropout / Activation (no parameters)."""
    from ztlearn.dl.layers import Stack, Residual, Dense, Dropout, Activation
    common.setup()
    one = Stack(Dense(3))
    one.build((5,))
    assert [l.name for l in one.sublayers()] == ['stack/dense_1'] and one.output_shape == (3,)
    free = Residual(Activation('relu'), Dropout(0.0))
    free.name = 'free'
    free.build((5,))
    assert [l.name for l in free.sublayers()] == ['free/activation_1', 'free/dropout_1']
    assert free.parameters() == [] and free.output_shape == (5,)


def test_ac01_input_shape_resolution_order():
    """AC-01 (4.2): the container's input shape is the shape given to build, else the container's input_shape, else the first child's own input_shape."""
    from ztlearn.dl.layers import Stack, Dense
    common.setup()
    given = Stack(Dense(4, input_shape = (9,)), input_shape = (7,))
    given.build((5,))
    assert given.sublayers()[0].weights.value.shape == (5, 4)
    container = Stack(Dense(4, input_shape = (9,)), input_shape = (7,))
    container.build()
    assert container.sublayers()[0].weights.value.shape == (7, 4)
    child = Stack(Dense(4, input_shape = (9,)))
    child.build()
    assert child.sublayers()[0].weights.value.shape == (9, 4)


def test_ac01_container_first_in_a_model_with_the_shape_on_the_container_or_on_the_first_child():
    """AC-01 (section 8): a container as the first layer of a model, with the input shape on the container and with it on the first child."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Residual, Dense
    common.setup()
    for container in (Residual(Dense(4), input_shape = (4,)), Residual(Dense(4, input_shape = (4,)))):
        model = Sequential()
        model.add(container)
        assert model.layers[0].name == 'residual_1'
        assert [p.name for p in model.parameters()] == ['residual_1/dense_1/weights', 'residual_1/dense_1/bias']
        assert model.layers[0].output_shape == (4,)


def test_ac01_building_twice_gives_fresh_parameters_and_no_duplicates():
    """AC-01 (section 8, 4.1): building a composite twice gives fresh parameters and no duplicate sublayers or parameters."""
    from ztlearn.dl.layers import Residual, Dense
    common.setup()
    res = Residual(Dense(4, activation = 'relu'), Dense(4))
    res.build((4,))
    first_params = res.parameters()
    res.build((4,))
    assert len(res.parameters()) == 4 and len(res.sublayers()) == 3
    assert len({id(p) for p in res.parameters()}) == 4
    assert all(a is not b for a, b in zip(first_params, res.parameters()))
    assert [p.name for p in res.parameters()] == [p.name for p in first_params]


def test_ac01_second_build_keeps_the_layer_instances_that_were_passed_in():
    """AC-01 (section 15, correction 2 of 2): after a second build the non-Activation sublayers are the
    instances given to the constructor."""
    from ztlearn.dl.layers import Residual, Dense
    common.setup()
    d1, d2 = Dense(4, activation = 'relu'), Dense(4)
    res = Residual(d1, d2)
    res.build((4,))
    assert res.sublayers()[0] is d1 and res.sublayers()[2] is d2
    res.build((4,))
    assert len(res.sublayers()) == 3
    assert res.sublayers()[0] is d1 and res.sublayers()[2] is d2


def test_ac01_all_layers_of_a_flat_model_is_the_layers():
    """AC-01 (4.3): all_layers() of a model without composites is its layers, in order."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    common.setup()
    model = Sequential()
    model.add(Dense(4, activation = 'relu', input_shape = (3,)))
    model.add(Dense(2, activation = 'softmax'))
    assert model.all_layers() == model.layers
    assert [l.name for l in model.all_layers()] == ['dense_1', 'activation_1', 'dense_2', 'activation_2']
