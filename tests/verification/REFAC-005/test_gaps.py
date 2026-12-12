import numpy as np, pytest
from ztlearn import backend as B
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense, BatchNormalization

def build():
    m = Sequential(); m.add(Dense(5, activation='relu', input_shape=(4,))); m.add(BatchNormalization()); m.add(Dense(2))
    m.compile(loss='categorical_crossentropy', optimizer='adam'); return m

def test_bn_buffer_wrong_shape_atomic(tmp_path):
    a = build(); x = np.random.rand(8,4).astype('float32'); y = np.eye(2)[np.random.randint(0,2,8)]
    a.train_on_batch(x, y)
    p = a.save_weights(str(tmp_path/'a'))
    d = dict(np.load(p)); k = [k for k in d if k.endswith('running_mean')][0]; d[k] = np.zeros(9, 'float32')
    np.savez(tmp_path/'bad.npz', **d)
    b = build(); b.train_on_batch(x, y)
    before = [q.value.copy() for q in b.parameters()]
    with pytest.raises(ValueError, match='running_mean'):
        b.load_weights(str(tmp_path/'bad.npz'))
    assert all(np.array_equal(u, q.value) for u, q in zip(before, b.parameters()))

def test_resume_roundtrip_state_dtype(tmp_path):
    a = build(); x = np.random.rand(8,4).astype('float32'); y = np.eye(2)[np.random.randint(0,2,8)]
    a.train_on_batch(x, y); p = a.save_weights(str(tmp_path/'o'), optimizer=True)
    b = build(); b.load_weights(p, optimizer=True)
    sa, sb = a.optimizer.state_dict(), b.optimizer.state_dict()
    for n in sa['parameters']:
        assert sa['parameters'][n]['t'] == sb['parameters'][n]['t']
        for k in sa['parameters'][n]['state']:
            assert sa['parameters'][n]['state'][k].dtype == sb['parameters'][n]['state'][k].dtype
