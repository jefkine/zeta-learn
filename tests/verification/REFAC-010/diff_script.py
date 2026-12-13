import sys, json, numpy as np
from ztlearn.dl.layers import RNN, GRU, LSTM
out = {}
rng = np.random.default_rng(12345)
for kind in ('rnn', 'gru', 'lstm'):
    for act in (None, 'relu', 'sigmoid', 'softmax') if kind == 'rnn' else (None, 'relu'):
        for trunc in ((1, 2, 3, 12, 40) if kind == 'rnn' else (None,)):
            for (b, T, d, h) in ((2, 6, 3, 9), (5, 11, 8, 2), (1, 2, 1, 1)):
                try:
                    kw = dict(activation = act)
                    if trunc is not None: kw['bptt_truncate'] = trunc
                    L = {'rnn': RNN, 'gru': GRU, 'lstm': LSTM}[kind](h, input_shape = (T, d), **kw)
                    L.build((T, d))
                    for p in L.parameters():
                        p.value = rng.normal(scale = .5, size = p.value.shape).astype(np.float64)
                    x = rng.normal(size = (b, T, d)); g = rng.normal(size = (b, T, d))
                    y = L.forward(x, True); dx = L.backward(g)
                    key = '%s|%s|%s|%s' % (kind, act, trunc, (b, T, d, h))
                    out[key] = [np.asarray(y).tolist(), np.asarray(dx).tolist()] + [np.asarray(p.grad).tolist() for p in L.parameters()]
                except Exception as e:
                    out['%s|%s|%s|%s' % (kind, act, trunc, (b, T, d, h))] = 'ERR ' + type(e).__name__ + str(e)[:80]
json.dump(out, open(sys.argv[1], 'w'))
