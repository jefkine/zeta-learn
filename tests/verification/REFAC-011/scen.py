# prints JSON of tokens and next draws for many scenarios; run under any tree via PYTHONPATH
import sys, json, zlib
import numpy as np
backend, diff, floatx = sys.argv[1], sys.argv[2], sys.argv[3]
from ztlearn import backend as B
B.set_backend(backend); B.set_floatx(floatx); B.set_differentiation(diff)
from ztlearn.dl.models import GPT, Transformer


def seed_weights(model, seed=7):
    for p in model.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
        a = rng.uniform(-0.7, 0.7, tuple(p.value.shape))
        if p.name.endswith('gamma'):
            a = a + 1.0
        p.value[...] = B.asarray(a, dtype=B.dtype(p.value))


def nd():
    return B.to_numpy(B.uniform(0.0, 1.0, (3,))).tolist()


out = {}
sizes = dict(vocab_size=7, max_length=6, embedding_dim=8, num_layers=1, num_heads=2, units=12)
m = None
for name, kw in {'l': dict(positional='learned'), 'r': dict(positional='rotary'),
                 'e': dict(num_experts=3, expert_top_k=2), 't': dict(tie_weights=True)}.items():
    B.seed(1)
    m = GPT(**sizes, **kw)
    seed_weights(m)
    for T in [0, 0.3, 1, 5, 1e-6]:
        for k in [None, 1, 2, 7, 50]:
            for cache in [False, True]:
                for batch in [1, 3]:
                    B.seed(11)
                    p = np.array([[1, 2, 3], [4, 0, 5], [6, 6, 1]][:batch])
                    key = f'{name}|{T}|{k}|{cache}|{batch}'
                    try:
                        r = m.generate(p, 9, temperature=T, top_k=k, use_cache=cache)
                        out[key] = [np.asarray(r).tolist(), nd()]
                    except Exception as ex:
                        out[key] = repr(ex)
# ties, direct calls
B.seed(3)
lg = B.asarray(np.array([[1, 1, 1, 2, 2, 0, 0], [0, 0, 0, 0, 0, 0, 0], [3, 3, 3, 3, 3, 3, 3]], dtype='float64'))
out['greedy_ties'] = B.to_numpy(m.greedy(lg)).tolist()
for T in [0.5, 1, 1e-9, 1e3]:
    for k in [None, 1, 2, 3, 5, 7, 50]:
        B.seed(5)
        out[f'sample|{T}|{k}'] = [B.to_numpy(m.sample(lg, T, k)).tolist(), nd()]
# translate
tsz = dict(source_vocab=6, target_vocab=7, source_length=4, target_length=5, embedding_dim=8, num_layers=1, num_heads=2)
B.seed(2)
tm = Transformer(**tsz)
seed_weights(tm)
src = np.array([[1, 2, 3, 4], [5, 4, 3, 0]])
for T in [0, 0.5, 2]:
    for k in [None, 1, 3, 50]:
        B.seed(9)
        r = tm.translate(src, 0, temperature=T, top_k=k)
        out[f't|{T}|{k}'] = [np.asarray(r).tolist(), nd()]
print(json.dumps(out, sort_keys=True))
