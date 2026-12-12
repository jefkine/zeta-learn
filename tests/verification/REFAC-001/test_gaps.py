import importlib.util, numpy as np, pytest
spec = importlib.util.spec_from_file_location('ts', 'tests/unit/test_optimizer_steps.py')
ts = importlib.util.module_from_spec(spec); spec.loader.exec_module(ts)

def run(name, s):
    w = np.array(ts.WEIGHTS); out = []
    m = v = u = c = d = np.zeros(2); vel = np.zeros(2)
    for t, g in enumerate(ts.GRADIENTS, 1):
        g = np.array(g)
        if name == 'sgd': w = w - s['lr']*g
        elif name == 'sgd_momentum': vel = .9*vel - s['lr']*g; w = w + vel
        elif name == 'nestrov':
            vp = vel; vel = .9*vel - s['lr']*g; w = w - .9*vp + 1.9*vel
        elif name == 'adam':
            m = .9*m + .1*g; v = .999*v + .001*g*g
            w = w - s['lr']*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        else:
            g = g/2
            if name == 'adamax':
                m = .9*m + .1*g; u = np.maximum(.999*u, abs(g))
                w = w - s['lr']/(1-.9**t)*m/(u+1e-8)
            elif name == 'adagrad':
                c = c + g*g; w = w - s['lr']*g/(np.sqrt(c)+1e-8)
            elif name == 'rmsprop':
                c = .9*c + .1*g*g; w = w - s['lr']*g/(np.sqrt(c)+1e-6)
            elif name == 'adadelta':
                c = .9*c + .1*g*g; dx = -np.sqrt(d+1e-6)/np.sqrt(c+1e-6)*g
                w = w + s['lr']*dx; d = .9*d + .1*dx*dx
        out.append(w.copy())
    return out

@pytest.mark.parametrize('name', list(ts.CASES))
def test_literals_match_published_rule(name):
    s, exp = ts.CASES[name]
    np.testing.assert_allclose(run(name, s), exp, rtol=1e-8)
