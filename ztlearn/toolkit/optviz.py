from ztlearn import backend as B
from ztlearn.parameter import Parameter
from ztlearn.utils import plot_opt_viz
from ztlearn.initializers import InitializeWeights as init
from ztlearn.optimizers import OptimizationFunction as optimize

class GbOptimization(object):

    def __init__(self, optimizer, init_method = 'ones'):
        self.optimizer   = optimize.resolve(optimizer)
        self.init_method = init_method

    def run(self, f, df, params = 1, epochs = 10, tol = 1e-4, scale_factor = 5, verbose = False):
        self.inputs = init(self.init_method).initialize_weights((params, 1)) * scale_factor
        self.f0     = f(self.inputs) # initial function value (fsolve)
        self.epochs = epochs

        fsolve_rows, weights_rows = [], []

        point = Parameter(self.inputs, 'gb_optimization/inputs')
        self.optimizer.parameter_states = {} # fresh optimizer state for each run

        for i in range(self.epochs):
            point.grad          = df(point.value)
            self.optimizer.step([point], i)
            self.inputs         = point.value
            weights_rows.append(B.copy(B.transpose(self.inputs)))

            f_solution = f(self.inputs)
            fsolve_rows.append(B.reshape(f_solution, (1,)))

            if verbose:
                if i%5 == 0:
                    print('Epoch-{} weights: {:.20}'.format(i+1, self.npstring(B.transpose(self.inputs))))
                    print('Epoch-{} eps: {:.20}'.format(i+1, self.npstring(self.f0 - f_solution)))

        self.fsolve  = B.stack(fsolve_rows) if fsolve_rows else B.zeros((self.epochs, 1))
        self.weights = B.stack(weights_rows) if weights_rows else B.zeros((self.epochs, 1, params))

    def npstring(self, np_array):
        return B.array_str(np_array, '{0:.4f}')

    def plot_3d(self, f):
        """ plot a 3d visualization """
        theta = B.arange(-4.0, 4.0, 0.1)

        x_grid = B.meshgrid(theta, theta)
        z = f(x_grid)

        weights = B.reshape(self.weights, (self.epochs, -1))

        vis_type = ['wireframe', 'contour']
        for vis in vis_type:
            plot_opt_viz(3, x_grid, weights, z, self.fsolve, overlay = vis)

    def plot_2d(self, f):
        """ plot a 2d visualization """
        theta = B.expand_dims(B.arange(-5.0, 6.0, 1.0), axis = 1)

        y = B.stack([B.reshape(f(theta[i,:]), (-1,)) for i in range(theta.shape[0])])

        weights = B.reshape(self.weights, (self.epochs, -1))

        plot_opt_viz(2, theta, y, weights, self.fsolve, overlay = 'plot')
        
