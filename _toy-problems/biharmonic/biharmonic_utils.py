import sympy as sp
from dolfinx import fem, default_real_type
import ufl
import basix.ufl as bufl
from enum import Enum
import argparse

import numpy as np

class ExactSolution:
    def __init__(self, t, expr):
        self.t = t
        self.expr = expr

    def __call__(self, x):
        result = self.expr(x[0], x[1], self.t)
        if np.isscalar(result):
            return np.full(x.shape[1], result)
        else:
            return result


def get_exact_u_w(kappa):
    x_sp, y_sp, t_sp = sp.symbols(['x[0]', 'x[1]', 't'])
    u_exact_sp = sp.sin(2*sp.pi* x_sp) * sp.sin(2*sp.pi*y_sp) * sp.exp(-64*sp.pi*sp.pi*sp.pi*sp.pi*t_sp*kappa)
    u_exact_f = sp.lambdify((x_sp, y_sp, t_sp), u_exact_sp, "numpy")
    
    # w is the laplacian of u
    w_exact_sp = sp.diff(u_exact_sp, x_sp, 2) + sp.diff(u_exact_sp, y_sp, 2)
    w_exact_f = sp.lambdify((x_sp, y_sp, t_sp), w_exact_sp, "numpy")
    # source term is always zero for this example
    return u_exact_f, w_exact_f



def get_argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', type=int, required=True)
    parser.add_argument('-n_corrects', type=int, required = False, default = -1)
    parser.add_argument('--adaptive_dt', action=argparse.BooleanOptionalAction, default=True)
    return parser


def compute_new_dt_residual(residual, curr_dt, res_min=1e-8, res_max=1e-6):
    abs_res = abs(residual)
    theta = 1.2
    new_dt =curr_dt
    if abs_res > res_max:
        new_dt = curr_dt/theta
        return True, new_dt
    if abs_res < res_min:
        new_dt = curr_dt * theta
    return False, new_dt
