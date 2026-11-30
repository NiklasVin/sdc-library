from enum import Enum
from .sdc_solve_linear import Linear_SDC_Solver
from .sdc_solve_nonlinear import Nonlinear_SDC_Solver


class SDC_Type(Enum):
    LINEAR_SDC = Linear_SDC_Solver
    NONLINEAR_SDC = Nonlinear_SDC_Solver