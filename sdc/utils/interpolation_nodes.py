from enum import Enum

from qmat import genQCoeffs

class ButcherTableau(object):
    """
    This class was inspired by the implementation:
    https://github.com/firedrakeproject/Irksome/blob/master/irksome/tableaux/ButcherTableaux.py
    
    Top-level class representing a Butcher tableau encoding a Runge-Kutta method.  It has members

    :arg A: a 2d array containing the Butcher matrix
    :arg b: a 1d array giving weights assigned to each stage when
            computing the solution at time n+1.
    :arg c: a 1d array containing weights at which time-dependent
            terms are evaluated.
    :arg order: the (integer) formal order of accuracy of the method
    """

    def __init__(self, A, b, c, order):
        self.A = A
        self.b = b
        self.c = c
        self.order = order

    @property
    def num_stages(self):
        """Return the number of stages the method has."""
        return len(self.b)

    def __str__(self):
        return str(self.__class__).split(".")[-1][:-2] + "()"


class RadauIIA(ButcherTableau):
    """Collocation method based on the Gauss-Radau points.
    The order of accuracy is 2 * `num_stages` - 1.
    RadauIIA methods are algebraically (hence B-) stable.

    :arg num_stages: The number of stages (2 or greater)
    """

    def __init__(self, num_stages):
        assert num_stages >= 1
        nodes, weights, Q = genQCoeffs("Collocation", nNodes = num_stages, nodeType="LEGENDRE", quadType="RADAU-RIGHT")
        super().__init__(Q, weights, nodes, 2*num_stages - 1)

    def __str__(self):
        return "RadauIIA(%d)" % self.num_stages



# TODO Add further RK classes


class IntegrationType(Enum):
    RADAU_IIA = RadauIIA
    