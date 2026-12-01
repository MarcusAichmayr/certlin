"""
Utility functions
=================
"""

#############################################################################
#  Copyright (C) 2026                                                       #
#          Marcus S. Aichmayr (aichmayr@mathematik.uni-kassel.de)           #
#                                                                           #
#  Distributed under the terms of the GNU General Public License (GPL)      #
#  either version 3, or (at your option) any later version                  #
#                                                                           #
#  http://www.gnu.org/licenses/                                             #
#############################################################################

from itertools import combinations
from typing import Iterator

from sage.combinat.combination import Combinations
from sage.functions.generalized import sign
from sage.matrix.constructor import Matrix
from sage.modules.free_module_element import vector
from sage.structure.sage_object import SageObject

from elementary_vectors.elements import circuit_generator


def solve_without_division(matrix: Matrix, rhs: vector) -> vector:
    r"""
    Solve a linear system of equations without division.

    Use a circuit to compute :math:`x` for

    .. MATH::

        A x = \lambda b

    where :math:`\lambda` is any positive constant.

    EXAMPLES::

        sage: from certlin.utility import solve_without_division
        sage: A = matrix([[1, 2], [0, 1], [1, -1]])
        sage: b = vector([1, 0, 1])
        sage: solve_without_division(A, b)
        (1, 0)
        sage: A = matrix([[1, 4], [0, 2], [1, -2]])
        sage: b = vector([6, 2, 0])
        sage: solve_without_division(A, b)
        (4, 2)
        sage: A.solve_right(b)
        (2, 1)
        sage: A = matrix([[1, 1, 1], [0, 1, 2]])
        sage: b = vector([2, 3])
        sage: solve_without_division(A, b)
        (0, 1, 1)

    TESTS::

        sage: M = matrix([[1, 0, 1], [1, 0, 2]])
        sage: rhs = vector([1, 1])
        sage: solve_without_division(M, rhs)
        (1, 0, 0)

    ::

        sage: M = matrix([[1, 1], [1, 1]])
        sage: rhs = vector([1, 2])
        sage: solve_without_division(M, rhs)
        Traceback (most recent call last):
        ...
        ValueError: No solution exists. There is no circuit with nonzero last component.

    A matrix without rows works, too::

        sage: solve_without_division(matrix(0, 2), vector([]))
        (0, 0)
        sage: solve_without_division(matrix(0, 0), vector([]))
        ()
    """
    for circuit in circuit_generator(Matrix.block([[matrix, rhs.column()]]), reverse=True):
        if circuit[-1] != 0:
            return -sign(circuit[-1]) * circuit[:-1]
    raise ValueError("No solution exists. There is no circuit with nonzero last component.")


class CombinationsIncluding(SageObject):
    r"""
    Combinatorial object of all combinations that include given elements

    EXAMPLES:

    We generate all subsets of ``range(4)`` with ``2`` elements that include the element ``2``::

        sage: from certlin.utility import CombinationsIncluding
        sage: C = CombinationsIncluding(4, 2, [2])
        sage: list(C)
        [[0, 2], [1, 2], [2, 3]]
        sage: list(reversed(C))
        [[2, 3], [1, 2], [0, 2]]

    TESTS:

    Reverse iteration gives the combinations in reverse order::

        sage: all(
        ....:     list(reversed(CombinationsIncluding(n, k, [i]))) == list(CombinationsIncluding(n, k, [i]))[::-1]
        ....:     for n in range(1, 8) for k in range(1, n + 2) for i in [0, n - 1]
        ....: )
        True
    """
    def __init__(self, n: int, k: int, elements: list):
        self._remaining = list(set(range(n)) - set(elements))
        self._size = k - len(elements)
        self.combinations = Combinations(self._remaining, self._size)
        if elements is None:
            self.elements = []
        else:
            self.elements = elements

    def __iter__(self) -> Iterator[list]:
        for combination in self.combinations:
            yield sorted(list(self.elements) + combination)

    def __reversed__(self) -> Iterator[list]:
        r"""
        Iterate in reverse order.

        The reverse order of the combinations is the order of their complements.
        """
        if not 0 <= self._size <= len(self._remaining):
            return
        remaining = set(self._remaining)
        for complement in combinations(self._remaining, len(self._remaining) - self._size):
            yield sorted(list(self.elements) + list(remaining.difference(complement)))

    def random_element(self) -> list:
        return sorted(list(self.elements) + self.combinations.random_element())
