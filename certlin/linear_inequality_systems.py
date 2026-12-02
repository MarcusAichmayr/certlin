r"""
Linear inequality systems
=========================

This module provides classes for linear inequality systems
with methods to find solutions or to certify their nonexistence.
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

from __future__ import annotations

from typing import Iterator

from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import sys
from time import monotonic

from sage.combinat.combination import Combinations
from sage.matrix.constructor import Matrix, zero_matrix
from sage.misc.prandom import choice, sample
from sage.modules.free_module_element import vector, zero_vector
from sage.rings.infinity import Infinity
from sage.structure.sage_object import SageObject

from elementary_vectors import CircuitEnumerator
from . import Intervals, Interval
from .utility import CombinationsIncluding, solve_without_division

_worker_stop_event = None


def _initialize_worker(stop_event) -> None:
    r"""
    Store the stop event in a worker process.

    A ``multiprocessing.Event`` cannot be sent to a worker together with a task.
    Therefore, each worker receives it once when it is started.
    """
    global _worker_stop_event
    _worker_stop_event = stop_event


def _run_in_worker(method, **kwargs):
    r"""Call a method in a worker process and pass the stop event of this worker."""
    return method(stop_event=_worker_stop_event, **kwargs)


class _Deadline:
    r"""A stop event that is set as soon as the given number of seconds has passed."""
    def __init__(self, seconds: float) -> None:
        self._time = monotonic() + seconds

    def is_set(self) -> bool:
        return monotonic() > self._time


class LinearInequalitySystem(SageObject):
    r"""
    A class for linear inequality systems given by a matrix and intervals.

    Every linear inequality system can be written using a matrix :math:`M` and a Cartesian product of intervals :math:`I` as

    .. MATH::

        M x \in I.

    EXAMPLES::

        sage: from certlin import *
        sage: M = matrix([[1, 0], [0, 1], [1, 1], [0, 1]])
        sage: lower_bounds = [2, 5, 0, -oo]
        sage: upper_bounds = [5, oo, 8, 5]
        sage: lower_bounds_closed = [True, True, False, False]
        sage: upper_bounds_closed = [False, False, False, True]
        sage: I = Intervals.from_bounds(lower_bounds, upper_bounds, lower_bounds_closed, upper_bounds_closed)
        sage: I # Cartesian product of intervals
        [2, 5) x [5, +oo) x (0, 8) x (-oo, 5]
        sage: S = LinearInequalitySystem(M, I)
        sage: S
        [1 0]  x in [2, 5)
        [0 1]  x in [5, +oo)
        [1 1]  x in (0, 8)
        [0 1]  x in (-oo, 5]

    We check for solvability::

        sage: S.certify()
        (True, (2, 5))
        sage: S.find_solution()
        (2, 5)
        sage: S.find_solution_random() # random
        (5/2, 5)
        sage: S.is_solution(vector([5/2, 5]))
        True
        sage: S.certify_unsolvability()
        Traceback (most recent call last):
        ...
        ValueError: A solution exists.
        sage: S.certify_unsolvability_random()
        Traceback (most recent call last):
        ...
        MaxIterationsReachedError: Maximum number of iterations reached. A solution might exist.

    We rewrite the system as a homogeneous and an inhomogeneous system::

        sage: S.to_homogeneous()
        [ 1  0 -5]  x >  0
        [-1 -1  0]  x >  0
        [ 1  1 -8]  x >  0
        [ 0  0 -1]  x >  0
        [-1  0  2]  x >= 0
        [ 0 -1  5]  x >= 0
        [ 0  1 -5]  x >= 0
        sage: S.to_inhomogeneous()
        [ 1  0]  x <   5
        [-1 -1]  x <   0
        [ 1  1]  x <   8
        [-1  0]  x <= -2
        [ 0 -1]  x <= -5
        [ 0  1]  x <=  5

    The dual system can be computed as well::

        sage: S.dual()
        [ 0  0  0  1  1  1  1]  x >  0
        [ 1  0  0  0  0  0  0]  x >= 0
        [ 0  1  0  0  0  0  0]  x >= 0
        [ 0  0  1  0  0  0  0]  x >= 0
        [ 0  0  0  1  0  0  0]  x >= 0
        [ 0  0  0  0  1  0  0]  x >= 0
        [ 0  0  0  0  0  1  0]  x >= 0
        [ 0  0  0  0  0  0  1]  x >= 0
        [-1  0  0  1 -1  1  0]  x =  0
        [ 0 -1  1  0 -1  1  0]  x =  0
        [ 2  5 -5 -5  0 -8 -1]  x =  0

    TESTS:

    A system with an empty interval has no solution.
    This is certified by the zero vector::

        sage: S = LinearInequalitySystem(identity_matrix(2), Intervals([Interval(0, 1), Interval.empty()]))
        sage: S
        [1 0]  x in [0, 1]
        [0 1]  x in {}
        sage: S.certify()
        (False, (0, 0))
        sage: S.certify_unsolvability()
        (0, 0)
        sage: S.find_solution()
        Traceback (most recent call last):
        ...
        ValueError: No solution exists. An interval is empty.
        sage: S.to_homogeneous()
        [ 0  0  0]  x >  0
        [ 0  0 -1]  x >  0
        [-1  0  0]  x >= 0
        [ 1  0 -1]  x >= 0
        sage: S.to_inhomogeneous()
        [ 0  0]  x <  0
        [-1  0]  x <= 0
        [ 1  0]  x <= 1
        sage: S.dual().certify()
        (True, (0, 0, 1, 0))

    The intervals can also be given as a list::

        sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), [Interval(0, 3), Interval(1, oo)])
        sage: S.intervals
        [0, 3] x [1, +oo)
        sage: S.is_solution(vector([1, 1]))
        True

    The intervals are required::

        sage: LinearInequalitySystem(matrix([[1, 2]]))
        Traceback (most recent call last):
        ...
        TypeError: ...missing 1 required positional argument: 'intervals'
    """
    def __init__(self, matrix: Matrix, intervals: Intervals) -> None:
        if intervals is not None and not isinstance(intervals, Intervals):
            intervals = Intervals(list(intervals))
        if intervals is not None and matrix.nrows() != len(intervals):
            raise ValueError("Matrix row count and number of intervals must agree.")
        self._matrix = matrix
        self._intervals = intervals
        self._circuit_enumerator = None

    @property
    def _evs(self) -> CircuitEnumerator:
        r"""Return the circuit enumerator of the transposed matrix. It is created when it is needed for the first time."""
        if self._circuit_enumerator is None:
            self._circuit_enumerator = CircuitEnumerator(self.matrix.T)
        return self._circuit_enumerator

    def _repr_(self) -> str:
        return "\n".join(
            f"{row_str}  x in {interval}"
            for row_str, interval in zip(str(self.matrix).splitlines(), self.intervals)
        )

    def _latex_(self) -> str:
        return self.matrix._latex_() + r"x \in" + self.intervals._latex_()

    @property
    def matrix(self) -> Matrix:
        r"""
        Return the corresponding matrix.

        EXAMPLES::

            sage: from certlin import *
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.matrix
            [1 2]
            [0 1]
        """
        return self._matrix

    @property
    def intervals(self) -> Intervals:
        r"""
        Return the corresponding intervals.

        EXAMPLES::

            sage: from certlin import *
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.intervals
            [0, 3] x [1, +oo)

        For homogeneous and inhomogeneous systems, the intervals are determined by the system::

            sage: HomogeneousSystem(matrix([[1, 0]]), matrix([[0, 1]]), zero_matrix(0, 2)).intervals
            (0, +oo) x [0, +oo)
        """
        if self._intervals is None:
            self._intervals = self._compute_intervals()
        return self._intervals

    def _compute_intervals(self) -> Intervals:
        raise NotImplementedError("This method should be implemented in subclasses.")

    def is_solution(self, x: vector) -> bool:
        r"""
        Check if a vector is a solution of the system.

        EXAMPLES::

            sage: from certlin import *
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.is_solution(vector([1, 1]))
            True
            sage: S.is_solution(vector([2, 1]))
            False
        """
        return self.matrix * x in self.intervals

    def is_certificate_of_unsolvability(self, y: vector) -> bool:
        r"""
        Check if a vector certifies that the system has no solution.

        A vector :math:`y` certifies this if :math:`y^T M = 0` for the matrix :math:`M` of the system
        and if :math:`y^T z \neq 0` for each :math:`z` in the intervals :math:`I`.
        Then no :math:`x` satisfies :math:`M x \in I` since :math:`y^T M x = 0`.

        EXAMPLES::

            sage: from certlin import *
            sage: T = LinearInequalitySystem(matrix([[1, 2], [0, 1], [1, 0]]), Intervals.from_bounds([0, 2, 0], [3, oo, oo]))
            sage: y = T.certify_unsolvability()
            sage: y
            (-1, 2, 1)
            sage: T.is_certificate_of_unsolvability(y)
            True

        Here, :math:`y^T z \neq 0` holds for all :math:`z` in the intervals, but :math:`y^T M \neq 0`::

            sage: T.is_certificate_of_unsolvability(vector([0, 1, 0]))
            False

        A system with a solution has no such certificate::

            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.is_certificate_of_unsolvability(vector([1, 0]))
            False

        TESTS:

        Certificates of homogeneous and inhomogeneous systems are checked as well::

            sage: H = HomogeneousSystem(zero_matrix(1, 2), zero_matrix(0, 2), zero_matrix(0, 2))
            sage: H.certify()
            (False, (1))
            sage: H.is_certificate_of_unsolvability(vector([1]))
            True
            sage: I = InhomogeneousSystem(matrix([[-1, -1]]), matrix([[1, 0], [1, 1]]), vector([0]), vector([1, 0]))
            sage: I.certify()
            (False, (1, 0, 1))
            sage: I.is_certificate_of_unsolvability(vector([1, 0, 1]))
            True
        """
        return y * self.matrix == 0 and not self._exists_orthogonal_vector(y)

    def to_homogeneous(self) -> HomogeneousSystem:
        r"""
        Return the equivalent homogeneous system.

        EXAMPLES::

            sage: from certlin import *
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.to_homogeneous()
            [ 0  0 -1]  x >  0
            [-1 -2  0]  x >= 0
            [ 1  2 -3]  x >= 0
            [ 0 -1  1]  x >= 0
        """
        matrix1_list = []
        matrix2_list = []
        matrix3_list = []

        length = self.matrix.ncols()

        for line, interval in zip(self.matrix, self.intervals):
            if interval.is_empty():
                matrix1_list.append([0] * (length + 1))
                continue
            if interval.infimum() == interval.supremum():
                matrix3_list.append(list(line) + [-interval.infimum()])
                continue
            if interval.infimum() != -Infinity:
                if interval.infimum() in interval:
                    matrix2_list.append(list(-line) + [interval.infimum()])
                else:
                    matrix1_list.append(list(-line) + [interval.infimum()])
            if interval.supremum() != Infinity:
                if interval.supremum() in interval:
                    matrix2_list.append(list(line) + [-interval.supremum()])
                else:
                    matrix1_list.append(list(line) + [-interval.supremum()])

        matrix1_list.append([0] * length + [-1])

        return HomogeneousSystem(
            Matrix(len(matrix1_list), length + 1, matrix1_list),
            Matrix(len(matrix2_list), length + 1, matrix2_list),
            Matrix(len(matrix3_list), length + 1, matrix3_list)
        )

    def to_inhomogeneous(self) -> InhomogeneousSystem:
        r"""
        Return the equivalent inhomogeneous system.

        EXAMPLES::

            sage: from certlin import *
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.to_inhomogeneous()
            [-1 -2]  x <=  0
            [ 1  2]  x <=  3
            [ 0 -1]  x <= -1
        """
        matrix_strict_list = []
        matrix_nonstrict_list = []
        vector_strict_list = []
        vector_nonstrict_list = []

        for line, interval in zip(self.matrix, self.intervals):
            if interval.is_empty():
                matrix_strict_list.append(0 * line)
                vector_strict_list.append(0)
                continue
            if interval.infimum() != -Infinity:
                if interval.infimum() in interval:
                    matrix_nonstrict_list.append(-line)
                    vector_nonstrict_list.append(-interval.infimum())
                else:
                    matrix_strict_list.append(-line)
                    vector_strict_list.append(-interval.infimum())
            if interval.supremum() != Infinity:
                if interval.supremum() in interval:
                    matrix_nonstrict_list.append(line)
                    vector_nonstrict_list.append(interval.supremum())
                else:
                    matrix_strict_list.append(line)
                    vector_strict_list.append(interval.supremum())

        return InhomogeneousSystem(
            Matrix(len(matrix_strict_list), self.matrix.ncols(), matrix_strict_list),
            Matrix(len(matrix_nonstrict_list), self.matrix.ncols(), matrix_nonstrict_list),
            vector(vector_strict_list),
            vector(vector_nonstrict_list)
        )

    def dual(self) -> LinearInequalitySystem:
        r"""
        Return the dual linear inequality system.

        The dual system has a solution if and only if this system has none.

        EXAMPLES::

            sage: from certlin import *
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.dual()
            [ 0  0  0  1]  x >  0
            [ 1  0  0  0]  x >= 0
            [ 0  1  0  0]  x >= 0
            [ 0  0  1  0]  x >= 0
            [ 0  0  0  1]  x >= 0
            [-1  1  0  0]  x =  0
            [-2  2 -1  0]  x =  0
            [ 0 -3  1 -1]  x =  0
            sage: S.certify()[0], S.dual().certify()[0]
            (True, False)
        """
        return self.to_inhomogeneous().dual()

    def with_intervals(self, intervals: Intervals) -> LinearInequalitySystem:
        r"""
        Return a copy of this system with different intervals.

        TESTS::

            sage: from certlin import *
            sage: M = matrix([[1, 0], [0, 1], [1, 1], [0, 1]])
            sage: lower_bounds = [2, 5, 0, -oo]
            sage: upper_bounds = [5, oo, 8, 5]
            sage: lower_bounds_closed = [True, True, False, False]
            sage: upper_bounds_closed = [False, False, False, True]
            sage: I = Intervals.from_bounds(lower_bounds, upper_bounds, lower_bounds_closed, upper_bounds_closed)
            sage: S = LinearInequalitySystem(M, I)
            sage: S.certify()
            (True, (2, 5))
            sage: S.with_intervals(I).certify()
            (True, (2, 5))
            sage: S.with_intervals(Intervals.from_bounds([2, 6, 0, -oo], [5, oo, 8, 5])).certify()
            (False, (0, 1, 0, -1))
            sage: S.with_intervals(Intervals.from_bounds([2, 5, 0, -oo], [5, 5, 8, 5])).certify()
            (True, (3, 5))

        The copy shares the circuit enumerator, so computed minors are reused::

            sage: S.with_intervals(I)._evs is S._evs
            True
        """
        system = LinearInequalitySystem(self.matrix, intervals)
        if self.__class__ is LinearInequalitySystem:
            system._circuit_enumerator = self._evs
        return system

    def _evs_generator(self, kernel: bool = True, random: bool = False, reverse: bool = False) -> Iterator[vector]:
        r"""Return a generator of circuits."""
        if random:
            while True:
                yield self._evs.random_circuit() if kernel else self._evs.random_cocircuit()
        else:
            yield from self._evs.circuit_generator(reverse=reverse) if kernel else self._evs.cocircuit_generator(reverse=reverse)

    def _exists_orthogonal_vector(self, v: vector) -> bool:
        r"""Check if an orthogonal vector exists in the intervals."""
        lower_product = 0
        upper_product = 0
        lower_product_attainable = True
        upper_product_attainable = True
        lower_product_finite = True
        upper_product_finite = True

        for entry, interval in zip(v, self.intervals):
            if interval.is_empty():
                return False
            if not entry:
                continue
            if entry > 0:
                bound1, bound2 = interval.lower, interval.upper
                closed1, closed2 = interval.lower_closed, interval.upper_closed
                infinite1, infinite2 = interval._is_lower_infinite(), interval._is_upper_infinite()
            else:
                bound1, bound2 = interval.upper, interval.lower
                closed1, closed2 = interval.upper_closed, interval.lower_closed
                infinite1, infinite2 = interval._is_upper_infinite(), interval._is_lower_infinite()
            # an infinite bound makes the product infinite, so no arithmetic with infinity is needed
            if infinite1:
                lower_product_finite = False
            else:
                lower_product += entry * bound1
                lower_product_attainable &= closed1
            if infinite2:
                upper_product_finite = False
            else:
                upper_product += entry * bound2
                upper_product_attainable &= closed2

        if lower_product_finite:
            if lower_product > 0:
                return False
            if lower_product == 0 and not lower_product_attainable:
                return False
        if upper_product_finite:
            if upper_product < 0:
                return False
            if upper_product == 0 and not upper_product_attainable:
                return False
        return True

    def certify_unsolvability(self, iteration_limit: int = -1) -> vector:
        r"""
        Certify nonexistence of a solution if no solution exists.

        INPUT:

        - ``iteration_limit`` -- maximum number of iterations (by default unlimited).

        OUTPUT:
        A vector certifying that no solution exists.

        .. NOTE::

            - If the iteration limit is reached, a ``MaxIterationsReachedError`` is raised.
            - If a solution exists, a ``ValueError`` is raised.

        .. SEEALSO::

            * :meth:`certify`
            * :meth:`certify_unsolvability_random`
            * :meth:`is_certificate_of_unsolvability`

        EXAMPLES:

        This system has no solution since :math:`x_1 \geq 0` and :math:`x_2 \geq 2` imply :math:`x_1 + 2 x_2 \geq 4`::

            sage: from certlin import *
            sage: T = LinearInequalitySystem(matrix([[1, 2], [0, 1], [1, 0]]), Intervals.from_bounds([0, 2, 0], [3, oo, oo]))
            sage: T.certify_unsolvability()
            (-1, 2, 1)
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.certify_unsolvability()
            Traceback (most recent call last):
            ...
            ValueError: A solution exists.
        """
        return self._certify_unsolvability(random=False, reverse=True, iteration_limit=iteration_limit, stop_event=None)

    def certify_unsolvability_random(self, iteration_limit: int = 10000) -> vector:
        r"""
        Certify nonexistence of a solution using random circuits.

        INPUT:

        - ``iteration_limit`` -- maximum number of iterations (by default 10000). If -1, unlimited.

        OUTPUT:
        A vector certifying that no solution exists.

        .. NOTE::

            - If the iteration limit is reached, a ``MaxIterationsReachedError`` is raised.
            - This method cannot detect that a solution exists.
              In this case, the iteration limit is reached,
              or you get an endless loop if the iteration limit is ``-1``.

        .. SEEALSO::

            * :meth:`certify`
            * :meth:`certify_unsolvability`

        EXAMPLES::

            sage: from certlin import *
            sage: T = LinearInequalitySystem(matrix([[1, 2], [0, 1], [1, 0]]), Intervals.from_bounds([0, 2, 0], [3, oo, oo]))
            sage: T.certify_unsolvability_random() # random
            (-1, 2, 1)

        For a system with a solution, the iteration limit is reached::

            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.certify_unsolvability_random(iteration_limit=100)
            Traceback (most recent call last):
            ...
            MaxIterationsReachedError: Maximum number of iterations reached. A solution might exist.
        """
        return self._certify_unsolvability(random=True, reverse=False, iteration_limit=iteration_limit, stop_event=None)

    def _certify_unsolvability(self, random: bool, reverse: bool, iteration_limit: int, stop_event) -> vector:
        r"""
        Certify nonexistence of a solution.

        Otherwise, a ``ValueError`` is raised.

        .. NOTE::

            Raises an exception if the maximum number of iterations is reached.
        """
        # the zero vector is a certificate exactly if an interval is empty
        zero = self.matrix.column_ambient_module().zero_vector()
        if not self._exists_orthogonal_vector(zero):
            return zero
        for i, v in enumerate(self._evs_generator(random=random, reverse=reverse)):
            if stop_event is not None and stop_event.is_set():
                raise ProcessStoppedError("Process was stopped because another process found a solution.")
            if iteration_limit != -1 and i >= iteration_limit:
                raise MaxIterationsReachedError("Maximum number of iterations reached. A solution might exist.")
            if v is None:
                continue
            if not self._exists_orthogonal_vector(v):
                return v
        raise ValueError("A solution exists.")

    def find_solution(self, iteration_limit: int = -1) -> vector:
        r"""
        Compute a solution if existent.

        INPUT:

        - ``iteration_limit`` -- maximum number of iterations (by default unlimited).

        OUTPUT:
        A vector (as a sum of circuits) solving the system.

        .. NOTE::

            - If the iteration limit is reached, a ``MaxIterationsReachedError`` is raised.
            - If no solution exists, a ``ValueError`` is raised.

        .. SEEALSO::

            * :meth:`certify`
            * :meth:`find_solution_random`

        EXAMPLES::

            sage: from certlin import *
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.find_solution()
            (1, 1)
            sage: T = LinearInequalitySystem(matrix([[1, 2], [0, 1], [1, 0]]), Intervals.from_bounds([0, 2, 0], [3, oo, oo]))
            sage: T.find_solution()
            Traceback (most recent call last):
            ...
            ValueError: No solution exists.
        """
        return self._find_solution(random=False, iteration_limit=iteration_limit, stop_event=None)

    def find_solution_random(self, iteration_limit: int = 10000) -> vector:
        r"""
        Compute a solution using random circuits.

        INPUT:

        - ``iteration_limit`` -- maximum number of iterations (by default 10000). If -1, unlimited.

        OUTPUT:
        A vector (as a sum of circuits) solving the system.

        .. NOTE::

            - If the iteration limit is reached, a ``MaxIterationsReachedError`` is raised.
            - If an interval is empty, a ``ValueError`` is raised.
            - Otherwise, this method cannot detect that no solution exists.
              In this case, the iteration limit is reached,
              or you get an endless loop if the iteration limit is ``-1``.

        .. SEEALSO::

            * :meth:`certify`
            * :meth:`find_solution`

        EXAMPLES::

            sage: from certlin import *
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: x = S.find_solution_random()
            sage: S.is_solution(x)
            True

        For a system without solution, the iteration limit is reached::

            sage: T = LinearInequalitySystem(matrix([[1, 2], [0, 1], [1, 0]]), Intervals.from_bounds([0, 2, 0], [3, oo, oo]))
            sage: T.find_solution_random(iteration_limit=100)
            Traceback (most recent call last):
            ...
            MaxIterationsReachedError: Maximum number of iterations reached. A solution may not exist.
        """
        return self._find_solution(random=True, iteration_limit=iteration_limit, stop_event=None)

    def _find_solution(self, random: bool, iteration_limit: int, stop_event) -> vector:
        if not self._exists_orthogonal_vector(self.matrix.column_ambient_module().zero_vector()):
            raise ValueError("No solution exists. An interval is empty.")
        try:
            solution = self.to_homogeneous()._find_solution(random=random, iteration_limit=iteration_limit, stop_event=stop_event)
        except ValueError:
            # the message of the homogeneous system refers to its rows
            raise ValueError("No solution exists.") from None
        return solution[:-1] / solution[-1]

    def certify(self, random: bool = False, iteration_limit: int = -1) -> tuple[bool, vector]:
        r"""
        Return a boolean and a certificate for solvability.

        First, nonexistence and existence are checked one after the other for a short time.
        If this does not lead to a result, both are checked in parallel.

        INPUT:

        - ``random`` -- if true, circuits are generated randomly
        - ``iteration_limit`` -- maximum number of iterations for each search (by default unlimited)

        OUTPUT:
        A tuple ``(exists, certificate)`` where ``exists`` is a boolean indicating whether a solution exists,
        and ``certificate`` is either a solution (if ``exists`` is true) or a vector certifying nonexistence (if ``exists`` is false).

        .. SEEALSO::

            * :meth:`certify_unsolvability`
            * :meth:`certify_unsolvability_random`
            * :meth:`find_solution`
            * :meth:`find_solution_random`
            * :meth:`is_certificate_of_unsolvability`

        EXAMPLES::

            sage: from certlin import *
            sage: S = LinearInequalitySystem(matrix([[1, 2], [0, 1]]), Intervals.from_bounds([0, 1], [3, oo]))
            sage: S.certify()
            (True, (1, 1))
            sage: T = LinearInequalitySystem(matrix([[1, 2], [0, 1], [1, 0]]), Intervals.from_bounds([0, 2, 0], [3, oo, oo]))
            sage: T.certify()
            (False, (-1, 2, 1))

        With random circuits, the certificates may differ, but the answers are the same::

            sage: S.certify(random=True)[0], T.certify(random=True)[0]
            (True, False)

        TESTS:

        The results for random systems are checked::

            sage: def is_correct(S, random):
            ....:     exists, certificate = S.certify(random=random)
            ....:     if exists:
            ....:         return S.is_solution(certificate)
            ....:     return S.is_certificate_of_unsolvability(certificate)
            sage: all(is_correct(LinearInequalitySystem(random_matrix(ZZ, 4, 2), Intervals.random(4)), random)
            ....:     for _ in range(20) for random in [False, True])
            True
        """
        result = self._certify_sequential(random=random, iteration_limit=iteration_limit)
        if result is not None:
            return result
        return self._certify_parallel(random=random, iteration_limit=iteration_limit)

    def _certify_sequential(self, random: bool, iteration_limit: int, seconds: float = 0.01) -> tuple[bool, vector] | None:
        r"""
        Return a boolean and a certificate for solvability without starting processes.

        Each of the two searches runs for at most ``seconds``.
        If a search ends without a certificate, it has checked all candidates.
        Then the answer is known, and the other search runs to the end.
        If neither happens in this time, ``None`` is returned.

        TESTS::

            sage: from certlin import *
            sage: M = matrix([[1, 0], [0, 1], [1, 1], [0, 1]])
            sage: I = Intervals.from_bounds([2, 5, 0, -oo], [5, oo, 8, 5], [True, True, False, False], [False, False, False, True])
            sage: S = LinearInequalitySystem(M, I)
            sage: S._certify_sequential(random=False, iteration_limit=-1, seconds=10)
            (True, (2, 5))
            sage: S._certify_sequential(random=False, iteration_limit=-1, seconds=0) is None
            True

        Here, no circuit can certify nonexistence, so the search for a solution runs to the end::

            sage: S = LinearInequalitySystem(identity_matrix(2), Intervals.from_bounds([1, 2], [3, 4]))
            sage: S._certify_sequential(random=False, iteration_limit=-1, seconds=0)
            (True, (3, 4))
            sage: S._certify_sequential(random=False, iteration_limit=1, seconds=0)
            Traceback (most recent call last):
            ...
            MaxIterationsReachedError: Maximum number of iterations reached. A solution exists.

        Here, there is no cocircuit for a solution, so the search for a certificate of nonexistence runs to the end::

            sage: S = HomogeneousSystem(zero_matrix(1, 2), zero_matrix(0, 2), zero_matrix(0, 2))
            sage: S._certify_sequential(random=False, iteration_limit=-1, seconds=0)
            (False, (1))
            sage: S._certify_sequential(random=False, iteration_limit=0, seconds=0)
            Traceback (most recent call last):
            ...
            MaxIterationsReachedError: Maximum number of iterations reached. No solution exists.
        """
        try:
            return (False, self._certify_unsolvability(random=random, reverse=True, iteration_limit=iteration_limit, stop_event=_Deadline(seconds)))
        except ValueError:
            try:
                return (True, self._find_solution(random=random, iteration_limit=iteration_limit, stop_event=None))
            except MaxIterationsReachedError:
                raise MaxIterationsReachedError("Maximum number of iterations reached. A solution exists.") from None
        except (MaxIterationsReachedError, ProcessStoppedError):
            pass
        try:
            return (True, self._find_solution(random=random, iteration_limit=iteration_limit, stop_event=_Deadline(seconds)))
        except ValueError:
            try:
                return (False, self._certify_unsolvability(random=random, reverse=True, iteration_limit=iteration_limit, stop_event=None))
            except MaxIterationsReachedError:
                raise MaxIterationsReachedError("Maximum number of iterations reached. No solution exists.") from None
        except (MaxIterationsReachedError, ProcessStoppedError):
            pass
        return None

    def _certify_parallel(self, random: bool, iteration_limit: int) -> tuple[bool, vector]:
        r"""
        Return a boolean and a certificate for solvability in parallel.

        TESTS::

            sage: from certlin import *
            sage: M = matrix([[1, 0], [0, 1], [1, 1], [0, 1]])
            sage: I = Intervals.from_bounds([2, 5, 0, -oo], [5, oo, 8, 5], [True, True, False, False], [False, False, False, True])
            sage: S = LinearInequalitySystem(M, I)
            sage: S._certify_parallel(random=False, iteration_limit=-1)
            (True, (2, 5))
            sage: S.with_intervals(Intervals.from_bounds([2, 6, 0, -oo], [5, oo, 8, 5]))._certify_parallel(random=False, iteration_limit=-1)
            (False, (0, 1, 0, -1))
        """
        # Forked workers start fast since they do not import Sage again.
        # On Linux, Python 3.14 uses "forkserver" by default.
        context = get_context("fork") if sys.platform.startswith("linux") else get_context()
        stop_event = context.Event()
        with ProcessPoolExecutor(max_workers=2, mp_context=context, initializer=_initialize_worker, initargs=(stop_event,)) as executor:
            futures = {
                executor.submit(_run_in_worker, self._certify_unsolvability, random=random, reverse=True, iteration_limit=iteration_limit): False,
                executor.submit(_run_in_worker, self._find_solution, random=random, iteration_limit=iteration_limit): True,
            }
            for future in as_completed(futures):
                try:
                    result = future.result()
                    stop_event.set()
                    return (futures[future], result)
                except (ValueError, MaxIterationsReachedError, ProcessStoppedError):
                    pass

        raise MaxIterationsReachedError("Both processes exceeded the maximum number of iterations.")


class HomogeneousSystem(LinearInequalitySystem):
    r"""
    A class for homogeneous linear inequality systems.

    A homogeneous linear inequality system is of the form

    .. MATH::

        A x > 0, \quad B x \geq 0, \quad C x = 0.

    EXAMPLES::

        sage: from certlin import *
        sage: A = matrix([[1, 2], [0, 1]])
        sage: B = matrix([[2, 3]])
        sage: C = matrix([[-1, 0]])
        sage: S = HomogeneousSystem(A, B, C)
        sage: S
        [ 1  2]  x >  0
        [ 0  1]  x >  0
        [ 2  3]  x >= 0
        [-1  0]  x =  0

    We certify whether a solution exists::

        sage: S.certify()
        (True, (0, 1))
        sage: S.certify(random=True)
        (True, (0, 1))

    Therefore, there is indeed a solution::

        sage: S.find_solution()
        (0, 1)
        sage: S.find_solution_random() # random
        (0, 1)

    The dual system can be computed as well::

        sage: S.dual()
        [ 1  1  0  0]  x >  0
        [ 1  0  0  0]  x >= 0
        [ 0  1  0  0]  x >= 0
        [ 0  0  1  0]  x >= 0
        [ 1  0  2 -1]  x =  0
        [ 2  1  3  0]  x =  0
        sage: S.dual().certify()
        (False, (-1, -1, 0, -3, 0, 1))

    There is also a method that returns an equivalent homogeneous system by removing the equalities::

        sage: S.without_equalities()
        [2]  x >  0
        [1]  x >  0
        [3]  x >= 0
        sage: S.dual().without_equalities()
        [ 1  1]  x >  0
        [ 2 -1]  x >= 0
        [-1  2]  x >= 0
        [-1  0]  x >= 0

    TESTS::

        sage: from certlin import *
        sage: A = matrix([[0, 1], [0, 1], [0, 1]])
        sage: B = zero_matrix(0, 2)
        sage: C = matrix([[1, 1], [0, 0]])
        sage: S = HomogeneousSystem(A, B, C)
        sage: S.certify()
        (True, (-1, 1))

    The iteration limit counts the cocircuits that are computed::

        sage: A = matrix([[1, -1, 0], [0, 1, -1]])
        sage: B = identity_matrix(3)
        sage: C = zero_matrix(0, 3)
        sage: S = HomogeneousSystem(A, B, C)
        sage: S.find_solution()
        (4, 1, 0)
        sage: S.find_solution(iteration_limit=3)
        Traceback (most recent call last):
        ...
        MaxIterationsReachedError: Maximum number of iterations reached. A solution may not exist.

    Here, the three unit vectors are the cocircuits, so a limit of three suffices::

        sage: S = HomogeneousSystem(identity_matrix(3), zero_matrix(0, 3), zero_matrix(0, 3))
        sage: S.find_solution(iteration_limit=3)
        (1, 1, 1)
        sage: S.find_solution_random(iteration_limit=3)
        (1, 1, 1)
        sage: S.find_solution(iteration_limit=2)
        Traceback (most recent call last):
        ...
        MaxIterationsReachedError: Maximum number of iterations reached. A solution may not exist.
    """
    def __init__(self, matrix_strict: Matrix, matrix_nonstrict: Matrix, matrix_zero: Matrix) -> None:
        super().__init__(Matrix.block([[matrix_strict], [matrix_nonstrict], [matrix_zero]], subdivide=False), None)
        self._length_strict = matrix_strict.nrows()
        self._length_nonstrict = matrix_nonstrict.nrows()
        self._length_zero = matrix_zero.nrows()

        if self._length_strict == 1:
            self._evs._set_combinations_kernel(CombinationsIncluding(self._evs.length, self._evs.rank + 1, [0]))

    def _repr_(self) -> str:
        lines = []
        for pos, row_str in enumerate(str(self.matrix).splitlines()):
            if pos < self._length_strict:
                lines.append(f"{row_str}  x >  0")
            elif pos < self._length_strict + self._length_nonstrict:
                lines.append(f"{row_str}  x >= 0")
            else:
                lines.append(f"{row_str}  x =  0")
        return "\n".join(lines)

    def _compute_intervals(self) -> Intervals:
        return Intervals([
            Interval.open(0, Infinity)
            if i < self._length_strict else
            (Interval.closed(0, Infinity) if i < self._length_strict + self._length_nonstrict else Interval.closed(0, 0))
            for i in range(self.matrix.nrows())
        ])

    def to_homogeneous(self) -> HomogeneousSystem:
        r"""
        Return this system since it is already homogeneous.

        EXAMPLES::

            sage: from certlin import *
            sage: S = HomogeneousSystem(matrix([[1, 1]]), identity_matrix(2), zero_matrix(0, 2))
            sage: S.to_homogeneous() is S
            True
        """
        return self

    def without_equalities(self) -> HomogeneousSystem:
        r"""
        Return an equivalent homogeneous system without equalities.

        The variables of the new system are the coordinates
        with respect to a basis of the kernel of the equalities.

        EXAMPLES:

        Here, the equality is :math:`x_1 = x_2`, and the new variable :math:`y` gives :math:`x = (y, y)`::

            sage: from certlin import *
            sage: S = HomogeneousSystem(matrix([[1, 1]]), identity_matrix(2), matrix([[-1, 1]]))
            sage: S
            [ 1  1]  x >  0
            [ 1  0]  x >= 0
            [ 0  1]  x >= 0
            [-1  1]  x =  0
            sage: S.without_equalities()
            [2]  x >  0
            [1]  x >= 0
            [1]  x >= 0
        """
        kernel_matrix = self.matrix[self._length_strict + self._length_nonstrict:, :].right_kernel_matrix().T
        return HomogeneousSystem(
            self.matrix[:self._length_strict, :] * kernel_matrix,
            self.matrix[self._length_strict:self._length_strict + self._length_nonstrict, :] * kernel_matrix,
            Matrix(0, kernel_matrix.ncols())
        )

    def dual(self) -> HomogeneousSystem:
        r"""
        Return the dual system.

        The dual system has a solution if and only if this system has none.

        EXAMPLES::

            sage: from certlin import *
            sage: S = HomogeneousSystem(matrix([[1, 1]]), identity_matrix(2), zero_matrix(0, 2))
            sage: S.dual()
            [1 0 0]  x >  0
            [1 0 0]  x >= 0
            [0 1 0]  x >= 0
            [0 0 1]  x >= 0
            [1 1 0]  x =  0
            [1 0 1]  x =  0
            sage: S.certify()[0], S.dual().certify()[0]
            (True, False)
        """
        return HomogeneousSystem(
            Matrix.block([[Matrix.ones(1, self._length_strict), Matrix.zero(1, self._length_nonstrict), Matrix.zero(1, self._length_zero)]], subdivide=False),
            Matrix.block([
                [Matrix.identity(self._length_strict), Matrix.zero(self._length_strict, self._length_nonstrict), Matrix.zero(self._length_strict, self._length_zero)],
                [Matrix.zero(self._length_nonstrict, self._length_strict), Matrix.identity(self._length_nonstrict), Matrix.zero(self._length_nonstrict, self._length_zero)]
            ], subdivide=False),
            self.matrix.T
        )

    def _exists_orthogonal_vector(self, v: vector) -> bool:
        if all(v[k] == 0 for k in range(self._length_strict)):
            return True
        if all(v[k] >= 0 for k in range(self._length_strict + self._length_nonstrict)):
            return False
        if all(v[k] <= 0 for k in range(self._length_strict + self._length_nonstrict)):
            return False
        return True

    def _find_solution(self, random: bool, iteration_limit: int, stop_event) -> vector:
        if random:
            certificate = self._certify_existence_random(iteration_limit=iteration_limit, stop_event=stop_event)
        else:
            certificate = self._certify_existence(iteration_limit=iteration_limit, stop_event=stop_event)
        return solve_without_division(self.matrix, certificate)

    def _certify_existence(self, iteration_limit: int, stop_event) -> vector:
        n = self._evs.length
        r = self._evs.rank
        list_strict = list(range(self._length_strict))
        range_positive = range(self._length_strict + self._length_nonstrict)
        list_zero = list(range(self._length_strict + self._length_nonstrict, n))
        result = zero_vector(self.matrix.base_ring(), n)
        iteration = 0
        while list_strict:
            i = list_strict.pop(0)
            for Jc in Combinations(range(i + 1, n), n - r):
                iteration += 1
                if stop_event is not None and stop_event.is_set():
                    raise ProcessStoppedError("Process was stopped because another process found a certificate for nonexistence.")
                if iteration_limit != -1 and iteration > iteration_limit:
                    raise MaxIterationsReachedError("Maximum number of iterations reached. A solution may not exist.")
                K = sorted(set(range(n)) - {i} - set(Jc))
                try:
                    w = self._evs.cocircuit(K)
                except ValueError:
                    continue

                if w[i] == 0 and all(w[pos] == 0 for pos in list_strict):
                    continue
                if any(w[pos] != 0 for pos in list_zero):
                    continue
                if all(w[pos] >= 0 for pos in range_positive):
                    result += w
                elif all(w[pos] <= 0 for pos in range_positive):
                    result -= w
                else:
                    continue
                if result[i] > 0 and all(result[j] > 0 for j in list_strict):
                    return result
            if result[i] == 0:
                raise ValueError(f"No solution exists. There is no nonnegative cocircuit with positive component {i}.")
        return result

    def _certify_existence_random(self, iteration_limit: int, stop_event):
        n = self._evs.length
        r = self._evs.rank
        list_strict = list(range(self._length_strict))
        range_positive = range(self._length_strict + self._length_nonstrict)
        list_zero = list(range(self._length_strict + self._length_nonstrict, n))
        result = zero_vector(self.matrix.base_ring(), n)
        considered_K = set()
        iteration = 0
        while list_strict:
            iteration += 1
            if stop_event is not None and stop_event.is_set():
                raise ProcessStoppedError("Process was stopped because another process found a certificate for nonexistence.")
            if iteration_limit != -1 and iteration > iteration_limit:
                raise MaxIterationsReachedError("Maximum number of iterations reached. A solution may not exist.")
            i = choice(list_strict)
            K = sorted(sample([j for j in range(n) if j != i], r - 1))
            if frozenset(K) in considered_K:
                continue
            considered_K.add(frozenset(K))

            try:
                w = self._evs.cocircuit(K)
            except ValueError:
                continue

            if any(w[pos] != 0 for pos in list_zero):
                continue
            if all(w[pos] == 0 for pos in list_strict):
                continue
            if all(w[pos] >= 0 for pos in range_positive):
                result += w
            elif all(w[pos] <= 0 for pos in range_positive):
                result -= w
            else:
                continue

            list_strict = [i for i in list_strict if result[i] == 0]
        return result


class InhomogeneousSystem(LinearInequalitySystem):
    r"""
    A class for inhomogeneous linear inequality systems.

    An inhomogeneous linear inequality system is of the form

    .. MATH::

        A x < a, \quad B x \leq b.

    EXAMPLES::

        sage: from certlin import *
        sage: A = matrix([[-1, -1]])
        sage: B = matrix([[1, 0], [1, 1]])
        sage: a = vector([0])
        sage: b = vector([1, 0])
        sage: S = InhomogeneousSystem(A, B, a, b)
        sage: S
        [-1 -1]  x <  0
        [ 1  0]  x <= 1
        [ 1  1]  x <= 0

    This system has no solution which we certify::

        sage: S.certify()
        (False, (1, 0, 1))
        sage: S.certify(random=True)
        (False, (1, 0, 1))
        sage: S.certify_unsolvability()
        (1, 0, 1)
        sage: S.certify_unsolvability_random() # random
        (1, 0, 1)

    Therefore, we cannot find a solution::

        sage: S.find_solution()
        Traceback (most recent call last):
        ...
        ValueError: No solution exists.
        sage: S.find_solution_random()
        Traceback (most recent call last):
        ...
        MaxIterationsReachedError: Maximum number of iterations reached. A solution may not exist.

    We compute the dual system and write it in homogeneous form::

        sage: S.dual()
        [ 0  0  1  1]  x >  0
        [ 1  0  0  0]  x >= 0
        [ 0  1  0  0]  x >= 0
        [ 0  0  1  0]  x >= 0
        [ 0  0  0  1]  x >= 0
        [ 1  1 -1  0]  x =  0
        [ 0  1 -1  0]  x =  0
        [-1  0  0 -1]  x =  0
        sage: S.dual().certify()
        (True, (0, 1, 1, 0))

    TESTS:

    Systems without strict or without nonstrict inequalities::

        sage: S = InhomogeneousSystem(matrix(0, 1), matrix([[1], [-1]]), vector([]), vector([0, -1]))
        sage: S
        [ 1]  x <=  0
        [-1]  x <= -1
        sage: S.certify_unsolvability()
        (-1, -1)
        sage: S = InhomogeneousSystem(matrix([[1], [-1]]), matrix(0, 1), vector([0, -1]), vector([]))
        sage: S
        [ 1]  x <   0
        [-1]  x <  -1
        sage: S.certify_unsolvability()
        (-1, -1)

    A system without inequalities::

        sage: S = InhomogeneousSystem(matrix(0, 2), matrix(0, 2), vector([]), vector([]))
        sage: S
        sage: S.certify()
        (True, (0, 0))

    The right-hand sides must fit the matrices::

        sage: InhomogeneousSystem(matrix([[1, 0], [0, 1]]), matrix(0, 2), vector([1]), vector([]))
        Traceback (most recent call last):
        ...
        ValueError: Matrix row counts and lengths of the right-hand sides must agree.
    """
    def __init__(self, matrix_strict: Matrix, matrix_nonstrict: Matrix, vector_strict: vector, vector_nonstrict: vector) -> None:
        if matrix_strict.nrows() != len(vector_strict) or matrix_nonstrict.nrows() != len(vector_nonstrict):
            raise ValueError("Matrix row counts and lengths of the right-hand sides must agree.")
        super().__init__(Matrix.block([[matrix_strict], [matrix_nonstrict]], subdivide=False), None)
        self._matrix_strict = matrix_strict
        self._matrix_nonstrict = matrix_nonstrict
        self._vector_strict = vector_strict
        self._vector_nonstrict = vector_nonstrict

    def _repr_(self) -> str:
        lines = []
        rhs_len = max((len(str(interval.supremum())) for interval in self.intervals), default=0)
        for pos, (row_str, interval) in enumerate(zip(str(self.matrix).splitlines(), self.intervals)):
            if pos < self._matrix_strict.nrows():
                # right align right hand side
                lines.append(f"{row_str}  x <  {str(interval.supremum()):>{rhs_len}}")
            else:
                lines.append(f"{row_str}  x <= {str(interval.supremum()):>{rhs_len}}")
        return "\n".join(lines)

    def _compute_intervals(self) -> Intervals:
        return Intervals([Interval.open(-Infinity, ai) for ai in self._vector_strict] + [Interval.closed(-Infinity, bi) for bi in self._vector_nonstrict])

    def to_homogeneous(self) -> HomogeneousSystem:
        r"""
        Return the equivalent homogeneous system.

        EXAMPLES::

            sage: from certlin import *
            sage: S = InhomogeneousSystem(matrix([[1, 1]]), matrix([[-1, 0]]), vector([2]), vector([0]))
            sage: S
            [ 1  1]  x <  2
            [-1  0]  x <= 0
            sage: S.to_homogeneous()
            [ 1  1 -2]  x >  0
            [ 0  0 -1]  x >  0
            [-1  0  0]  x >= 0
        """
        return HomogeneousSystem(
            Matrix.block([
                [self._matrix_strict, Matrix(len(self._vector_strict), 1, -self._vector_strict)],
                [zero_matrix(1, self._matrix_nonstrict.ncols()), Matrix([[-1]])]
            ], subdivide=False),
            Matrix.block([[self._matrix_nonstrict, Matrix(len(self._vector_nonstrict), 1, -self._vector_nonstrict)]], subdivide=False),
            Matrix(0, self._matrix_nonstrict.ncols() + 1)
        )

    def to_inhomogeneous(self) -> InhomogeneousSystem:
        r"""
        Return this system since it is already inhomogeneous.

        EXAMPLES::

            sage: from certlin import *
            sage: S = InhomogeneousSystem(matrix([[1, 1]]), matrix([[-1, 0]]), vector([2]), vector([0]))
            sage: S.to_inhomogeneous() is S
            True
        """
        return self

    def dual(self) -> HomogeneousSystem:
        r"""
        Return the dual system.

        The dual system has a solution if and only if this system has none.

        EXAMPLES::

            sage: from certlin import *
            sage: S = InhomogeneousSystem(matrix([[1, 1]]), matrix([[-1, 0]]), vector([2]), vector([0]))
            sage: S.dual()
            [ 0  1  1]  x >  0
            [ 1  0  0]  x >= 0
            [ 0  1  0]  x >= 0
            [ 0  0  1]  x >= 0
            [-1  1  0]  x =  0
            [ 0  1  0]  x =  0
            [ 0 -2 -1]  x =  0
            sage: S.certify()[0], S.dual().certify()[0]
            (True, False)
        """
        length_strict = self._matrix_strict.nrows()
        length_nonstrict = self._matrix_nonstrict.nrows()
        length = self._matrix_nonstrict.ncols()
        return HomogeneousSystem(
            Matrix.block([[Matrix.zero(1, length_nonstrict), Matrix.ones(1, length_strict + 1)]], subdivide=False),
            Matrix.identity(length_nonstrict + length_strict + 1),
            Matrix.block([
                [self._matrix_nonstrict.T, self._matrix_strict.T, Matrix.zero(length, 1)],
                [-self._vector_nonstrict.row(), -self._vector_strict.row(), Matrix([[-1]])]
            ], subdivide=False)
        )

    def _exists_orthogonal_vector(self, v: vector) -> bool:
        length_strict = len(self._vector_strict)

        if v == 0:
            return True

        positive = None
        if all(vk >= 0 for vk in v):
            positive = True
        elif all(vk <= 0 for vk in v):
            positive = False
        if positive is None:
            return True

        v_strict = v[:length_strict]
        v_nonstrict = v[length_strict:]

        scalarproduct = v_strict * self._vector_strict + v_nonstrict * self._vector_nonstrict

        if positive and scalarproduct < 0:
            return False
        if not positive and scalarproduct > 0:
            return False
        if scalarproduct == 0 and v_strict != 0:
            return False
        return True


class MaxIterationsReachedError(Exception):
    r"""
    Raised when the maximum number of iterations is reached.

    EXAMPLES::

        sage: from certlin import HomogeneousSystem, MaxIterationsReachedError
        sage: S = HomogeneousSystem(identity_matrix(3), zero_matrix(0, 3), zero_matrix(0, 3))
        sage: try:
        ....:     S.find_solution(iteration_limit=2)
        ....: except MaxIterationsReachedError:
        ....:     print("The iteration limit was reached.")
        The iteration limit was reached.
    """


class ProcessStoppedError(Exception):
    """Raised when the process was stopped by another process."""
