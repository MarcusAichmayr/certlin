"""
Intervals
=========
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

from sage.functions.other import floor, ceil
from sage.misc.prandom import getrandbits
from sage.rings.continued_fraction import continued_fraction
from sage.rings.infinity import minus_infinity, Infinity
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject


class Interval(SageObject):
    r"""
    An interval.

    Also supports variables.

    EXAMPLES::

        sage: from certlin import *
        sage: Interval(0, 1)
        [0, 1]
        sage: Interval(0, 1, False, True)
        (0, 1]
        sage: Interval(0, 1, False, False)
        (0, 1)
        sage: Interval(0, 1, True, False)
        [0, 1)
        sage: Interval(0, 0)
        {0}
        sage: Interval(0, 0, False, False)
        {}
        sage: Interval(0, 0, True, True)
        {0}
        sage: Interval(0, 0, True, False)
        {}
        sage: Interval(0, 0, False, True)
        {}
        sage: Interval(-oo, 4)
        (-oo, 4]
        sage: Interval(-oo, 4, False, False)
        (-oo, 4)
        sage: I = Interval(-3, +oo, False, False)
        sage: I
        (-3, +oo)
        sage: 0 in I
        True
        sage: -3 in I
        False
        sage: Interval.random() # random
        (-1, 1)

    Variables are supported, too::

        sage: var("a")
        a
        sage: Interval(a, 1)
        [a, 1]
        sage: I = Interval(a, 1, False, False)
        sage: I
        (a, 1)
        sage: I.an_element()
        1/2*a + 1/2

    TESTS:

    All empty intervals are equal::

        sage: Interval(oo, oo)
        {}
        sage: Interval(oo, oo) == Interval.empty()
        True
        sage: Interval(-oo, -oo).is_open()
        True
    """
    def __init__(self, lower, upper, lower_closed: bool = True, upper_closed: bool = True) -> None:
        if lower > upper:
            raise ValueError("The lower bound must be less than or equal to the upper bound.")

        lower_infinite = bool(lower == minus_infinity)
        upper_infinite = bool(upper == Infinity)
        if lower_infinite:
            lower_closed = False
        if upper_infinite:
            upper_closed = False

        empty = bool(lower == upper) and (not lower_closed or not upper_closed)
        if empty:
            lower = 0
            upper = 0
            lower_closed = False
            upper_closed = False
            lower_infinite = False
            upper_infinite = False

        self.lower = lower
        self.upper = upper
        self.lower_closed = lower_closed
        self.upper_closed = upper_closed
        self._lower_infinite = lower_infinite
        self._upper_infinite = upper_infinite
        self._empty = empty

    def __contains__(self, value) -> bool:
        if self.lower_closed and value == self.lower:
            return True
        if self.upper_closed and value == self.upper:
            return True
        return self.lower < value < self.upper

    def _repr_(self) -> str:
        if self.is_empty():
            return "{}"
        if self.is_pointed():
            return f"{{{self.lower}}}"
        return f"{'[' if self.lower_closed else '('}{'-oo' if self._is_lower_infinite() else self.lower}, {'+oo' if self._is_upper_infinite() else self.upper}{']' if self.upper_closed else ')'}"

    def _latex_(self) -> str:
        r"""
        Return a LaTeX representation of the interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1)._latex_()
            '[0, 1]'
            sage: Interval(0, 1, False, True)._latex_()
            '(0, 1]'
            sage: Interval(0, 0, False, False)._latex_()
            '\\emptyset'
            sage: Interval(0, 0)._latex_()
            '\\{0\\}'
            sage: Interval(-oo, 1/2)._latex_()
            '(-\\infty, 1/2]'
            sage: Interval(0, oo, False, False)._latex_()
            '(0, \\infty)'
        """
        if self.is_empty():
            return r"\emptyset"
        if self.is_pointed():
            return r"\{" + f"{self.lower}" + r"\}"
        return (
            ("[" if self.lower_closed else "(")
            + (r"-\infty" if self._is_lower_infinite() else f"{self.lower}")
            + ", "
            + (r"\infty" if self._is_upper_infinite() else f"{self.upper}")
            + ("]" if self.upper_closed else ")")
        )

    def __eq__(self, other) -> bool:
        r"""
        Return whether two intervals are equal.

        TESTS::

            sage: from certlin import *
            sage: Interval(0, 1) == Interval(0, 1)
            True
            sage: Interval(0, 1) == Interval(0, 1, False, True)
            False
            sage: Interval(0, 1) == 5
            False
            sage: len({Interval(0, 1), Interval(0, 1), Interval(0, 2)})
            2
        """
        if not isinstance(other, Interval):
            return NotImplemented
        return self.lower == other.lower and self.upper == other.upper and self.lower_closed == other.lower_closed and self.upper_closed == other.upper_closed

    def __hash__(self) -> int:
        return hash((self.lower, self.upper, self.lower_closed, self.upper_closed))

    def is_empty(self) -> bool:
        r"""
        Return whether the interval is empty.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1).is_empty()
            False
            sage: Interval(0, 0).is_empty()
            False
            sage: Interval(0, 0, False, True).is_empty()
            True
        """
        return self._empty

    def is_open(self) -> bool:
        r"""
        Return whether the interval is open.

        An interval is open if it contains none of its finite bounds.
        The empty interval is open, too.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1, False, False).is_open()
            True
            sage: Interval(0, 1, False, True).is_open()
            False
            sage: Interval(0, oo, False, False).is_open()
            True
            sage: Interval(-oo, oo).is_open()
            True
            sage: Interval.empty().is_open()
            True
        """
        return self.lower_closed == self.upper_closed == False

    def is_closed(self) -> bool:
        r"""
        Return whether the interval is closed.

        An interval is closed if it contains its finite bounds.
        The empty interval is closed, too.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1).is_closed()
            True
            sage: Interval(0, 1, False, True).is_closed()
            False
            sage: Interval(0, oo).is_closed()
            True
            sage: Interval(-oo, oo).is_closed()
            True
            sage: Interval.empty().is_closed()
            True
        """
        if self._empty:
            return True
        return bool((self.lower_closed or self._lower_infinite) and (self.upper_closed or self._upper_infinite))

    def is_unbounded(self) -> bool:
        r"""
        Return whether the interval is unbounded.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1).is_unbounded()
            False
            sage: Interval(0, oo).is_unbounded()
            True
            sage: Interval(-oo, 0).is_unbounded()
            True
        """
        return self._is_lower_infinite() or self._is_upper_infinite()

    def _is_lower_infinite(self) -> bool:
        return self._lower_infinite

    def _is_upper_infinite(self) -> bool:
        return self._upper_infinite

    def is_bounded(self) -> bool:
        r"""
        Return whether the interval is bounded.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1).is_bounded()
            True
            sage: Interval(0, oo).is_bounded()
            False
            sage: Interval.empty().is_bounded()
            True
        """
        return not self.is_unbounded()

    def is_pointed(self) -> bool:
        r"""
        Return whether the interval is a point.

        An interval is pointed if it has the same lower and upper bound, and both are closed.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 0).is_pointed()
            True
            sage: Interval(0, 1).is_pointed()
            False
        """
        return self.lower == self.upper and self.lower_closed and self.upper_closed

    def __bool__(self) -> bool:
        return not self.is_empty()

    def infimum(self):
        r"""
        Return the infimum of the interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1).infimum()
            0
            sage: Interval(-oo, 0).infimum()
            -Infinity
            sage: Interval(0, 0, False, False).infimum()
            +Infinity
        """
        if self.is_empty():
            return Infinity
        return self.lower

    def supremum(self):
        r"""
        Return the supremum of the interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1).supremum()
            1
            sage: Interval(0, +oo).supremum()
            +Infinity
            sage: Interval(0, 0, False, False).supremum()
            -Infinity
        """
        if self.is_empty():
            return minus_infinity
        return self.upper

    def an_element(self):
        r"""
        Return an element of the interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1).an_element()
            0
            sage: Interval(0, 1, False, True).an_element()
            1
            sage: Interval(0, 1, False, False).an_element()
            1/2
            sage: Interval(-oo, 0).an_element()
            0
            sage: Interval(-oo, +oo).an_element()
            0
            sage: Interval(5, +oo, False, False).an_element()
            6
            sage: Interval(0, 0, False, False).an_element()
            Traceback (most recent call last):
            ...
            ValueError: The interval is empty.

        TESTS:

        Bounds given as Python integers give an exact element::

            sage: Interval.open(int(0), int(1)).an_element()
            1/2
        """
        if self.is_empty():
            raise ValueError("The interval is empty.")
        if self.lower_closed:
            return self.lower
        if self.upper_closed:
            return self.upper
        if self.is_bounded():
            return (self.lower + self.upper) / ZZ(2)
        if self._is_lower_infinite():
            if self._is_upper_infinite():
                return 0
            return self.upper - 1
        return self.lower + 1

    def simplest_element(self):
        r"""
        Return the simplest rational in this interval.

        OUTPUT:
        If possible, an integer with smallest possible absolute value will be returned.
        Otherwise, a rational number with smallest possible denominator is constructed.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(1/2, +oo, False, False).simplest_element()
            1
            sage: Interval(-oo, 1/2, False, False).simplest_element()
            0
            sage: Interval(-19, 0, False, False).simplest_element()
            -1
            sage: Interval(0, 1, False, False).simplest_element()
            1/2
            sage: Interval(-2/3, 0, False, False).simplest_element()
            -1/2
            sage: Interval(4/3, 3/2, False, False).simplest_element()
            7/5
            sage: Interval(0, 0).simplest_element()
            0
            sage: Interval(5, 5).simplest_element()
            5
            sage: Interval(sqrt(2), pi/2).simplest_element()
            3/2
            sage: Interval(1/2, 1/2).simplest_element()
            1/2
        """
        if self.is_empty():
            raise ValueError("The interval is empty.")

        if self.is_pointed():
            return self.lower
        if 0 in self:
            return 0
        if self.upper - self.lower > 1 or floor(self.lower) + 1 in self or ceil(self.upper) - 1 in self:
            if self._is_lower_infinite():
                floor_upper = floor(self.upper)
                return floor_upper if floor_upper in self else floor_upper - 1
            if self._is_upper_infinite():
                ceil_lower = ceil(self.lower)
                return ceil_lower if ceil_lower in self else ceil_lower + 1
            if self.lower == 0:
                return 1
            if self.upper == 0:
                return -1
            if self.upper < 0:
                floor_upper = floor(self.upper)
                return floor_upper if floor_upper in self else floor_upper - 1
            # self.lower > 0
            ceil_lower = ceil(self.lower)
            return ceil_lower if ceil_lower in self else ceil_lower + 1
        return self._simplest_rational()

    def _simplest_rational(self):
        r"""
        Find the rational with smallest denominator in this interval.

        The interval must be nonempty and must not contain an integer.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval(0, 1, False, False)._simplest_rational()
            1/2
            sage: Interval(1/3, 1, False, False)._simplest_rational()
            1/2
            sage: Interval(4/3, 2, False, False)._simplest_rational()
            3/2
            sage: Interval(1/3, 1/2, False, False)._simplest_rational()
            2/5
            sage: Interval(1/2, 241/287, False, False)._simplest_rational()
            2/3
        """
        def sb_child(cfl: list, left: bool):
            r"""
            Return a child of an element in the Stern-Brocot tree.

            INPUT:

            - ``cfl`` -- a list corresponding to a continued fraction
            - ``left`` -- a boolean
            """
            if left != len(cfl) & 1: # check if odd
                return cfl[:-1] + [cfl[-1] + 1]
            return cfl[:-1] + [cfl[-1] - 1, 2]

        cfl = [floor(self.infimum()), 2] # continued fraction representation of inf(interval) + 1/2

        while True:
            value = continued_fraction(cfl).value()
            if value in self:
                return value
            if value <= self.infimum():
                cfl = sb_child(cfl, left=False)
            else:
                cfl = sb_child(cfl, left=True)

    @classmethod
    def random(cls, ring=QQ, allow_infinity: bool = True, allow_empty: bool = False) -> Interval:
        r"""
        Generate a random interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval.random() # random
            (-1, 1)
            sage: Interval.random(ring=ZZ) # random
            [-5, 3]
        """
        if allow_infinity and getrandbits(3) == 0:
            lower = minus_infinity
        else:
            lower = ring.random_element()
        if allow_infinity and getrandbits(3) == 0:
            upper = Infinity
        else:
            upper = ring.random_element()
        if lower > upper:
            lower, upper = upper, lower
        lower_closed = bool(getrandbits(1))
        upper_closed = bool(getrandbits(1))

        interval = cls(lower, upper, lower_closed, upper_closed)
        if not allow_empty and interval.is_empty():
            return cls.random(ring, allow_infinity, allow_empty)
        return interval

    @classmethod
    def open(cls, lower, upper) -> Interval:
        r"""
        Return an open interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval.open(0, 1)
            (0, 1)
        """
        return cls(lower, upper, False, False)

    @classmethod
    def closed(cls, lower, upper) -> Interval:
        r"""
        Return a closed interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval.closed(0, 1)
            [0, 1]
        """
        return cls(lower, upper, True, True)

    @classmethod
    def empty(cls) -> Interval:
        r"""
        Return the empty interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Interval.empty()
            {}
        """
        return cls(0, 0, False, False)


class Intervals(SageObject):
    r"""
    A Cartesian product of intervals.

    EXAMPLES::

        sage: from certlin import *
        sage: Intervals([Interval(0, 1), Interval(-5, 2, False, False), Interval(0, 1)])
        [0, 1] x (-5, 2) x [0, 1]
        sage: vector([0, 1]) in Intervals([Interval(0, 1), Interval(-5, 2)])
        True
        sage: Intervals.random(3) # random
        [0, +oo) x (-5, 2) x (0, 1]
    """
    def __init__(self, intervals: list[Interval]) -> None:
        self.intervals = intervals

    def __contains__(self, iterable) -> bool:
        r"""
        Return whether each entry lies in the corresponding interval.

        TESTS::

            sage: from certlin import *
            sage: I = Intervals([Interval(0, 1), Interval(5, 6)])
            sage: vector([0, 5]) in I
            True
            sage: vector([0]) in I
            False
            sage: vector([0, 5, 7]) in I
            False
        """
        entries = list(iterable)
        return len(entries) == len(self.intervals) and all(entry in interval for entry, interval in zip(entries, self.intervals))

    def __len__(self) -> int:
        return len(self.intervals)

    def __getitem__(self, i: int) -> Interval:
        return self.intervals[i]

    def __setitem__(self, i: int, interval: Interval) -> None:
        self.intervals[i] = interval

    def _repr_(self) -> str:
        if len(self) == 0:
            return "()"
        return " x ".join(str(interval) for interval in self.intervals)

    def _latex_(self) -> str:
        r"""
        Return a LaTeX representation of the intervals.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals([Interval(0, 1), Interval(-5, 2, False, False)])._latex_()
            '[0, 1] \\times (-5, 2)'
            sage: Intervals([Interval(-oo, 1), Interval(2, 2, False, False)])._latex_()
            '(-\\infty, 1] \\times \\emptyset'
        """
        return " \\times ".join(interval._latex_() for interval in self.intervals)

    def __eq__(self, other) -> bool:
        r"""
        Return whether two Cartesian products of intervals are equal.

        TESTS::

            sage: from certlin import *
            sage: I = Intervals([Interval(0, 1), Interval(2, 3)])
            sage: I == Intervals([Interval(0, 1), Interval(2, 3)])
            True
            sage: I == 5
            False
            sage: len({I, Intervals([Interval(0, 1), Interval(2, 3)])})
            1
        """
        if not isinstance(other, Intervals):
            return NotImplemented
        return self.intervals == other.intervals

    def __hash__(self) -> int:
        return hash(tuple(self.intervals))

    def is_empty(self) -> bool:
        r"""
        Return whether the intervals are empty.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals([Interval(0, 1), Interval(2, 3)]).is_empty()
            False
            sage: Intervals([Interval(0, 1), Interval(2, 2, False, False)]).is_empty()
            True

        TESTS:

        The product of no intervals consists of the empty tuple, so it is not empty::

            sage: I = Intervals([])
            sage: I.is_empty()
            False
            sage: () in I
            True
        """
        return any(interval.is_empty() for interval in self.intervals)

    def is_open(self) -> bool:
        r"""
        Return whether all intervals are open.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals([Interval(0, 1, False, False), Interval(0, oo, False, False)]).is_open()
            True
            sage: Intervals([Interval(0, 1, False, False), Interval(0, oo)]).is_open()
            False
        """
        return all(interval.is_open() for interval in self.intervals)

    def is_closed(self) -> bool:
        r"""
        Return whether all intervals are closed.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals([Interval(0, 1), Interval(0, oo)]).is_closed()
            True
            sage: Intervals([Interval(0, 1), Interval(0, 1, False, True)]).is_closed()
            False
        """
        return all(interval.is_closed() for interval in self.intervals)

    def is_unbounded(self) -> bool:
        r"""
        Return whether any interval is unbounded.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals([Interval(0, 1), Interval(0, oo)]).is_unbounded()
            True
            sage: Intervals([Interval(0, 1), Interval(-1, 1)]).is_unbounded()
            False
        """
        return any(interval.is_unbounded() for interval in self.intervals)

    def is_bounded(self) -> bool:
        r"""
        Return whether all intervals are bounded.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals([Interval(0, 1), Interval(-1, 1)]).is_bounded()
            True
            sage: Intervals([Interval(0, 1), Interval(0, oo)]).is_bounded()
            False
        """
        return not self.is_unbounded()

    def is_pointed(self) -> bool:
        r"""
        Return whether all intervals are pointed.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals([Interval(0, 0), Interval(1, 1)]).is_pointed()
            True
            sage: Intervals([Interval(0, 0), Interval(0, 1)]).is_pointed()
            False
        """
        return all(interval.is_pointed() for interval in self.intervals)

    def __bool__(self) -> bool:
        return not self.is_empty()

    def an_element(self):
        r"""
        Return an element from each interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals([Interval(0, 1), Interval(2, oo, False, False)]).an_element()
            [0, 3]
        """
        return [interval.an_element() for interval in self.intervals]

    def simplest_element(self):
        r"""
        Return the simplest element from each interval.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals([Interval(1/3, 1/2), Interval(-oo, -3/2, False, False)]).simplest_element()
            [1/2, -2]
        """
        return [interval.simplest_element() for interval in self.intervals]

    def __iter__(self):
        return iter(self.intervals)

    @classmethod
    def random(cls, length: int, ring=QQ) -> Intervals:
        r"""
        Generate a random list of intervals.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals.random(3) # random
            [0, +oo) x (-5, 2) x (0, 1]

        TESTS:

        The result is determined by the random seed of Sage::

            sage: set_random_seed(1)
            sage: I = Intervals.random(10)
            sage: set_random_seed(1)
            sage: I == Intervals.random(10)
            True
        """
        return cls([Interval.random(ring) for _ in range(length)])

    @classmethod
    def from_bounds(cls, lower: list, upper: list, lower_closed: bool = True, upper_closed: bool = True) -> Intervals:
        r"""
        Return intervals that are determined by bounds.

        EXAMPLES::

            sage: from certlin import *
            sage: Intervals.from_bounds([0, -5, 0], [1, 2, +oo])
            [0, 1] x [-5, 2] x [0, +oo)
            sage: Intervals.from_bounds([0, -5, 0], [1, 2, +oo], False, False)
            (0, 1) x (-5, 2) x (0, +oo)
            sage: Intervals.from_bounds([0, -5, 0], [1, 2, +oo], True, False)
            [0, 1) x [-5, 2) x [0, +oo)
            sage: Intervals.from_bounds([0, -5, 0], [1, 2, +oo], [True, False, True], [True, True, False])
            [0, 1] x (-5, 2] x [0, +oo)

        TESTS::

            sage: Intervals.from_bounds([0, 1, 2], [1, 2])
            Traceback (most recent call last):
            ...
            ValueError: Numbers of lower bounds, upper bounds and closedness flags must agree.
            sage: Intervals.from_bounds([0, 1], [1, 2], [True], [True, False])
            Traceback (most recent call last):
            ...
            ValueError: Numbers of lower bounds, upper bounds and closedness flags must agree.
        """
        length = len(lower)
        if lower_closed is True:
            lower_closed = [True] * length
        elif lower_closed is False:
            lower_closed = [False] * length

        if upper_closed is True:
            upper_closed = [True] * length
        elif upper_closed is False:
            upper_closed = [False] * length

        if not len(upper) == len(lower_closed) == len(upper_closed) == length:
            raise ValueError("Numbers of lower bounds, upper bounds and closedness flags must agree.")
        return cls([Interval(*bounds) for bounds in zip(lower, upper, lower_closed, upper_closed)])
