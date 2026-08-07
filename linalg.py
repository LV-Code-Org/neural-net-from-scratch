from typing import Callable, List, Union, Sequence, overload
import operator

Number = Union[int, float]


class Matrix():
    """A 2D matrix represented as a list of lists."""

    def __init__(self, data: List[List[Number]]):
        """creates a matrix from a 2d list"""
        if not all(isinstance(row, list) for row in data):
            raise ValueError("input data must be a 2d list structure")
        self.data = data
        self.rows = len(data)
        self.cols = len(data[0]) if self.rows > 0 else 0

    @staticmethod
    def zeros(rows: int, cols: int) -> 'Matrix':
        """creates a matrix of zeros with given dimensions"""
        return Matrix([[0.0 for _ in range(cols)] for _ in range(rows)])

    def transpose(self) -> 'Matrix':
        """returns the transpose of the matrix"""
        return Matrix(list(map(list, zip(*self.data))))

    def _elementwise_operation(
        self,
        other: "Matrix",
        operation: Callable[[Number, Number], Number]
    ) -> "Matrix":
        """performs an element-wise operation with another matrix"""

        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError("incompatible matrix dimensions")

        return Matrix([
            list(map(operation, self_row, other_row))
            for self_row, other_row in zip(self.data, other.data)
        ])

    # matrix operations

    def __add__(self, other: "Matrix") -> "Matrix":
        """adds two matrices element-wise"""
        return self._elementwise_operation(other, operator.add)

    def __sub__(self, other: "Matrix") -> "Matrix":
        """subtracts two matrices element-wise"""
        return self._elementwise_operation(other, operator.sub)

    def hadamard(self, other: "Matrix") -> "Matrix":
        """performs Hadamard product (element-wise multiplication)"""
        return self._elementwise_operation(other, operator.mul)

    @overload
    def __mul__(self, other: "Number") -> "Matrix": ...

    @overload
    def __mul__(self, other: "Matrix") -> "Matrix": ...

    @overload
    def __mul__(self, other: "Vector") -> "Vector": ...

    def __mul__(self, other: "Number | Matrix | Vector") -> "Matrix | Vector":
        """multiplies a matrix by a scalar, another matrix, or a vector"""

        if isinstance(other, (int, float)):
            return Matrix([
                [element * other for element in row]
                for row in self.data
            ])

        if isinstance(other, Vector):

            if self.cols != other.length:
                raise ValueError("incompatible matrix and vector dimensions")

            output = Vector.zeros(self.rows)
            for i in range(self.rows):
                total = 0.0
                for j in range(self.cols):
                    total += self.data[i][j] * other[j]
                output[i] = total
            return output

        if isinstance(other, Matrix):

            if self.cols != other.rows:
                raise ValueError("incompatible matrix dimensions")

            output = Matrix.zeros(self.rows, other.cols)
            for i in range(self.rows):
                for j in range(other.cols):
                    for k in range(self.cols):
                        output.data[i][j] += self.data[i][k] * other.data[k][j]
            return output

        raise TypeError(
            "unsupported operand type(s) for *: 'Matrix' and '{}'"
            .format(type(other).__name__)
        )

    def __rmul__(self, other: "Number") -> "Matrix":
        """scalar multiplication from the left"""
        return self.__mul__(other)

    # dunder notations

    def __str__(self) -> str:
        """string representation of the matrix"""
        result = "[ "
        for idx, row in enumerate(self.data):
            if idx != 0:
                result += "  "
            result += str(row) + " "
            if idx != self.rows - 1:
                result += "\n"
        result += "]"
        return result

    def __getitem__(self, idx: int) -> List[Number]:
        """returns a row of the matrix"""
        return self.data[idx]

    def __setitem__(self, idx: int, value: List[Number]):
        """sets a row of the matrix"""
        if not isinstance(value, list):
            raise ValueError("value must be a list")
        if len(value) != self.cols:
            raise ValueError(
                "value must have the same number of columns as the matrix")
        self.data[idx] = value

    def __iter__(self):
        """returns an iterator over the rows of the matrix"""
        return iter(self.data)

    def __eq__(self, other: object) -> bool:
        """checks if two matrices are equal"""
        return isinstance(other, Matrix) and self.data == other.data

    __repr__ = __str__

class Vector():
    """A column vector represented as a list of lists, where each inner list contains a 
    single scalar value. The vector isindexable as a sequence of scalars."""

    def __init__(self, data: List[Number]):
        """creates a column vector from a list of numbers"""
        if not isinstance(data, list):
            raise ValueError("input data must be a list")
        self.data = [[x] for x in data]
        self.transpose = data
        self.length = len(data)

    @staticmethod
    def zeros(length: int) -> 'Vector':
        """creates a vector of zeros with given length"""
        return Vector([0.0] * length)

    # vector operations

    def outer_product(self, other: "Vector") -> "Matrix":
        """computes the outer product of two vectors"""
        return Matrix([
            [self[i] * other[j] for j in range(other.length)]
            for i in range(self.length)
        ])

    def _elementwise_operation(
        self,
        other: "Vector",
        operation: Callable[[Number, Number], Number]
    ) -> "Vector":
        """performs an element-wise operation with another vector"""
        if self.length != other.length:
            raise ValueError("incompatible vector dimensions")
        return Vector([operation(a[0], b[0]) for a, b in zip(self.data, other.data)])

    def __add__(self, other: "Vector") -> "Vector":
        """adds two vectors element-wise"""
        return self._elementwise_operation(other, operator.add)

    def __sub__(self, other: "Vector") -> "Vector":
        """subtracts two vectors element-wise"""
        return self._elementwise_operation(other, operator.sub)

    def __mul__(self, other: "Number") -> "Vector":
        """multiplies a vector by a scalar"""
        if not isinstance(other, (int, float)):
            return NotImplemented
        return Vector([x[0] * other for x in self.data])

    def __rmul__(self, other: "Number") -> "Vector":
        """multiplies a vector by a scalar"""
        return self.__mul__(other)

    def hadamard(self, other: "Vector") -> "Vector":
        """performs Hadamard product (element-wise multiplication)"""
        return self._elementwise_operation(other, operator.mul)

    # dunder notations

    def __getitem__(self, idx: int) -> float:
        """returns the value at the given index"""
        return self.data[idx][0]

    def __setitem__(self, idx: int, value: float):
        """sets the value at the given index"""
        self.data[idx][0] = value

    def __str__(self) -> str:
        """string representation of the vector"""
        result = "[ "
        for idx, row in enumerate(self.data):
            if idx != 0:
                result += "  "
            result += str(row) + " "
            if idx != self.length - 1:
                result += "\n"
        result += "]"
        return result

    def __iter__(self):
        return iter(self.transpose)

    def __repr__(self):
        return str(self.transpose)
