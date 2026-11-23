## 0.1.0-wip

- Initial release of `ndarray_ma`, providing strongly-typed masked N-dimensional arrays (`MaskedArray<T>`) for `package:ndarray` `0.4.0`.
- Added factories (`MaskedArray`, `MaskedArray.unmasked`, `MaskedArray.zeros`, `MaskedArray.ones`, `maskedInvalid`, `maskedEqual`, `maskedNotEqual`, `maskedGreater`, `maskedGreaterEqual`, `maskedLess`, `maskedLessEqual`, `maskedInside`, `maskedOutside`, `maskedWhere`).
- Added typed `MaskedArray<T> operator []` slicing/indexing, `operator []=` assignment, `filled`, `compressed`, `copy`, `equals`, `asType`, and shape views (`reshape`, `transpose`, `transposed`, `expandDims`, `squeeze`, `flatten`).
- Added element-wise arithmetic, safe division (automatically masking zero divisors), comparison, bitwise, shift, unary/binary math, `where`, `concatenate`, `clip`, and masked statistical reductions (`sum`, `prod`, `min`, `max`, `mean`, `variance`, `std`, `count`) using `package:ndarray` static dtype projections (`*Of<R>`, `SelfOf<R>`, `BitwiseDType`, `IntegerDType`) and `NDArray.scope` memory management.
