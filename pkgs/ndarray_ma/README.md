# ndarray_ma

<img src="doc/images/mascot.png" align="right" width="220" alt="ndarray_ma mascot">

Masked N-dimensional arrays (`MaskedArray<T>`) for [`package:ndarray`](https://pub.dev/packages/ndarray).

A `MaskedArray<T>` pairs an `NDArray<T>` with a boolean `NDArray<Boolean>` mask of the same shape, where `true` indicates a missing or invalid element. Arithmetic operations, math functions, and statistical reductions automatically bypass masked elements and propagate masks.

> **Pre-1.0 notice:** APIs may evolve across `0.x` releases.

## Features

- **Static & Runtime Type Preservation**: Uses the same `DTypeTag`, `*Of<R>` projection, `SelfOf<R>`, and `BitwiseDType` / `IntegerDType` bounds as `package:ndarray` (e.g., adding two `MaskedArray<Float64>` returns `MaskedArray<Float64>`, and `sum` on `MaskedArray<Int32>` returns `MaskedArray<Int64>`).
- **Scoped Memory Management**: Integrates with `NDArray.scope` and `.detachToParentScope()` / `.detachFromScope()` to release intermediate native buffers deterministically.
- **Custom Fill Values**: Preserves and coerces fill values across operations and conversions (`filled()`).
- **Safe Division**: True division, floor division, and remainder automatically mask zero divisors instead of failing.

## Installation

Add `ndarray_ma` with `dart pub add`:

```bash
dart pub add ndarray_ma
```

Or add it to your `pubspec.yaml`:

```yaml
dependencies:
  ndarray_ma: ^0.1.0
```

## Usage

### Creation & Masking

```dart
import 'package:ndarray_ma/ndarray_ma.dart';

void main() {
  NDArray.scope(() {
    final data = NDArray.fromList(
      [1.0, 2.0, 3.0, 4.0],
      [2, 2],
      DType.float64,
    );
    final mask = NDArray.fromList(
      [false, true, false, false],
      [2, 2],
      DType.boolean,
    );

    // Create from data and mask
    final marr = MaskedArray(data, mask, fillValue: -999.0);
    print(marr[[0, 0]].scalar); // 1.0
    print(marr[[0, 1]].scalar); // null (masked)

    // Factories
    final marrZeros = MaskedArray.zeros([2, 2], DType.float64);
    final marrInvalid = maskedInvalid(data); // Masks NaNs/Infs
    final marrEqual = maskedEqual(data, 2.0); // Masks elements equal to 2.0
    print(marrZeros.filled().toList());
    print(marrInvalid.compressed().toList());
    print(marrEqual.filled().toList());
  });
}
```

### Arithmetic

Arithmetic operations bypass masked elements and propagate masks:

```dart
import 'package:ndarray_ma/ndarray_ma.dart';

void main() {
  NDArray.scope(() {
    final a = MaskedArray(
      NDArray.fromList([1.0, 2.0], [2], DType.float64),
      NDArray.fromList([false, true], [2], DType.boolean),
    );
    final b = MaskedArray(
      NDArray.fromList([10.0, 20.0], [2], DType.float64),
      NDArray.fromList([false, false], [2], DType.boolean),
    );

    final res = a.add(b);
    print(res.filled().toList()); // [11.0, 1e+20] (masked element filled with default)
  });
}
```

### Reductions

Reductions ignore masked elements:

```dart
import 'package:ndarray_ma/ndarray_ma.dart';

void main() {
  NDArray.scope(() {
    final data = NDArray.fromList([1, 2, 3, 4], [4], DType.int32);
    final mask = NDArray.fromList(
      [false, true, false, false],
      [4],
      DType.boolean,
    );
    final marr = MaskedArray(data, mask);

    print(marr.sum().scalar); // 8 (1 + 3 + 4; 2 is masked)
    print(marr.mean().scalar); // 2.6666666666666665 (8 / 3)
  });
}
```

## License

This package is licensed under the **[Apache License, Version 2.0](LICENSE)**.

## Disclaimer

This is not an official Google product.
