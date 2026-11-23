# scientific_dart_analysis_plugin

<img src="doc/images/mascot.png" align="right" width="220" alt="scientific_dart_analysis_plugin mascot">

An analyzer plugin built on `package:analysis_server_plugin` providing static analysis diagnostics and IDE quick fixes for Scientific Dart (`package:ndarray`, `package:ndarray_ma`, `package:resource_scope`, `package:symbolic_dart`) consumers.

> **Pre-1.0 notice:** Rule names, diagnostics, and quick fixes may evolve across `0.x` releases.

## Installation & Configuration

Add `scientific_dart_analysis_plugin` to the top-level `plugins:` section of your package or workspace root `analysis_options.yaml` (requires Dart `^3.11.0`):

```yaml
plugins:
  scientific_dart_analysis_plugin: ^0.1.0
```

> Restart the Dart Analysis Server in your IDE after changing the `plugins:` section of `analysis_options.yaml`.

### Disabling Individual Rules

All rules are enabled by default. Disable specific rules under `diagnostics:`:

```yaml
plugins:
  scientific_dart_analysis_plugin:
    version: ^0.1.0
    diagnostics:
      ndarray_hot_loop_element_indexing: false
      symbolic_lambdify_in_loop: false
```

### Suppressing a Diagnostic in Source Code

Prefix the diagnostic name with `scientific_dart_analysis_plugin/`:

```dart
// ignore: scientific_dart_analysis_plugin/ndarray_equality_operator
final sameInstance = a == b;

// ignore_for_file: scientific_dart_analysis_plugin/ndarray_hot_loop_element_indexing
```

## Rules & Quick Fixes

### Scope, Memory, & View Lifecycle

| Rule | Severity | Quick Fix | Description |
| :--- | :--- | :--- | :--- |
| `ndarray_unescaped_scope_return` | Warning | `.detachToParentScope()` / `.copy().detachToParentScope()` | Flags `NDArray` / `ScopedResource` instances (or views of them) allocated in `NDArray.scope` / `NDArray.using` that escape without being detached. |
| `ndarray_view_lifecycle_misuse` | Warning | Insert `.copy()` | Flags detaching a zero-copy view or returning a view from `NDArray.returning`. |
| `ndarray_loop_reassignment_leak` | Warning | — | Flags reassigning an outer `NDArray` variable in a loop without `out:`, `.dispose()`, or a per-iteration `NDArray.scope`. |
| `ndarray_identity_cast_dispose` | Warning | — | Flags disposing/detaching an identity-returning cast (`asType(..., copy: false)`, `castNDArray`, etc.) without `!identical(result, source)`. |
| `ndarray_sendable_borrow_outlives_scope` | Warning | — | Flags `.toSendableBorrow()` in a synchronous or non-awaiting `NDArray.scope`. |
| `ndarray_from_pointer_dangling_arena` | Warning | — | Flags returning an `NDArray.fromPointer` view from a `try`/`finally` or `using` block that frees the underlying pointer/arena. |
| `scoped_resource_unawaited_in_scope` | Warning | — | Flags unawaited `Future`-returning calls referencing a local `ScopedResource` inside `NDArray.scope`. |

### DType & API Contracts

| Rule | Severity | Quick Fix | Description |
| :--- | :--- | :--- | :--- |
| `ndarray_equality_operator` | Warning | `.equals(...)` / `identical(...)` | Flags `a == b` and `a != b` on `NDArray` instances (which check reference identity rather than values). |
| `ndarray_uint64_signed_comparison` | Warning | `uint64Compare(...)` | Flags signed relational operators (`<`, `<=`, `>`, `>=`, `.compareTo`) on `NDArray<Uint64>` elements. |
| `ndarray_broadcast_view_as_out` | Warning | — | Flags read-only `broadcastTo()` views passed as `out:` destination buffers. |
| `ndarray_mismatched_dtype_operands` | Warning | `.asType(DType.x)` / `*As(..., DType.x)` | Flags concrete dtype mismatches in same-dtype `NDArray` / `MaskedArray` operations and `out:` buffers. |
| `ndarray_unsupported_dtype_operation` | Warning | — | Flags bitwise, shift, modulo, or ordering operations on concrete dtypes rejected at runtime (e.g. complex ordering). |
| `ndarray_unwidened_dynamic_dtype` | Warning | `.asAnySpec` / `.asBitwiseDType` / `.asIntegerDType` | Flags unwidened `NDArray<DTypeTag>`, `NDArray<IntegerDType>`, or `NDArray<BitwiseDType>` operands passed to `SelfOf`- or projection-bounded APIs. |
| `ndarray_0d_reduction_indexing` | Warning | — | Flags non-empty coordinate indexing on the 0-D result of an axis-less reduction (use `.scalar` or `[]`). |
| `nditer_coords_aliasing_or_mutation` | Warning | — | Flags storing or mutating `NDIter.coords` in-place without copying (`List.of(iter.coords)`). |
| `ndarray_lost_mutation_on_copy` | Warning | — | Flags in-place mutating calls on immediately discarded copies (`.flatten()`, `.copy()`, `.asType()`). |

### Performance

| Rule | Severity | Quick Fix | Description |
| :--- | :--- | :--- | :--- |
| `ndarray_hot_loop_element_indexing` | Info | — | Highlights element-by-element `NDArray` indexing inside nested loops. |
| `symbolic_lambdify_in_loop` | Info | — | Highlights loop-invariant `.lambdify()` compilation inside loops. |

## License

This package is licensed under the **[Apache License, Version 2.0](LICENSE)**.

## Disclaimer

This is not an official Google product.
