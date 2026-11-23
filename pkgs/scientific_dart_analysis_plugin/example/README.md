# Example Consumer Setup

Enable `scientific_dart_analysis_plugin` in your project's root `analysis_options.yaml`:

```yaml
plugins:
  scientific_dart_analysis_plugin:
    version: ^0.1.0
    diagnostics:
      # Optional: disable individual rules if desired.
      ndarray_hot_loop_element_indexing: false
```

With the plugin enabled, `dart analyze` and IDE analysis automatically flag issues such as unescaped `NDArray.scope` returns, reference-equality `==` on `NDArray`, mixed concrete dtypes, and view lifecycle errors:

```dart
import 'package:ndarray/ndarray.dart';

NDArray<Float64> badScopeReturn() {
  return NDArray.scope(() {
    final a = NDArray.zeros([4], DType.float64);
    return a; // Warning: ndarray_unescaped_scope_return (Quick fix: .detachToParentScope())
  });
}

bool badEquality(NDArray<Float64> a, NDArray<Float64> b) {
  return a == b; // Warning: ndarray_equality_operator (Quick fix: a.equals(b))
}
```

Run `dart run example/example.dart` from the package directory to list all registered rules programmatically.
