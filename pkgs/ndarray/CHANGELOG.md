## 0.4.0-wip

- **In-Memory `.npy`/`.npz` Serialization & `dart2wasm` Interop**:
  - Added `saveBytes`, `loadBytes`, `savezBytes`, and `loadzBytes` in `package:ndarray` for browser- and memory-friendly NumPy `.npy`/`.npz` serialization over `Uint8List` (with native `miniz` heap/memory ZIP support for uncompressed and compressed `.npz` archives).
  - Accelerated `dart2wasm` bulk byte transfers (`fromBytes`, `toBytes`, `fromTypedData`, `toTypedData`, and in-memory `.npy`/`.npz` I/O) with 8-byte `Uint64` copy loops in `wasm_pointer_lists.dart`.
  - Normalized native `malloc`/`calloc` `ArgumentError` failures in `NDArray.create` to `OutOfMemoryError` across VM and `wasm32`.
  - Added shared browser/Worker/Node ES-module loader [`web/ndarray_wasm_loader.mjs`](web/ndarray_wasm_loader.mjs), WebAssembly documentation ([`doc/wasm.md`](doc/wasm.md)), and SLSA-attested `native_math-wasm32-wasi.wasm` release artifact generation with exported-symbol and embedded source-hash verification.
- **Android & iOS Native Support**:
  - Added Android (`arm64`, `x64`, NDK API >= 24, 16 KB page alignment) and iOS (`iphoneos-arm64`, `iphonesimulator-arm64`, `iphonesimulator-x64`, iOS >= 13.0) native build hook cross-compilation and 10-target prebuilt artifact support, and declared `android` and `ios` in `pubspec.yaml` `platforms:`.
- **Performance (`setNumThreads`, Divide-and-Conquer SVD, & SIMD Binary Arithmetic)**:
  - Fixed `setNumThreads` so calling it before allocating the first `NDArray` is no longer overwritten back to 1 thread by one-time OpenBLAS initialization.
  - Switched `svd` and `svdValues` from QR-iteration `LAPACKE_*gesvd` to divide-and-conquer `LAPACKE_*gesdd`, eliminated redundant per-slice zero-initialized temporaries and copy-backs, and used direct column-major transposed calls for real `svd` and all `svdValues` to avoid LAPACKE row/column transposes.
  - Vectorized contiguous same-type binary `add`, `subtract`, `multiply`, and `divide` kernels in `custom_ufuncs.cpp` using alignment-peeled Google Highway SIMD.
- **Breaking — Typed `NDArray<T> operator []`, Simplified `Mask`, & Tightened Setters**:
  - Changed `NDArray.operator [](Object spec)` to always return `NDArray<T>` (instead of `dynamic`). Full-rank coordinate lookups (e.g. `a[[i, j]]`) return 0-D shared-memory views; extract Dart scalars via `.scalar` (e.g. `a[[i, j]].scalar`) or `getCell([i, j])`.
  - Standardized `operator []` and `operator []=` to treat `List` specs uniformly as per-axis selectors (e.g. `a[[1]]` on a 2-D array selects row 1; use `Indices([i, j])`, an integer `NDArray`, or `take` for fancy selection along axis 0).
  - Removed `BooleanMask` in favor of `const Mask(NDArray<Boolean> mask)` and unified full-shape and 1-D axis `Mask` handling across `operator []` and `operator []=`.
  - Tightened `setByMask` (`NDArray<Boolean>`, `NDArray<T>`) and `setIndices` (`NDArray<IntegerDType>`, `NDArray<T>`), and added element-typed `setByMaskScalar` / `setIndicesScalar` extension methods on `NDArrayElements<T, E>` (with untyped fallbacks on `NDArrayBaseElements`).
- **`TypedData` & Raw-Bytes Interop**:
  - Added `NDArray.fromTypedData` and `NDArray.fromBytes` bulk-copy factories (respecting subview `offsetInBytes`/`lengthInBytes` and normalizing non-zero `Boolean` bytes to `1`).
  - Added `toBytes()`, `asBytesView()`, and concrete per-dtype extensions (`NDArrayFloat64TypedData` … `NDArrayBooleanTypedData`, plus `NDArrayBaseTypedData`) exposing `toTypedData()`, `asTypedDataView()`, and `withTypedData(...)` with unmodifiable views when `isWriteable == false` and root owner GC retention.
  - Fast-pathed `NDArray.fromList` (delegating to `fromTypedData` on matching typed lists) and `toList()`, and fixed `_attachDataOwner` GC retention for `Float16List` / `BFloat16List`.
- **`eig` / `eigValues` Boolean Promotion & Documentation Fixes**:
  - Removed leftover `UnimplementedError` guards in `eig` and `eigValues` so `DType.boolean` matrices promote via `float64` → `complex128` like integer inputs.
  - Fixed `README.md` feature-list drift for DSP, window functions, distance metrics, and polynomials.
- **Breaking — Idiomatic Dart `camelCase` Public API & Alias Deduplication**:
  - Standardized the entire public API of `package:ndarray` to idiomatic Dart `camelCase`, removed all `snake_case` functions/parameters/aliases, removed duplicate type/enum/function aliases, privatized the accidental `r_median_helper` export, removed `ignore_for_file: non_constant_identifier_names` from all non-FFI operation libraries, and enforced public naming invariants via AST tests.
  - Because `package:ndarray` is pre-1.0, legacy aliases were removed directly without deprecation shims.

  **Rename & Removal Table (Old → New)**

  | Category | Old | New |
  | --- | --- | --- |
  | **Removed `snake_case` aliases & leaks** | `diag_indices`, `diag_indices_from` | `diagIndices`, `diagIndicesFrom` |
  | | `mask_indices` (`mask_func:`) | `maskIndices` (`maskFunc:`) |
  | | `ravel_multi_index` (`multi_index:`) | `ravelMultiIndex` (`multiIndex:`) |
  | | `sparse_indices`, `unravel_index` | `sparseIndices`, `unravelIndex` |
  | | `tril_indices`, `tril_indices_from` | `trilIndices`, `trilIndicesFrom` |
  | | `triu_indices`, `triu_indices_from` | `triuIndices`, `triuIndicesFrom` |
  | | `matrix_rank`, `nelder_mead`, `var_` | `matrixRank`, `nelderMead`, `variance` |
  | | `r_median_helper` | *(removed; internal helper)* |
  | **Renamed `snake_case` functions** | `take_along_axis`, `put_along_axis` | `takeAlongAxis`, `putAlongAxis` |
  | | `matrix_power`, `multi_dot`, `expand_dims` | `matrixPower`, `multiDot`, `expandDims` |
  | | `nan_to_num` (`posinf:`, `neginf:`) | `nanToNum` (`posInf:`, `negInf:`) |
  | | `root_scalar`, `count_nonzero` | `rootScalar`, `countNonzero` |
  | | `array_split`, `split_at`, `array_split_at` | `arraySplit`, `splitAt` |
  | | `hsplit_at`, `vsplit_at`, `dsplit_at` | `hsplitAt`, `vsplitAt`, `dsplitAt` |
  | **Types, enums & duplicate aliases** | `NdArrayException`, `LinAlgError`, `IndexSpec` | `NDArrayException`, `LinAlgException`, `Selector` |
  | | `PaddingMode`, `PadMode.minimum` / `PadMode.maximum` | `PadMode`, `PadMode.min` / `PadMode.max` |
  | | `svdvals`, `interpolate`, `conjugate`, `fix` | `svdValues`, `interp`, `conj`, `trunc` |
  | | `mod`, `modAs` | `remainder`, `remainderAs` |
  | | Top-level `reduce`, `accumulate`, `reduceat`, `at` | `reduceUfunc`, `accumulateUfunc`, `reduceAtUfunc`, `atUfunc` *(short methods remain on `UfuncNDArrayExtension`)* |
  | | `UnaryOp.{absolute,fabs}`, `UnaryOp.conjugate` | `UnaryOp.abs`, `UnaryOp.conj` |
  | | `UnaryOp.{degrees,radians}`, `UnaryOp.bitwiseNot` | `UnaryOp.{rad2deg,deg2rad}`, `UnaryOp.invert` |
  | | `UnaryOp.{arcsin,arccos,arctan,arcsinh,arccosh,arctanh}` | `UnaryOp.{asin,acos,atan,asinh,acosh,atanh}` |
  | | `UnaryOp.{isnan,isinf,isfinite}` | `UnaryOp.{isNan,isInf,isFinite}` |
  | | `BinaryOp.{arctan2,copysign}` | `BinaryOp.{atan2,copySign}` |
  | **Predicates, methods & functions** | `isnan`, `isinf`, `isfinite`, `isin` | `isNan`, `isInf`, `isFinite`, `isIn` |
  | | `astype`, `NDArray.astype` | `asType`, `NDArray.asType` |
  | | `NDArray.swapaxes`, `NDArray.moveaxis` | `NDArray.swapAxes`, `NDArray.moveAxis` |
  | | `UfuncNDArrayExtension.reduceat`, `reduceatUfunc` | `UfuncNDArrayExtension.reduceAt`, `reduceAtUfunc` |
  | | `eigvals`, `eigvalsh` | `eigValues`, `eigValuesH` |
  | | `copysign`, `copysignAs` | `copySign`, `copySignAs` |
  | **Parameters & record fields** | `keepdims`, `minlength`, `rowvar` | `keepDims`, `minLength`, `rowVar` |
  | | `fweights`, `aweights` | `fWeights`, `aWeights` |
  | | `axisa`, `axisb`, `axisc` | `axisA`, `axisB`, `axisC` |
  | | `maxiter`, `maxfev`, `fprime` | `maxIter`, `maxFev`, `fPrime` |
  | | `posinf`, `neginf`, `mask_func`, `multi_index` | `posInf`, `negInf`, `maskFunc`, `multiIndex` |
  | | `slogdet`: `.logabsdet`, `outLogdet:`, `OutLogdet` | `.logAbsDet`, `outLogAbsDet:`, `OutLogAbsDet` |
  | | `hanning(M)` / `hamming(M)` | `hanning(m)` / `hamming(m)` |

  - **Note for tests using `package:test`**: `isIn` shares a name with `package:matcher`'s `isIn` (re-exported by `package:test/test.dart`). In test files that call `isIn`, disambiguate with an import prefix (`import 'package:ndarray/ndarray.dart' as nd;`) or `hide isIn`.
- **Licensing & `pub.dev` Metadata**:
  - Restored `LICENSE` to canonical Apache License 2.0 text so `pana` / `pub.dev` recognizes `Apache-2.0`, and moved bundled third-party notices (`Google Highway`, `miniz`) to `THIRD_PARTY_NOTICES`.
  - Expanded `pubspec.yaml` `description`, added `homepage` and `issue_tracker`, refined `topics` for `pub.dev` search discoverability, and added the live WebAssembly notebook callout and verified `ubuntu-latest` Dart AOT vs NumPy/SciPy benchmark results to `README.md`.

## 0.3.1

- **Scoped Resource Management (`NDArray.using` & `ResourceScope`)**:
  - Added `NDArray.using((scope) { ... })` (and re-exported `ResourceScope`) to support LIFO `scope.defer(...)` cleanup callbacks and `scope.escape(...)` promotion of one or more results (such as records) to the parent scope (#1, #2).
- **Breaking — Unified `linalg` Static Type Bounds & `Float64` Promotion**:
  - Unified `linalg` static type bounds (`InexactOf<R>`, `RealFloatOf<R>`, and `SelfOf<InexactOf<R>>`) and integer/`Boolean`/`Float16`/`BFloat16` promotion to `Float64` across `inv`, `det`, `slogdet`, `solve`, `pinv`, `cholesky`, `qr`, and `svd` (#6).
- **Expanded Linear Algebra (`svd(fullMatrices: false)`, `svdvals`, `matrix_rank`, `tensorsolve`, `tensorinv`) & Batched `linalg` Fast Paths**:
  - Added economy/reduced SVD (`svd(a, fullMatrices: false)`) and routed `pinv` through reduced SVD (#6).
  - Added `svdvals` (`svdValues`), `matrix_rank` (`matrixRank`), `tensorsolve`, and `tensorinv` to `linalg` (#6).
  - Eliminated per-slice `NDArray` view and workspace allocations in batched 3D+ `inv`, `det`, `slogdet`, `solve`, `cholesky`, `eigh`, `svdvals`, and `cond`, reusing preallocated column-major scratch buffers across batch slices (#9).
- **1D & Multi-Dimensional FFT Optimization**:
  - Optimized `fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `rfft2`, `irfft2`, `rfftn`, `irfftn`, `hfft`, and `ihfft` with unboxed FFI pointer loops, SIMD scaling, hoisted inner-stride transposes and strided copies, and direct `r2c` + Hermitian conjugate symmetry reconstruction for real inputs (#5, #11).
- **256-Bit Google Highway `HWY_AVX2` + Hardware FMA & Native C++/SIMD Vectorization**:
  - Enabled hardware FMA (`HWY_NATIVE_FMA=1`, `_mm256_fmadd_*`) on the 256-bit `HWY_AVX2` static target on x86_64 (`-mavx2 -mfma -mf16c` with `HWY_DISABLE_PEXT_ON_AVX2`) alongside `NEON` on ARM64 (#11).
  - Vectorized `sort`, `argsort` (radix + `vqsort_kv`), `partition`, `argpartition` (Floyd-Rivest SELECT), `argmax`, `argmin`, `nanargmax`, `nanargmin`, `median`, `nanmedian`, `percentile`, `nanpercentile`, `quantile`, `nanquantile`, `repeat`, `tile`, and `nonzero` in C++/Highway (#7, #9).
  - Vectorized transcendental and hyperbolic ufuncs (`exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `cbrt`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `atan2`, `hypot`, `logaddexp`, `logaddexp2`, `ldexp`, `frexp`, `sinc`, `i0`), complex arithmetic (`multiply`, `divide`, `abs`, `exp`, `sin`, `cos`), and IEEE 754 predicates (`isnan`, `isinf`, `isfinite`, `signbit`, `isclose`, `allclose`, `nan_to_num`) with Highway SIMD (#8, #9, #11).
  - Vectorized reductions and statistical/calculus kernels (`sum`, `prod`, `nansum`, `nanprod`, `nanmean`, `nanvar`, `nanstd`, `ptp`, `any`, `all`, `count_nonzero`, `cumsum`, `cumprod`, `nancumsum`, `nancumprod`, `diff`, `ediff1d`, `gradient`, `trapezoid`, `cumulative_trapezoid`, `interp`, `bincount`, `histogram`, `corrcoef`, `cov`), indexing (`take`, `put`, `compress`, `extract`, `place`, `putmask`, `fill_diagonal`, `packbits`, `unpackbits`, `atUfunc`), spatial distances (`pdist`, `cdist`, `squareform`), and financial vectorized `irr` (#7, #8, #9, #11).

## 0.3.0

- **Breaking — Layered Single-Slot DType Projections & `SelfOf<R>`**:
  - Introduced eight one-parameter projection interfaces: `RealOf<R>`, `ElementOf<E>`, `RealFloatOf<R>`, `ComplexOf<R>`, `InexactOf<R>`, `AccumulatorOf<R>`, `DoublePrecisionOf<R>`, and `DivideOf<R>`, plus the self-identity projection interface `SelfOf<R>` (each implementing `DTypeTag`), implemented by `DTypeSpec`.
  - Replaced the 8-positional-slot `DTypeSpec<...>` wildcard bounds across library operation signatures and operator extensions (e.g. `sin`, `sum`, `divide`, `abs`, `real`, `NDArrayDivide`, `NDArrayElements`) with the single relevant `*Of<R>` interface bound.
  - Bounded same-dtype binary and multi-array operations (`add`, `subtract`, `multiply`, `divide`, `matmul`, `dot`, `atan2`, `hypot`, `bitwiseAnd`, `gcd`, `concatenate`, `stack`, `vstack`, `hstack`, `pad`, `copyto`, `binaryUfunc`, `outerUfunc`, `multivariateNormal`, etc.) by `SelfOf<...>`. Because `DTypeSpec` implements `SelfOf` while the common supertypes of distinct concrete tags (`DTypeTag`, `BitwiseDType`, `IntegerDType`, or a shared projection interface such as `DoublePrecisionOf<Float64>` for `Float32`/`Int32`) do not, mixed-dtype calls such as `add(f64, f32)`, `add(i64, i32)`, `divide(i64, i32)`, `floatPower(f32, i32)`, `bitwiseAnd(i64, i32)`, and `concatenate([f64, f32])`, as well as mismatched output buffers such as `add(f64, f64, out: f32)`, are now rejected symmetrically at compile time in standard `dart analyze` while retaining a single type parameter `<T>` on dtype-preserving operations.
  - Multi-projection linear algebra operations (`slogdet`, `svd`, `eigh`) retain full `DTypeSpec` table bounds.
  - Public call sites with matching concrete dtypes preserve exact static type inference without requiring explicit type arguments or casts.

- **Breaking — True Division Projection (`DivideOf<R>` & `NDArrayDivide`)**:
  - Added `DivideOf<R>` (`DivideTag` in `DTypeSpec`) so `divide(a, b)` and `a / b` (`NDArrayDivide`, with `NDArrayBaseDivide` fallback on `NDArray<DTypeTag>`) both follow NumPy's `true_divide` rule statically and at runtime: integer and `Boolean` operands divide to `Float64`, while `Float16`, `BFloat16`, `Float32`, `Float64`, `Complex64`, and `Complex128` divide to themselves (fixing `Float16` and `BFloat16` `/` previously projecting `Float32` statically while returning half-floats at runtime).
  - Fixed `Boolean`'s `InexactOf` (`InexactTag`) projection from `Float32` to `Float64` to match runtime promotion in transcendental operations.

- **Breaking — Non-Generic `BitwiseDType` & `IntegerDType` Capability Markers (`AnyBitwiseSpec` & `AnyIntegerSpec`)**:
  - Converted `BitwiseDType` and `IntegerDType` into non-generic capability markers that statically pin constant projections across integer and boolean types:
    - `BitwiseDType` pins `RealFloatOf<Float64>`, `ComplexOf<Complex128>`, `InexactOf<Float64>`, `DoublePrecisionOf<Float64>`, and `DivideOf<Float64>`.
    - `IntegerDType` extends `BitwiseDType` and additionally pins `ElementOf<int>`.
    - Neither marker pins `RealOf` or `AccumulatorOf`, which differ per integer tag; those remain specified only by each tag's `DTypeSpec` row.
  - All eight integer tags (`Int64` through `Uint8`) implement `IntegerDType`, and `Boolean` implements `BitwiseDType`.
  - Constrained `bitwiseAnd`, `bitwiseOr`, `bitwiseXor` (`T extends SelfOf<RealOf<BitwiseDType>>`) and `invert` (`T extends RealOf<BitwiseDType>`), `leftShift`, `rightShift`, `gcd`, `lcm` (`T extends SelfOf<RealOf<IntegerDType>>`), rejecting floating-point and complex arrays (as well as widened `NDArray<AnySpec>`) at compile time.
  - The operator extensions stay on the markers (`NDArrayBitwise<T extends BitwiseDType>` for `&`, `|`, `^`, `~`; `NDArrayShift<T extends IntegerDType>` for `<<`, `>>`), so concrete integer/boolean arrays, `NDArray<IntegerDType>` / `NDArray<BitwiseDType>` least upper bounds and marker-bounded generic code keep the operators. The new `NDArrayBitwiseSpec` / `NDArrayShiftSpec` extensions provide the same operators on the run-time-checked rows below.
  - Added `AnyBitwiseSpec` and `AnyIntegerSpec` (`DTypeSpec` rows whose `RealTag` is `BitwiseDType` / `IntegerDType`), changed `asBitwiseDType` to return `NDArray<AnyBitwiseSpec>` and `asIntegerDType` to return `NDArray<AnyIntegerSpec>` so run-time-typed arrays satisfy both the capability and the `SelfOf` bounds, and simplified `asAnySpec` to a zero-allocation cast.
  - Heterogeneous collections and least upper bounds (LUBs) such as `[i64, i32]` (`List<NDArray<IntegerDType>>`) and `[i32, b]` (`List<NDArray<BitwiseDType>>`) preserve their pinned unary projections statically without requiring `.asAnySpec` (e.g., `sin([i64, i32].first)` statically infers `NDArray<Float64>`), while rejecting mixed-dtype binary or concatenation calls (`add(i64, i32)`, `concatenate([i64, i32])`) via `SelfOf`. Because the markers do not implement `RealOf`, such values accept the bitwise *operators* but not the `bitwiseAnd` / `invert` / `gcd` *functions*; use `.asIntegerDType` / `.asBitwiseDType` for those.

- **Composable Row Bounds for Generic Code (`InexactSpec<R>`, `DivideSpec<R>`, `DoublePrecisionSpec<R>`)**:
  - `SelfOf<X>` is not a subtype of `X`, so a helper bounded by `T extends SelfOf<InexactOf<R>>` can call `atan2(a, b)` but not `sin(a)`. Added `DTypeSpec` row aliases that pin a single projection slot — `InexactSpec<R>`, `DivideSpec<R>`, `DoublePrecisionSpec<R>` — alongside `AnySpec`, `AnyBitwiseSpec` and `AnyIntegerSpec`: a row implements both `SelfOf` and the projection, still rejects the LUB of two distinct tags, and infers `R` at call sites exactly like the `SelfOf` form (`genericSinOfSum<T extends InexactSpec<R>, R>(a, b)` on two `Int32` arrays returns `NDArray<Float64>`). Library signatures keep `SelfOf<...>` because its diagnostics name the one relevant projection.

- **Run-Time-Determined Result DTypes Default to `AnySpec`**:
  - `choose`, `multi_dot`, `lstsq`, `average`, `binaryUfunc`, `outerUfunc`, `unaryUfunc` and `UfuncNDArrayExtension.outer` type their result only through an optional `out:` / explicit type argument (`select` likewise through its optional `dtype:`). Their result type parameter is now bounded by `AnySpec` instead of `DTypeTag`, so without `out:` the result is `NDArray<AnySpec>` and composes with every operation (`add(multi_dot([a, b]), c)`, `sin(multi_dot([a, b]))`) with run-time dtype validation, while `out: NDArray<Float32>` still infers `NDArray<Float32>`. A bare `NDArray<DTypeTag>` can no longer be passed as that `out:` (widen with `.asAnySpec`).

- **Breaking — `schur` / `complexSchur` Replace `schur(output: SchurForm)`**:
  - `schur(a)` now computes the real Schur form with the exact static result dtype `InexactOf` of the input (`float64`, `float32`, `complex128`, `complex64` preserved; integers, `Boolean` and half-precision floats computed in `float64`), and the new `complexSchur(a)` computes the complex Schur form with the `ComplexOf` projection (`complex64` for `float32` / `complex64`, `complex128` otherwise). The `SchurForm` enum and the `output:` parameter are removed; `Boolean` input is now promoted like integer input instead of throwing.

- **Breaking — `out:` Buffers Are Checked at Compile Time (`Out extends T`)**:
  - Every function whose `out:` dtype must equal an input's dtype or a projection of it now types that buffer by a dependent type parameter declared last: `sort<T extends DTypeTag, Out extends T>(NDArray<T> a, {NDArray<Out>? out})`, `sin<R extends DTypeTag, Out extends R>(NDArray<InexactOf<R>> x, {NDArray<Out>? out})`, `divide<T extends SelfOf<DivideOf<R>>, R extends DTypeTag, Out extends R>`, `sumAs<T, R, Out extends R>(a, DType<R> dtype, {NDArray<Out>? out})`, `schur<R, OutT extends R, OutZ extends R>`, `eig<R, OutEigenvalues extends R, OutEigenvectors extends R>`, `svd<T, R, OutU extends T, OutS extends R, OutVh extends T>` (one parameter per field of a record-typed `out`), `modf<R, Out1 extends R, Out2 extends R>`, and so on across ~220 functions. Previously `sort(f64, out: f32)` inferred `T = DTypeTag` and failed at run time; it is now a compile-time `could_not_infer` error, while `sort(f64)`, `sort(f64, out: f64)`, `sort(dyn)` and `T extends DTypeTag` generic callers are unchanged. Return types are unchanged (`NDArray<T>` / `NDArray<R>`). The same-dtype binary functions (`add`, `matmul`, ...) did not need this: their `SelfOf`-bounded `T` already rejects a mismatched `out:`.
  - Creation-style functions whose dtype is chosen only by an optional `dtype:` — `uniform`, `randint`, `normal`, `exponential`, `poisson`, `binomial`, `multinomial`, `indices`, `hanning`, `hamming` and the `RandomGenerator` methods — are instead bounded by `T extends AnySpec` with `out: NDArray<T>`, so `dtype: DType.float32` or `out: f32` alone infers `NDArray<Float32>`, `uniform(shape, dtype: DType.float64, out: f32)` is rejected, and the default result is the composable `NDArray<AnySpec>`.
  - Added `DType.asAnySpec` (the `DType` counterpart of `NDArray.asAnySpec`) for passing a run-time-chosen dtype to these functions.

- **Mixed-DType `*As` Binary Operations & Expanded `*As` Coverage**:
  - Allowed mixed input dtypes (`<Ta, Tb, R>`) in `addAs`, `subtractAs`, `multiplyAs`, and `divideAs` when the target `DType<R>` is explicitly specified, dispatching directly to single-pass mixed-dtype C++/SIMD kernels when the kernel output matches `dtype`.
  - Added `floorDivideAs`, `remainderAs`, `modAs`, `fmodAs`, `divmodAs`, `powerAs`, `floatPower`, `floatPowerAs`, `minimum`, `minimumAs`, `maximum`, `maximumAs`, `fmin`, `fminAs`, `fmax`, `fmaxAs`, `matmulAs`, `dot`, `dotAs`, `tensordotAs`, `innerAs`, `vdotAs`, `kronAs`, `outerAs`, `crossAs`, `atan2As`, `hypotAs`, `logaddexpAs`, `logaddexp2As`, `copysignAs`, `heavisideAs`, `gcdAs`, `lcmAs`, `bitwiseAndAs`, `bitwiseOrAs`, `bitwiseXorAs`, `leftShiftAs`, and `rightShiftAs`.

- **`dart2wasm` FFI Compatibility**:
  - Updated `r_nanmedian_complex128` and `r_nanmedian_complex64` C/C++ reduction kernels and `@ffi.Native` bindings to write results via an output pointer (`cpx_t*` / `cpx_f_t*`) rather than returning `ffi.Struct` by value, satisfying `dart2wasm`'s `@ffi.Native` restrictions.

- **Native C++ Kernel Size & Compile-Time Optimization**:
  - Factored `s_cast_generic`, `ndarray_compare`, `s_histogram_uniform`, `s_histogram_binsearch`, and masked/overlapping ufunc loops in `hook/custom_ufuncs.cpp` to eliminate quadratic template instantiation and cold-loop unrolling, reducing native library binary size by ~74% (from ~19 MB to ~5 MB) and C++ source-build compile time by ~20x while preserving contiguous SIMD fast paths.

- **Migration Guide**:
  - **Explicit type arguments on `out:`-bearing functions**: `sin<Float64>(x)`, `sumAs<Int32, Int64>(a, DType.int64)`, `schur<Float64, Float64>(a)` no longer match the parameter count. Drop them — inference produces the same types — or add the new trailing parameter(s).
  - **`out:` buffers must match statically**: create the buffer with the concrete dtype of the input (`NDArray.zeros(shape, DType.float64)` for a `Float64` input), or, when the dtype is only known at run time, widen both the input and the buffer with `.asAnySpec` so the dtype is validated at run time as before. An `NDArray<DTypeTag>` input still accepts any `out:` (`sort(dyn, out: f32)`).
  - **Creation functions with a run-time dtype**: pass `dtype: dt.asAnySpec` (or declare dtype lists as `<DType<AnySpec>>[...]`); a `DType<DTypeTag>` argument no longer compiles for `uniform`, `hanning`, etc.
  - **Wildcard Bounds**: Replace generic helper bounds that previously spelled 8-slot wildcards such as `T extends DTypeSpec<DTypeTag, Object?, DTypeTag, DTypeTag, R, DTypeTag, DTypeTag, DTypeTag>` with the single relevant projection interface, e.g. `T extends InexactOf<R>` (for transcendental and math operations), `T extends AccumulatorOf<R>` (for `sum`/`prod`), `T extends DivideOf<R>` (for division), `T extends ElementOf<E>` (for element extraction), `T extends RealFloatOf<R>`, `T extends ComplexOf<R>`, or `T extends DoublePrecisionOf<R>`.
  - **Generic Helpers Calling Same-DType Operations**: A helper that forwards arrays of one type parameter `T` to `add`, `matmul`, `concatenate`, `gcd`, `atan2`, etc. must bound `T` the same way the callee does: `T extends SelfOf<DTypeTag>`, `T extends SelfOf<RealOf<IntegerDType>>`, or `T extends SelfOf<InexactOf<R>>`. `T extends DTypeTag` and `T extends IntegerDType` no longer compile for those calls. If the helper also needs a projecting unary operation on the same `T` (`sin`, `invert`, `/`), bound it by the corresponding row instead — `AnySpec`, `InexactSpec<R>`, `DivideSpec<R>`, `DoublePrecisionSpec<R>`, `AnyBitwiseSpec`, `AnyIntegerSpec` — and prefer the function forms (`invert(a)`, `bitwiseAnd(a, b)`) over the operators there, which resolve to the non-generic `*Spec` extensions and widen to the row.
  - **Calling Same-DType Operations on Widened `NDArray<DTypeTag>`**: Passing dynamically-typed `NDArray` (`NDArray<DTypeTag>`), `NDArray<BitwiseDType>`, or `NDArray<IntegerDType>` directly to `add`, `matmul`, `concatenate`, etc. requires widening to `NDArray<AnySpec>` (via `.asAnySpec`, or by creating the array with a `DType<AnySpec>`), `NDArray<AnyBitwiseSpec>` (via `.asBitwiseDType`), or `NDArray<AnyIntegerSpec>` (via `.asIntegerDType`), or using the `*As` variants (`addAs`, `matmulAs`, ...) with an explicit target `DType<R>`.
  - **`schur(a, output: SchurForm.complex)`** becomes `complexSchur(a)`; `schur(a, output: SchurForm.real)` and explicit `schur<T, R>(a)` type arguments become `schur(a)`.
  - **Capability Marker Type Arguments**: Remove generic type arguments from `BitwiseDType<...>` and `IntegerDType<...>`. Reference them as plain non-generic markers (`BitwiseDType`, `IntegerDType`) or use `AnyBitwiseSpec` / `AnyIntegerSpec` when `SelfOf` compatibility is required.
  - **Element Access on `NDArray<BitwiseDType>` / `NDArray<AnyBitwiseSpec>`**: Static element-access expressions (`asBitwiseDType.toList()`, `getCell`, `scalar`) on `NDArray<BitwiseDType>` / `NDArray<AnyBitwiseSpec>` now infer `List<dynamic>` / `dynamic` rather than `List<Object>` / `Object`. This occurs because `BitwiseDType` encompasses both integer tags (`ElementOf<int>`) and `Boolean` (`ElementOf<bool>`), and Dart interface type parameters are invariant. When integer element types are needed, use `NDArray<IntegerDType>` or `.asIntegerDType` (which provides `ElementOf<int>`).

## 0.2.0

- **64-Bit Array Dimensions, Strides, & Native Kernels**: Removed the 32-bit (`2^31 - 1`) element count, shape dimension, and stride ceiling across `NDArray` creation, slicing, broadcasting, `.npy`/`.npz` I/O, FFT (`package:pocketfft` `0.2.0`), and native C/C++ kernels (`int64_t`), with division-based 64-bit signed integer overflow checks.
- **Breaking — `NDArray<Int64>` Index, Count, & Choice Operations**: Widened `argsort`, `argpartition`, `searchsorted`, `argmax`, `argmin`, `nonzero`, `flatnonzero`, `argwhere`, `count_nonzero`, and `digitize` (along with `NDArray.argsort`, `NDArray.argmax`, `NDArray.argmin`, and 1-argument `where`) from `NDArray<Int32>` to `NDArray<Int64>` to match 64-bit NumPy `intp` (`argsortAs`, `argpartitionAs`, `searchsortedAs`, and `digitizeAs` remain available for explicit `DType.int32` outputs). Updated `select` and `multinomial` to default to `DType.int64` instead of `DType.int32`, and aligned `choose` and `select` with NEP 50 weak scalar promotion rules when mixing Dart `int` scalars with narrow integer arrays.
- **64-Bit Index Generation & Coordinate Utilities**: Added `unravel_index` (`unravelIndex`), `ravel_multi_index` (`ravelMultiIndex`), `indices`, `sparse_indices` (`sparseIndices`), `diag_indices` (`diagIndices`), `diag_indices_from` (`diagIndicesFrom`), `tril_indices` (`trilIndices`), `tril_indices_from` (`trilIndicesFrom`), `triu_indices` (`triuIndices`), `triu_indices_from` (`triuIndicesFrom`), `mask_indices` (`maskIndices`), and `IndexOrder`, all returning `NDArray<Int64>` coordinates.
- **OpenBLAS / LAPACK `blasint` Boundary Guards**: Added explicit LP64 32-bit `blasint` boundary checks across linear algebra and tensor contraction routines, throwing an `UnsupportedError` when matrix dimensions or leading strides exceed `2^31 - 1`.

## 0.1.0

- Initial release with N-dimensional arrays, slicing, broadcasting, BLAS/LAPACK linear algebra, and FFT.
