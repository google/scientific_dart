# Web & WebAssembly (`dart2wasm`) Guide

`package:ndarray` runs on WebAssembly (`wasm32`) by compiling its C/C++ native stack (OpenBLAS, LAPACKE, PocketFFT, `miniz`, and Highway SIMD128 C++ kernels) into a single Wasm32-WASI reactor module (`native_math.wasm`) and calling it from Dart compiled with `dart compile wasm --extra-compiler-option=--enable-experimental-ffi`.

## Current Status & Constraints

- **Experimental compiler flag required**: `dart2wasm` FFI currently requires `--extra-compiler-option=--enable-experimental-ffi` (available in Dart `stable` `>= 3.11`, verified in CI on `Dart CI / Test on Wasm (dart2wasm)`).
- **`package:ffi` overlay required**: Upstream `package:ffi` intentionally targets native FFI only (`dart-lang/native#3812`) and imports `dart:io` unconditionally for `Platform.isWindows` plus `Pointer.asTypedList` for `Utf8`/`Utf16`. In this monorepo, `tool/build_wasm.dart` generates a small local `package:ffi` overlay at `.dart_tool/wasm_build/wasm_ffi_pkg` and a matching `.dart_tool/wasm_build/wasm_package_config.json`.
- **Single linear memory**: `dart2wasm`'s experimental FFI maps all `Pointer` addresses into one imported linear memory (`native_math.wasm`'s `memory` export). Composing `package:ndarray` with another independent native-Wasm package in the same app requires linking them into one Wasm module or waiting on multi-memory Wasm interop (`dart-lang/sdk#55856`, `dart-lang/native#325`).

## 1. Obtaining or Building `native_math.wasm`

### Option A: Prebuilt Release Artifact (with SLSA v1.0 Provenance)

Every `artifacts-v*` GitHub Release publishes `native_math-wasm32-wasi.wasm` alongside the native desktop/mobile binaries and `SHA256SUMS.txt`:

```bash
gh release download artifacts-v0.4.0 \
  --repo google/scientific_dart \
  --pattern 'native_math-wasm32-wasi.wasm'

gh attestation verify native_math-wasm32-wasi.wasm \
  --repo google/scientific_dart
```

### Option B: Build from Source in the Monorepo

`tool/build_wasm.dart` automatically downloads and SHA-256 verifies a pinned official `wasi-sdk-34` toolchain into `.dart_tool/wasm_sdk`, builds OpenBLAS (`WASM128`), PocketFFT, `miniz`, and `ndarray`'s C++ kernels, and links `.dart_tool/wasm_build/native_math.wasm`:

```bash
dart run tool/build_wasm.dart --build-only
```

To verify all exported `@ffi.Native` symbols and embedded `<PKG>_SOURCE_HASH` markers in the built module:

```bash
dart tool/check_native_symbols.dart --wasm .dart_tool/wasm_build/native_math.wasm
```

## 2. Writing Browser-Friendly Dart Code

Because browsers have no POSIX filesystem, use the in-memory `Uint8List` serialization APIs (`saveBytes`, `loadBytes`, `savezBytes`, `loadzBytes`) and `fromTypedData`/`toTypedData` or `fromBytes`/`toBytes` for data transfer:

```dart
import 'dart:typed_data';

import 'package:ndarray/ndarray.dart';

void main() {
  NDArray.scope(() {
    final a = NDArray.fromList([1.0, 2.0, 3.0, 4.0], [2, 2], DType.float64);
    final b = NDArray.fromList([5.0, 6.0, 7.0, 8.0], [2, 2], DType.float64);
    final product = matmul(a, b);

    // Serialize directly to in-memory .npy and compressed .npz bytes
    // without touching a POSIX filesystem.
    final Uint8List npyBytes = saveBytes(product);
    final restored = loadBytes(npyBytes);

    final Uint8List npzBytes = savezBytes({
      'product': product,
      'restored': restored,
    }, compressed: true);
    final archive = loadzBytes(npzBytes);
    final loadedProduct = archive['product']! as NDArray<Float64>;
    print(loadedProduct.toTypedData());
  });
}
```

## 3. Compiling with `dart compile wasm`

Compile your entrypoint using the Wasm package config (which points `package:ffi` at the Wasm-compatible overlay) and `--enable-experimental-ffi`:

```bash
dart compile wasm \
  --packages=.dart_tool/wasm_build/wasm_package_config.json \
  --extra-compiler-option=--enable-experimental-ffi \
  -O2 \
  app.dart \
  -o build/app.wasm
```

This emits `build/app.wasm` and `build/app.mjs`.

## 4. Loading in Browsers or Node.js (`ndarray_wasm_loader.mjs`)

`package:ndarray` ships a zero-dependency ES-module loader at [`web/ndarray_wasm_loader.mjs`](../web/ndarray_wasm_loader.mjs) that instantiates `native_math.wasm` and wires its linear memory, allocators, WASI shim, and `@ffi.Native` exports into the `dart2wasm` runtime.

### Browser / Web Worker

```javascript
import { instantiateDartWasmApp } from './ndarray_wasm_loader.mjs';
import * as dartSupport from './app.mjs';

await instantiateDartWasmApp({
  nativeMath: fetch('./native_math.wasm'),
  dartWasm: fetch('./app.wasm'),
  dartSupport,
});
```

### Node.js (`>= 22`, with `node:wasi` and WasmGC enabled by default)

```javascript
import fs from 'node:fs';
import { WASI } from 'node:wasi';
import { instantiateDartWasmApp } from './pkgs/ndarray/web/ndarray_wasm_loader.mjs';
import * as dartSupport from './build/app.mjs';

const wasi = new WASI({
  version: 'preview1',
  args: ['native_math.wasm'],
  preopens: { '.': process.cwd() },
});

await instantiateDartWasmApp({
  nativeMath: fs.readFileSync('.dart_tool/wasm_build/native_math.wasm'),
  dartWasm: fs.readFileSync('./build/app.wasm'),
  dartSupport,
  wasi,
});
```

## API Parity & Known Differences on `wasm32`

| Area | Behavior on `dart2wasm` (`wasm32`) |
| :--- | :--- |
| **Linear algebra, FFT, ufuncs, random, stats, sort, signal, polynomials** | Full numerical parity with VM/AOT (verified by `dart run tool/build_wasm.dart --test-all`). |
| **Bulk copy (`fromTypedData`, `toTypedData`, `fromBytes`, `toBytes`)** | Supported; uses pure-Wasm 8-byte bulk copies (`Uint64`/`ByteData`) across linear memory. |
| **Zero-copy native views (`asTypedDataView`, `asBytesView`, `withTypedData`)** | Throws `UnsupportedError` (WasmGC typed lists cannot alias Wasm linear memory zero-copy). Use `toTypedData()` / `toBytes()` instead. |
| **`.npy` / `.npz` I/O** | Use `saveBytes`, `loadBytes`, `savezBytes`, `loadzBytes` in browsers/Workers. File-path APIs (`save`, `load`, `savez`, `loadz`) work under Node WASI preopens and throw `FileSystemException` in browsers. |
| **Memory limits & OOM** | 32-bit Wasm linear memory (`<= 4 GiB`); failed allocations throw `OutOfMemoryError` matching Dart VM. |
| **Threading & Isolates** | OpenBLAS runs single-threaded (`NO_THREADING`) inside `wasm32-wasi`; Dart `Isolate` / `SendableNDArray` require native VM. |
