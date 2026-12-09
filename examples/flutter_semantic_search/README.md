# On-Device Semantic Search & Live 2D PCA Map

![On-Device Semantic Search Demo](doc/demo.gif)

A Flutter showcase application running **real neural semantic search** and **live 2D PCA dimensionality reduction** in pure Dart + C/C++ native kernels—with **zero Python, zero ONNX Runtime, and zero TFLite**.

## What Is Running Under the Hood

- **Real Transformer Weights (`all-MiniLM-L6-v2`)**: Loads Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (`.safetensors`, 22M parameters, 6 transformer layers, 384-d embeddings) directly into `NDArray<Float32>` native memory via [`package:ndarray_transformer`](../../pkgs/ndarray_transformer).
- **Native BLAS & SIMD Acceleration**: Runs attention projections, LayerNorm, `erf`-based GELU, mean pooling, and cosine ranking on [`package:ndarray`](../../pkgs/ndarray) backed by **OpenBLAS** (`SGEMM`) and **Google Highway** runtime-dispatched SIMD (`AVX2`, `AVX-512`, `ARM NEON`, `Wasm128`).
- **Live 2D LAPACK SVD PCA Map**: Projects the 384-d corpus and live query embeddings onto top-2 principal axes in real time via `NDArray.scope` → `mean` → `subtract` → LAPACK `svd` → `matmul`.
- **Live Cosine Similarity Heatmap**: Computes the full $N \times N$ pairwise similarity matrix using `matmul(E, E.transposed)`.
- **Off-UI-Thread Worker (`Isolate` on Native · Web Worker on Web)**: Hosts the shared `SemanticIndex`, tokenizer, and BLAS/LAPACK execution in a persistent background Dart `Isolate` (native targets) or an ES-module Web Worker hosting `native_math.wasm` + `dart2wasm` `semantic_worker.wasm` (browser, with Cache API caching for the 87 MiB Hugging Face weights), using deterministic `ResourceScope` / `NDArray.scope` disposal.
- **Field-Notebook Personal Notes Vault & Live Editing**: Pairs a warm ruled-paper notebook pane (24 notes across `Recipes & Cooking`, `Travel & Outdoors`, `Books & Learning`, and `Home & Health`, 5 zero-keyword-overlap preset queries, and single/bulk `+ Add Note` ingestion) with the dark scientific 2D PCA Map, Cosine Matrix, and live WordPiece subword token strip.

## Observed Single-Query Latency

In-app `Stopwatch` readings from single queries on a 48-vCPU `Intel(R) Xeon(R) CPU @ 2.60 GHz` Linux x64 workstation running real `sentence-transformers/all-MiniLM-L6-v2` weights over the `24 × 384` personal notes vault (not a multi-run benchmark):

| Operation | Linux x64 AOT (`flutter build linux --release`) | Chrome WebAssembly (`Wasm128` Worker, same host) |
| --- | ---: | ---: |
| Single end-to-end semantic query (WordPiece + 6-layer MiniLM + cosine rank + 2D PCA) | **14.1 ms** *(8 tokens, shown below)* | **38.2 ms** *(13 tokens)* |
| Live 2D PCA fit (`mean` → `subtract` → LAPACK `svd` → `matmul`, 24 × 384) | **0.9 ms** | **7.0 ms** |

<details>
<summary>Static high-resolution screenshot (1280×760)</summary>

![On-Device Semantic Search Screenshot](doc/screenshot.png)

</details>

## Platform Verification Status

- **Built & verified**: Linux x64 (`flutter build linux --release`, plus Linux `flutter analyze` and `flutter test` in CI) and Web (`flutter build web --wasm` verified in headless Chrome with the Wasm128 Web Worker).
- **Scaffolded (not yet built or tested on hardware)**: `macos/`, `windows/`, `android/`, and `ios/` runner projects (including macOS network client entitlement, Android `INTERNET` permission, and iOS `Library/Caches` / Android app-private cache path resolution).

## Prerequisites

- [Flutter SDK](https://docs.flutter.dev/get-started/install) (`>=3.47.0`, Dart SDK `^3.14.0`)
- No C/C++ toolchain is required for standard builds: native assets download prebuilt SLSA-attested `artifacts-v0.4.0` binaries automatically on Linux, macOS, Windows, Android, and iOS. (Only source builds or compiling `native_math.wasm` locally require a native toolchain.)

## Running the App

```bash
cd examples/flutter_semantic_search
flutter pub get
```

### Real `all-MiniLM-L6-v2` Mode (Default)

On first launch in `MiniLM-L6-v2` mode, the app downloads `config.json`, `tokenizer.json`, and `model.safetensors` (~87 MiB) from Hugging Face into `~/.cache/scientific_dart/all-MiniLM-L6-v2` (and reuses the cache on subsequent launches):

```bash
# Desktop (pick your platform)
flutter run -d linux --release
flutter run -d macos --release
flutter run -d windows --release

# Mobile (connected device or emulator)
flutter run -d android --release
flutter run -d ios --release
```

To point at an already-downloaded local Hugging Face directory:

```bash
flutter run -d linux --release -- --model-dir="$HOME/.cache/scientific_dart/all-MiniLM-L6-v2"
```

### Web (WebAssembly + Web Worker)

The Web target runs Flutter Web (`flutter build web --wasm`) with all `package:ndarray`, `package:ndarray_transformer`, OpenBLAS Wasm128, and LAPACK SVD computation offloaded into a dedicated ES-module Web Worker (`web/semantic_worker.js`, reusing [`pkgs/ndarray/web/ndarray_wasm_loader.mjs`](../../pkgs/ndarray/web/ndarray_wasm_loader.mjs) to wire `native_math.wasm` and `dart2wasm`-compiled `semantic_worker.wasm`). First launch downloads `all-MiniLM-L6-v2` directly from Hugging Face over CORS and caches it in the browser Cache API. On merges to `main`, [`.github/workflows/pages.yml`](../../.github/workflows/pages.yml) stages this bundle under `/scientific_dart/semantic-search/` on GitHub Pages alongside the root Wasm notebook. See the [Web & WebAssembly guide](../../pkgs/ndarray/doc/wasm.md) for prebuilt `native_math-wasm32-wasi.wasm` details and constraints.

Build and serve locally in one command (using `dart tool/build_web.dart` so native desktop build hooks are skipped):

```bash
cd examples/flutter_semantic_search
dart tool/build_web.dart --serve --port 8090
```

URL query parameters supported on Web:
- `?mode=synthetic` — instant offline synthetic BERT demo (zero model download)
- `?demo=1` — start the automated 4-domain showcase tour
- `?query=...` — run an initial semantic query on load
- `?model-base-url=/local-model` — load weights from a local directory mounted via `--model-cache-dir ~/.cache/scientific_dart/all-MiniLM-L6-v2`

### Instant Offline Mode (`--mode=synthetic`)

Run completely offline with zero downloads using a deterministic synthetic 2-layer BERT `.safetensors` model:

```bash
# Desktop CLI flags
flutter run -d linux -- --mode=synthetic

# Or cross-platform via --dart-define (Linux, macOS, Windows, Android, iOS)
flutter run --dart-define=SHOWCASE_MODE=synthetic
```

### Automated Showcase Tour

Replay the 4-domain semantic search + Cosine Matrix walkthrough automatically:

```bash
flutter run -d linux --release -- --demo-tour --model-dir="$HOME/.cache/scientific_dart/all-MiniLM-L6-v2"
# or cross-platform:
flutter run --dart-define=SHOWCASE_DEMO=true
```

## License

This project is licensed under the **[Apache License, Version 2.0](../../LICENSE)**.

## Disclaimer

This is not an official Google product.
