// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import 'corpus_data.dart';
import 'engine_types.dart';

/// Abstract semantic search and 2D PCA engine interface.
///
/// Implemented by `IsolateSemanticEngine` on native platforms (Dart worker
/// `Isolate`) and `WebWorkerSemanticEngine` on Flutter Web (JS Web Worker
/// hosting `native_math.wasm` + `dart2wasm` `semantic_worker.wasm`), and
/// injectable with lightweight fakes in widget tests.
abstract interface class SemanticEngine {
  /// Currently loaded model mode, or `null` before [initialize] completes.
  EngineMode? get currentMode;

  /// Current lifecycle status.
  EngineStatus get status;

  /// Whether [dispose] has been called.
  bool get isDisposed;

  /// Loads or switches to [mode], embeds [initialDocuments] (defaulting to
  /// [showcaseCorpus]), and fits the initial 2D LAPACK SVD PCA map.
  ///
  /// When [mode] is [EngineMode.realMiniLm], loads weights from [modelDir]
  /// (native path or web base URL override) or downloads them from Hugging Face
  /// while forwarding status updates to [onProgress].
  Future<EngineInitResult> initialize(
    EngineMode mode, {
    String? modelDir,
    List<CorpusDocument>? initialDocuments,
    void Function(String status, double? progress)? onProgress,
  });

  /// Embeds [query], ranks the [topK] most similar documents (or all documents
  /// when [topK] is `null`) via cosine similarity, and projects the query onto
  /// the corpus 2D PCA plane.
  ///
  /// When provided, [topK] must be positive.
  Future<SearchResponse> search(String query, {int? topK});

  /// Embeds [document], appends it to the corpus matrix, recomputes the live
  /// 2D LAPACK SVD PCA projection and `N x N` cosine similarity matrix, and
  /// optionally refreshes rankings for [activeQuery].
  ///
  /// When provided, [topK] must be positive (`null` returns all documents).
  Future<AddDocumentResponse> addDocument(
    CorpusDocument document, {
    String? activeQuery,
    int? topK,
  });

  /// Atomically embeds a non-empty batch of [documents], appends them to the
  /// corpus matrix in a single pass, recomputes the 2D LAPACK SVD PCA
  /// projection and `N x N` cosine similarity matrix once, and optionally
  /// refreshes rankings for [activeQuery].
  ///
  /// The [documents] list must not be empty, and [topK] must be positive when
  /// provided (`null` returns all documents).
  Future<AddDocumentResponse> addDocuments(
    List<CorpusDocument> documents, {
    String? activeQuery,
    int? topK,
  });

  /// Releases all native/Wasm `NDArray` resources and terminates workers.
  Future<void> dispose();
}
