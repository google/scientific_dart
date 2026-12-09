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

import 'dart:math' as math;

import 'package:ndarray/ndarray.dart';
import 'package:ndarray_transformer/ndarray_transformer.dart';

import 'engine_types.dart';
import 'pca_projector.dart';
import 'synthetic_model.dart';

/// Platform-neutral core semantic index hosting a [BertEncoder],
/// [WordPieceTokenizer], corpus embedding matrix, and live [PcaProjector].
///
/// Shared between the native background `Isolate` worker and the browser
/// `dart2wasm` Web Worker so ranking, batched document ingestion, PCA
/// projection, and native memory cleanup stay in a single implementation.
final class SemanticIndex {
  /// Human-readable accelerator label reported in telemetry.
  final String backendLabel;

  BertEncoder? _encoder;
  WordPieceTokenizer? _tokenizer;
  NDArray<Float32>? _corpusEmbeddings; // [N, H], unit L2-norm
  PcaProjector? _projector;
  List<CorpusDocument> _documents = <CorpusDocument>[];
  String _modelLabel = '';

  /// Creates an uninitialized semantic index reporting [backendLabel].
  SemanticIndex({required this.backendLabel});

  /// Whether a model and corpus index are currently loaded.
  bool get isInitialized =>
      _encoder != null &&
      _tokenizer != null &&
      _corpusEmbeddings != null &&
      _projector != null;

  /// Currently indexed documents (unmodifiable view).
  List<CorpusDocument> get documents =>
      List<CorpusDocument>.unmodifiable(_documents);

  /// Releases all native/Wasm `NDArray` resources held by this index.
  void dispose() {
    _projector?.dispose();
    _projector = null;
    _corpusEmbeddings?.dispose();
    _corpusEmbeddings = null;
    _encoder?.dispose();
    _encoder = null;
    _tokenizer = null;
    _documents = <CorpusDocument>[];
    _modelLabel = '';
  }

  /// Builds and indexes the deterministic offline 2-layer synthetic BERT model.
  ///
  /// The [documents] list must not be empty.
  EngineInitResult initializeSynthetic({
    required List<CorpusDocument> documents,
    void Function(String status, double progress)? onProgress,
  }) {
    if (documents.isEmpty) {
      throw ArgumentError.value(documents, 'documents', 'Must not be empty');
    }

    final watch = Stopwatch()..start();
    dispose();

    onProgress?.call(
      'Building offline 2-layer BERT .safetensors model...',
      0.35,
    );
    final bundle = buildSyntheticBertModel();
    final st = SafetensorsFile.fromBytes(bundle.safetensorsBytes);
    late final BertEncoder encoder;
    try {
      final weights = BertWeights.fromSafetensors(st, bundle.config);
      encoder = BertEncoder(config: bundle.config, weights: weights);
    } finally {
      st.close();
    }

    return initializeWithEncoder(
      mode: EngineMode.syntheticDemo,
      encoder: encoder,
      tokenizer: bundle.tokenizer,
      documents: documents,
      parameterCount: bundle.parameterCount,
      modelLabel: 'Synthetic 2L BERT',
      stopwatch: watch,
      onProgress: onProgress,
    );
  }

  /// Takes ownership of [encoder], embeds [documents], and fits the initial 2D
  /// LAPACK SVD PCA projection.
  ///
  /// Call [dispose] before loading a large model from disk or bytes to avoid
  /// briefly holding two copies of the weights in memory. If indexing fails,
  /// [encoder] and any partially created arrays are disposed automatically.
  EngineInitResult initializeWithEncoder({
    required EngineMode mode,
    required BertEncoder encoder,
    required WordPieceTokenizer tokenizer,
    required List<CorpusDocument> documents,
    required int parameterCount,
    required String modelLabel,
    Stopwatch? stopwatch,
    void Function(String status, double progress)? onProgress,
  }) {
    if (documents.isEmpty) {
      encoder.dispose();
      throw ArgumentError.value(documents, 'documents', 'Must not be empty');
    }

    final watch = stopwatch ?? (Stopwatch()..start());
    if (_encoder != null || _corpusEmbeddings != null || _projector != null) {
      dispose();
    }

    _encoder = encoder;
    _tokenizer = tokenizer;
    _documents = List<CorpusDocument>.of(documents);
    _modelLabel = modelLabel;

    try {
      onProgress?.call(
        'Embedding ${documents.length} corpus documents via BertEncoder...',
        0.88,
      );
      final texts = <String>[for (final doc in _documents) doc.embeddingText];
      final corpusMatrix = encoder.embedTexts(tokenizer, texts, normalize: true)
        ..detachFromScope();
      _corpusEmbeddings = corpusMatrix;

      onProgress?.call(
        'Computing 2D PCA map via LAPACK SVD & BLAS matmul...',
        0.95,
      );
      final projector = PcaProjector.fit(corpusMatrix);
      _projector = projector;

      watch.stop();
      onProgress?.call('Ready', 1.0);

      return EngineInitResult(
        mode: mode,
        documents: _documents,
        mapData: projector.toMapData(_documents),
        initLatencyMs: watch.elapsedMicroseconds / 1000.0,
        embeddingDim: encoder.config.hiddenSize,
        layerCount: encoder.config.numHiddenLayers,
        parameterCount: parameterCount,
        modelLabel: _modelLabel,
        backendLabel: backendLabel,
      );
    } catch (_) {
      dispose();
      rethrow;
    }
  }

  /// Embeds [query], ranks all (or [topK]) corpus documents by cosine
  /// similarity, and projects [query] onto the fitted 2D PCA plane.
  ///
  /// The index must be initialized ([isInitialized] must be `true`), and when
  /// provided, [topK] must be positive (`null` returns all ranked documents).
  SearchResponse search({required String query, int? topK}) {
    final encoder = _encoder;
    final tokenizer = _tokenizer;
    final corpusEmbeddings = _corpusEmbeddings;
    final projector = _projector;
    if (encoder == null ||
        tokenizer == null ||
        corpusEmbeddings == null ||
        projector == null) {
      throw StateError('SemanticIndex is not initialized.');
    }
    if (topK != null && topK <= 0) {
      throw ArgumentError.value(topK, 'topK', 'Must be positive');
    }

    final totalWatch = Stopwatch()..start();
    final encoded = tokenizer.encode(query);
    final tokens = <TokenInfo>[
      for (final id in encoded.inputIds) _tokenInfoForId(tokenizer, id),
    ];

    late final List<SearchResult> results;
    late final Point2D queryPoint;
    late final double embedMs;
    late final double pcaMs;

    NDArray.scope(() {
      final embedWatch = Stopwatch()..start();
      final qEmb = encoder.embedTexts(tokenizer, <String>[
        query,
      ], normalize: true);
      embedWatch.stop();
      embedMs = embedWatch.elapsedMicroseconds / 1000.0;

      final n = _documents.length;
      final scoresArr = matmul(
        qEmb,
        corpusEmbeddings.transposed,
      ).reshape(<int>[n]);

      final indexed = <({int index, double score})>[
        for (var i = 0; i < n; i++) (index: i, score: scoresArr.getCellFlat(i)),
      ];
      indexed.sort((a, b) {
        final cmp = b.score.compareTo(a.score);
        return cmp != 0 ? cmp : a.index.compareTo(b.index);
      });

      final k = topK == null ? n : math.min(topK, n);
      results = <SearchResult>[
        for (var r = 0; r < k; r++)
          SearchResult(
            docIndex: indexed[r].index,
            document: _documents[indexed[r].index],
            score: indexed[r].score,
            rank: r + 1,
          ),
      ];

      final pcaWatch = Stopwatch()..start();
      queryPoint = projector.projectQuery(qEmb);
      pcaWatch.stop();
      pcaMs = pcaWatch.elapsedMicroseconds / 1000.0;
    });

    totalWatch.stop();

    return SearchResponse(
      query: query,
      results: results,
      queryPoint: queryPoint,
      telemetry: QueryTelemetry(
        queryLatencyMs: totalWatch.elapsedMicroseconds / 1000.0,
        embedLatencyMs: embedMs,
        pcaLatencyMs: pcaMs,
        tokens: tokens,
        embeddingDim: encoder.config.hiddenSize,
        layerCount: encoder.config.numHiddenLayers,
        modelLabel: _modelLabel,
        backendLabel: backendLabel,
      ),
    );
  }

  /// Atomically embeds a non-empty batch of [documents], concatenates them onto
  /// the corpus embedding matrix, refits the 2D LAPACK SVD PCA projection once,
  /// and optionally refreshes rankings for [activeQuery].
  ///
  /// The index must be initialized ([isInitialized] must be `true`), [documents]
  /// must not be empty, and [topK] must be positive when provided (`null`
  /// returns all ranked documents).
  AddDocumentResponse addDocuments({
    required List<CorpusDocument> documents,
    String? activeQuery,
    int? topK,
  }) {
    final encoder = _encoder;
    final tokenizer = _tokenizer;
    final oldEmbeddings = _corpusEmbeddings;
    if (encoder == null || tokenizer == null || oldEmbeddings == null) {
      throw StateError('SemanticIndex is not initialized.');
    }
    if (documents.isEmpty) {
      throw ArgumentError.value(documents, 'documents', 'Must not be empty');
    }
    if (topK != null && topK <= 0) {
      throw ArgumentError.value(topK, 'topK', 'Must be positive');
    }

    final updatedEmbeddings = NDArray.scope(() {
      final newTexts = <String>[for (final doc in documents) doc.embeddingText];
      final newEmb = encoder.embedTexts(tokenizer, newTexts, normalize: true);
      final combined = concatenate(<NDArray<Float32>>[
        oldEmbeddings,
        newEmb,
      ], axis: 0);
      return combined.detachToParentScope();
    })..detachFromScope();

    final PcaProjector newProjector;
    try {
      newProjector = PcaProjector.fit(updatedEmbeddings);
    } catch (_) {
      updatedEmbeddings.dispose();
      rethrow;
    }

    final oldProjector = _projector;
    oldEmbeddings.dispose();
    _corpusEmbeddings = updatedEmbeddings;
    _documents = <CorpusDocument>[..._documents, ...documents];
    _projector = newProjector;
    oldProjector?.dispose();

    SearchResponse? refreshedSearch;
    if (activeQuery != null && activeQuery.trim().isNotEmpty) {
      try {
        refreshedSearch = search(query: activeQuery, topK: topK);
      } catch (_) {
        // Keep the committed corpus update intact even if active-query refresh fails.
        refreshedSearch = null;
      }
    }

    return AddDocumentResponse(
      addedDocument: documents.last,
      documents: _documents,
      mapData: newProjector.toMapData(
        _documents,
        queryPoint: refreshedSearch?.queryPoint,
      ),
      refreshedSearch: refreshedSearch,
    );
  }

  TokenInfo _tokenInfoForId(WordPieceTokenizer tokenizer, int id) {
    final text = tokenizer.idToToken(id) ?? '[UNK]';
    final isSpecial =
        id == tokenizer.clsTokenId ||
        id == tokenizer.sepTokenId ||
        id == tokenizer.padTokenId;
    final isContinuation = text.startsWith(tokenizer.continuingSubwordPrefix);
    return TokenInfo(
      text: text,
      id: id,
      isSpecial: isSpecial,
      isContinuation: isContinuation,
    );
  }
}
