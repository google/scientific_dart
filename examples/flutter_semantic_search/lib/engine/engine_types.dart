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

import 'dart:typed_data';

/// Semantic category for documents in the personal notes vault.
enum DocumentCategory {
  /// Recipes, baking, coffee, and kitchen notes.
  recipesKitchen('Recipes & Cooking', 'Cooking'),

  /// Trip itineraries, hiking gear, and commuting notes.
  travelOutdoors('Travel & Outdoors', 'Travel'),

  /// Book takeaways, essays, music, design, and learning notes.
  booksIdeas('Books & Learning', 'Reading'),

  /// Sleep, fitness, plants, ergonomics, and personal finance notes.
  homeHealth('Home & Health', 'Home & Health');

  /// Full display label for legends, chips, and dialogs.
  final String label;

  /// Compact badge label for dense result cards and matrix axes.
  final String shortLabel;

  const DocumentCategory(this.label, this.shortLabel);
}

/// Immutable document stored and indexed by the semantic search engine.
final class CorpusDocument {
  /// Stable identifier for the document.
  final String id;

  /// Concise display title.
  final String title;

  /// Descriptive body text.
  final String body;

  /// Semantic cluster category used for color-coding on the 2D embedding map.
  final DocumentCategory category;

  /// Whether this document was added interactively by the user at runtime.
  final bool isUserAdded;

  /// Creates an immutable corpus document.
  const CorpusDocument({
    required this.id,
    required this.title,
    required this.body,
    required this.category,
    this.isUserAdded = false,
  });

  /// Combined text fed into the transformer encoder.
  String get embeddingText => '$title. $body';
}

/// Preset showcase query highlighting zero-keyword-overlap semantic matching.
final class CuratedQuery {
  /// Full query string submitted to the search engine.
  final String query;

  /// Short chip label for compact display.
  final String shortLabel;

  /// Primary category expected among the top semantic matches.
  final DocumentCategory expectedCategory;

  /// Expected `#1` corpus document ID under real `all-MiniLM-L6-v2` embeddings.
  final String expectedDocId;

  /// Creates a curated showcase query.
  const CuratedQuery({
    required this.query,
    required this.shortLabel,
    required this.expectedCategory,
    required this.expectedDocId,
  });
}

/// Single ranked semantic search hit.
final class SearchResult {
  /// 0-based index into the engine's current document list and 2D PCA map.
  final int docIndex;

  /// Matched document metadata and text.
  final CorpusDocument document;

  /// Cosine similarity score in `[-1.0, 1.0]` (higher is more similar).
  final double score;

  /// 1-based rank (`1` is the top hit).
  final int rank;

  /// Creates a ranked search result.
  const SearchResult({
    required this.docIndex,
    required this.document,
    required this.score,
    required this.rank,
  });
}

/// Immutable 2D coordinate in the live PCA embedding space.
final class Point2D {
  /// First principal component coordinate (`PC1`).
  final double x;

  /// Second principal component coordinate (`PC2`).
  final double y;

  /// Creates a 2D point.
  const Point2D(this.x, this.y);

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is Point2D && other.x == x && other.y == y;

  @override
  int get hashCode => Object.hash(x, y);

  @override
  String toString() =>
      'Point2D(${x.toStringAsFixed(4)}, ${y.toStringAsFixed(4)})';
}

/// Snapshot of the live 2D PCA projection and pairwise cosine similarity matrix
/// computed via `package:ndarray`.
final class EmbeddingMapData {
  /// Indexed documents in order, aligned with [docPoints] and [similarityMatrix].
  final List<CorpusDocument> documents;

  /// Projected 2D coordinates (`PC1`, `PC2`) for every document in [documents].
  final List<Point2D> docPoints;

  /// Projected 2D coordinate for the most recent query, or `null` if no query
  /// has been executed yet.
  final Point2D? queryPoint;

  /// Fraction of total embedding variance explained by PC1 (`0.0..1.0`).
  final double pc1VarianceRatio;

  /// Fraction of total embedding variance explained by PC2 (`0.0..1.0`).
  final double pc2VarianceRatio;

  /// Row-major flattened `N x N` pairwise cosine similarity matrix computed
  /// via BLAS `matmul(E, E.transposed)`.
  final Float32List similarityMatrix;

  /// Wall-clock duration of the PCA + similarity matrix computation in ms.
  final double pcaLatencyMs;

  /// Creates an immutable snapshot of embedding map data.
  EmbeddingMapData({
    required List<CorpusDocument> documents,
    required List<Point2D> docPoints,
    required this.queryPoint,
    required this.pc1VarianceRatio,
    required this.pc2VarianceRatio,
    required Float32List similarityMatrix,
    required this.pcaLatencyMs,
  }) : documents = List<CorpusDocument>.unmodifiable(documents),
       docPoints = List<Point2D>.unmodifiable(docPoints),
       similarityMatrix = Float32List.fromList(similarityMatrix) {
    if (this.docPoints.length != this.documents.length) {
      throw ArgumentError.value(
        docPoints,
        'docPoints',
        'Must match documents.length (${this.documents.length})',
      );
    }
    final expectedMatrixLen = this.documents.length * this.documents.length;
    if (this.similarityMatrix.length != expectedMatrixLen) {
      throw ArgumentError.value(
        similarityMatrix,
        'similarityMatrix',
        'Must have length $expectedMatrixLen (${this.documents.length}x${this.documents.length})',
      );
    }
  }

  /// Number of documents represented in this map.
  int get documentCount => documents.length;

  /// Pairwise cosine similarity between document [row] and document [col].
  double similarityAt(int row, int col) =>
      similarityMatrix[row * documents.length + col];

  /// Returns a copy with [queryPoint] updated while preserving corpus PCA data.
  EmbeddingMapData withQueryPoint(Point2D? nextQueryPoint) => EmbeddingMapData(
    documents: documents,
    docPoints: docPoints,
    queryPoint: nextQueryPoint,
    pc1VarianceRatio: pc1VarianceRatio,
    pc2VarianceRatio: pc2VarianceRatio,
    similarityMatrix: similarityMatrix,
    pcaLatencyMs: pcaLatencyMs,
  );
}

/// Single WordPiece token produced for a search query.
final class TokenInfo {
  /// Surface token string (e.g. `'[CLS]'`, `'avoid'`, `'##ing'`, `'[SEP]'`).
  final String text;

  /// Integer vocabulary ID fed into `BertEncoder`.
  final int id;

  /// Whether this is a special BERT control token (`[CLS]`, `[SEP]`, `[PAD]`).
  final bool isSpecial;

  /// Whether this token is a WordPiece continuation subword (`##...`).
  final bool isContinuation;

  /// Creates token metadata.
  const TokenInfo({
    required this.text,
    required this.id,
    this.isSpecial = false,
    this.isContinuation = false,
  });
}

/// Transformer model backend mode.
enum EngineMode {
  /// Real 22M-parameter `sentence-transformers/all-MiniLM-L6-v2` weights.
  realMiniLm('MiniLM-L6-v2'),

  /// Deterministic offline 2-layer BERT `.safetensors` model for zero-network
  /// demos and fast tests.
  syntheticDemo('Offline Demo');

  /// Short UI display label.
  final String label;

  const EngineMode(this.label);
}

/// Lifecycle state of the semantic search engine.
enum EngineStatus {
  /// Not yet initialized.
  idle,

  /// Downloading Hugging Face weights into the local cache directory.
  downloading,

  /// Loading `.safetensors` weights and indexing the initial corpus.
  loading,

  /// Ready to serve search and document-addition requests.
  ready,

  /// Initialization failed with an error.
  error,
}

/// Real-time execution telemetry returned alongside every search query.
final class QueryTelemetry {
  /// End-to-end query latency inside the worker isolate (ms).
  final double queryLatencyMs;

  /// Transformer forward-pass + mean-pooling + L2-normalization latency (ms).
  final double embedLatencyMs;

  /// 2D PCA query projection latency (ms).
  final double pcaLatencyMs;

  /// WordPiece tokens produced for the query (including `[CLS]` and `[SEP]`).
  final List<TokenInfo> tokens;

  /// Sentence embedding dimensionality (`384` for `all-MiniLM-L6-v2`).
  final int embeddingDim;

  /// Number of transformer encoder layers (`6` for `all-MiniLM-L6-v2`).
  final int layerCount;

  /// Human-readable active model label.
  final String modelLabel;

  /// Native compute backend label (e.g. `'OpenBLAS + Highway SIMD'`).
  final String backendLabel;

  /// Creates query telemetry.
  QueryTelemetry({
    required this.queryLatencyMs,
    required this.embedLatencyMs,
    required this.pcaLatencyMs,
    required List<TokenInfo> tokens,
    required this.embeddingDim,
    required this.layerCount,
    required this.modelLabel,
    required this.backendLabel,
  }) : tokens = List<TokenInfo>.unmodifiable(tokens);
}

/// Initialization payload returned once the model and initial corpus are ready.
final class EngineInitResult {
  /// Active model mode.
  final EngineMode mode;

  /// Indexed documents in corpus order.
  final List<CorpusDocument> documents;

  /// Initial 2D PCA map and pairwise cosine similarity matrix.
  final EmbeddingMapData mapData;

  /// Total initialization + corpus-indexing duration (ms).
  final double initLatencyMs;

  /// Sentence embedding dimensionality (`H`).
  final int embeddingDim;

  /// Number of BERT encoder layers (`L`).
  final int layerCount;

  /// Approximate parameter count of the loaded model.
  final int parameterCount;

  /// Human-readable model label.
  final String modelLabel;

  /// Native compute backend label.
  final String backendLabel;

  /// Creates an initialization result.
  EngineInitResult({
    required this.mode,
    required List<CorpusDocument> documents,
    required this.mapData,
    required this.initLatencyMs,
    required this.embeddingDim,
    required this.layerCount,
    required this.parameterCount,
    required this.modelLabel,
    required this.backendLabel,
  }) : documents = List<CorpusDocument>.unmodifiable(documents);
}

/// Complete response for a semantic search query.
final class SearchResponse {
  /// Original query string.
  final String query;

  /// Ranked matches sorted from highest to lowest cosine similarity.
  final List<SearchResult> results;

  /// Query embedding projected into the corpus 2D PCA coordinate space.
  final Point2D queryPoint;

  /// Inference timing and WordPiece tokenization telemetry.
  final QueryTelemetry telemetry;

  /// Creates a search response.
  SearchResponse({
    required this.query,
    required List<SearchResult> results,
    required this.queryPoint,
    required this.telemetry,
  }) : results = List<SearchResult>.unmodifiable(results);
}

/// Response returned after adding a new document to the live corpus.
final class AddDocumentResponse {
  /// The newly embedded and indexed document.
  final CorpusDocument addedDocument;

  /// Complete updated document list.
  final List<CorpusDocument> documents;

  /// Recomputed 2D LAPACK SVD PCA projection and `N x N` cosine matrix.
  final EmbeddingMapData mapData;

  /// Refreshed search response if an active query was provided.
  final SearchResponse? refreshedSearch;

  /// Creates an add-document response.
  AddDocumentResponse({
    required this.addedDocument,
    required List<CorpusDocument> documents,
    required this.mapData,
    this.refreshedSearch,
  }) : documents = List<CorpusDocument>.unmodifiable(documents);
}
