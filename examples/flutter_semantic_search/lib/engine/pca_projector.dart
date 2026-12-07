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

import 'package:ndarray/ndarray.dart';

import 'engine_types.dart';

/// Live 2D Principal Component Analysis (PCA) projector powered by
/// `package:ndarray` (`mean` -> `subtract` -> LAPACK `svd` -> BLAS `matmul`).
///
/// Retains the corpus mean (`[1, H]`) and canonicalized top-2 right singular
/// vectors (`[H, 2]`) in native memory so incoming query embeddings can be
/// projected into the exact same 2D coordinate space in sub-millisecond time.
///
/// Call [dispose] when this projector is no longer needed.
final class PcaProjector {
  final NDArray<Float64> _mean; // [1, H]
  final NDArray<Float64> _basisT; // [H, 2]
  bool _isDisposed = false;

  /// Embedding dimensionality (`H`).
  final int embeddingDim;

  /// Projected 2D coordinates for the fitted corpus embeddings.
  final List<Point2D> docPoints;

  /// Fraction of total variance captured by PC1 (`0.0..1.0`).
  final double pc1VarianceRatio;

  /// Fraction of total variance captured by PC2 (`0.0..1.0`).
  final double pc2VarianceRatio;

  /// Flattened `N x N` pairwise cosine similarity matrix (`matmul(E, E^T)`).
  final Float32List similarityMatrix;

  /// Duration of the fit + similarity matrix computation in milliseconds.
  final double fitLatencyMs;

  PcaProjector._({
    required NDArray<Float64> meanVector,
    required NDArray<Float64> basisT,
    required this.embeddingDim,
    required List<Point2D> docPoints,
    required this.pc1VarianceRatio,
    required this.pc2VarianceRatio,
    required this.similarityMatrix,
    required this.fitLatencyMs,
  }) : _mean = meanVector,
       _basisT = basisT,
       docPoints = List<Point2D>.unmodifiable(docPoints);

  /// Whether native buffers owned by this projector have been freed.
  bool get isDisposed => _isDisposed;

  /// Fits a 2D PCA basis on L2-normalized [embeddings] of shape `[N, H]`
  /// (`N >= 1`, `H >= 1`) and computes the `N x N` pairwise cosine similarity
  /// matrix via BLAS `matmul`.
  ///
  /// Uses deterministic sign canonicalization (largest-magnitude entry of each
  /// principal component is forced positive) so the 2D scatter layout does not
  /// arbitrarily flip axes across recomputations.
  factory PcaProjector.fit(NDArray<Float32> embeddings) {
    if (embeddings.isDisposed) {
      throw StateError('Cannot fit PcaProjector on a disposed NDArray.');
    }
    if (embeddings.rank != 2 ||
        embeddings.shape[0] < 1 ||
        embeddings.shape[1] < 1) {
      throw ArgumentError.value(
        embeddings.shape,
        'embeddings.shape',
        'Must be a non-empty 2D array [N, H]',
      );
    }

    final watch = Stopwatch()..start();
    final n = embeddings.shape[0];
    final h = embeddings.shape[1];

    late final NDArray<Float64> ownedMean;
    late final NDArray<Float64> ownedBasisT;
    late final List<Point2D> points;
    late final double pc1Ratio;
    late final double pc2Ratio;
    late final Float32List simMatrix;

    final result = NDArray.scope(() {
      // Pairwise cosine similarity matrix on unit-norm Float32 embeddings.
      final sim = matmul(embeddings, embeddings.transposed);
      final simData = Float32List(n * n);
      for (var i = 0; i < n * n; i++) {
        simData[i] = sim.getCellFlat(i);
      }

      // Double-precision centering + economy LAPACK SVD for numerical accuracy.
      final x64 = embeddings.asType(DType.float64);
      final mu = mean(x64, axis: 0, keepDims: true); // [1, H]
      final centered = subtract(x64, mu); // [N, H]
      final decomp = svd(centered, fullMatrices: false);
      final s = decomp.s; // [K]
      final vh = decomp.vh; // [K, H]
      final k = s.shape[0];

      var totalVar = 0.0;
      for (var i = 0; i < k; i++) {
        final sv = s.getCellFlat(i);
        totalVar += sv * sv;
      }
      final s0 = k > 0 ? s.getCellFlat(0) : 0.0;
      final s1 = k > 1 ? s.getCellFlat(1) : 0.0;
      final r1 = totalVar > 0.0 ? (s0 * s0) / totalVar : 0.0;
      final r2 = totalVar > 0.0 ? (s1 * s1) / totalVar : 0.0;

      // Deterministic sign canonicalization for top-2 principal axes.
      final basisData = Float64List(h * 2);
      final components = k < 2 ? k : 2;
      for (var c = 0; c < components; c++) {
        var maxAbs = -1.0;
        var sign = 1.0;
        for (var j = 0; j < h; j++) {
          final v = vh.getCell([c, j]);
          final absV = v.abs();
          if (absV > maxAbs) {
            maxAbs = absV;
            sign = v < 0.0 ? -1.0 : 1.0;
          }
        }
        for (var j = 0; j < h; j++) {
          basisData[j * 2 + c] = vh.getCell([c, j]) * sign;
        }
      }

      final basisT = NDArray<Float64>.fromTypedData(basisData, [
        h,
        2,
      ], DType.float64);
      final projected = matmul(centered, basisT); // [N, 2]
      final docPts = <Point2D>[
        for (var i = 0; i < n; i++)
          Point2D(projected.getCell([i, 0]), projected.getCell([i, 1])),
      ];

      return (
        mean: mu.detachToParentScope(),
        basisT: basisT.detachToParentScope(),
        points: docPts,
        pc1Ratio: r1,
        pc2Ratio: r2,
        simMatrix: simData,
      );
    });

    ownedMean = result.mean..detachFromScope();
    ownedBasisT = result.basisT..detachFromScope();
    points = result.points;
    pc1Ratio = result.pc1Ratio;
    pc2Ratio = result.pc2Ratio;
    simMatrix = result.simMatrix;
    watch.stop();

    return PcaProjector._(
      meanVector: ownedMean,
      basisT: ownedBasisT,
      embeddingDim: h,
      docPoints: points,
      pc1VarianceRatio: pc1Ratio,
      pc2VarianceRatio: pc2Ratio,
      similarityMatrix: simMatrix,
      fitLatencyMs: watch.elapsedMicroseconds / 1000.0,
    );
  }

  /// Projects a single query embedding of shape `[H]` or `[1, H]` onto this
  /// projector's `(mean, basis)` coordinate plane.
  Point2D projectQuery(NDArray<Float32> queryEmbedding) {
    if (_isDisposed) {
      throw StateError('Cannot project query with a disposed PcaProjector.');
    }
    if (queryEmbedding.isDisposed) {
      throw StateError('Cannot project a disposed query embedding.');
    }
    final bool valid1d =
        queryEmbedding.rank == 1 && queryEmbedding.shape[0] == embeddingDim;
    final bool valid2d =
        queryEmbedding.rank == 2 &&
        queryEmbedding.shape[0] == 1 &&
        queryEmbedding.shape[1] == embeddingDim;
    if (!valid1d && !valid2d) {
      throw ArgumentError.value(
        queryEmbedding.shape,
        'queryEmbedding.shape',
        'Must have shape [$embeddingDim] or [1, $embeddingDim]',
      );
    }

    return NDArray.scope(() {
      final q64 = queryEmbedding
          .reshape([1, embeddingDim])
          .asType(DType.float64);
      final centered = subtract(q64, _mean);
      final coords = matmul(centered, _basisT);
      return Point2D(coords.getCell([0, 0]), coords.getCell([0, 1]));
    });
  }

  /// Builds an immutable [EmbeddingMapData] snapshot for [documents].
  EmbeddingMapData toMapData(
    List<CorpusDocument> documents, {
    Point2D? queryPoint,
  }) => EmbeddingMapData(
    documents: documents,
    docPoints: docPoints,
    queryPoint: queryPoint,
    pc1VarianceRatio: pc1VarianceRatio,
    pc2VarianceRatio: pc2VarianceRatio,
    similarityMatrix: similarityMatrix,
    pcaLatencyMs: fitLatencyMs,
  );

  /// Disposes the native mean and principal-component basis arrays.
  void dispose() {
    if (_isDisposed) return;
    _isDisposed = true;
    _mean.dispose();
    _basisT.dispose();
  }
}
