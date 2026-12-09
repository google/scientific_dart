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

import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_semantic_search/engine/corpus_data.dart';
import 'package:flutter_semantic_search/engine/engine_codec.dart';
import 'package:flutter_semantic_search/engine/engine_types.dart';
import 'package:flutter_semantic_search/engine/pca_projector.dart';
import 'package:flutter_semantic_search/engine/semantic_engine.dart';
import 'package:flutter_semantic_search/engine/semantic_index.dart';
import 'package:flutter_semantic_search/engine/synthetic_model.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ndarray/ndarray.dart';

NDArray<Float32> _unitRows(List<List<double>> rows) {
  final n = rows.length;
  final h = rows.first.length;
  final data = Float32List(n * h);
  for (var i = 0; i < n; i++) {
    var normSq = 0.0;
    for (var j = 0; j < h; j++) {
      normSq += rows[i][j] * rows[i][j];
    }
    final invNorm = normSq > 0 ? 1.0 / math.sqrt(normSq) : 1.0;
    for (var j = 0; j < h; j++) {
      data[i * h + j] = rows[i][j] * invNorm;
    }
  }
  return NDArray<Float32>.fromTypedData(data, <int>[n, h], DType.float32);
}

void main() {
  group('PcaProjector', () {
    test(
      'computes 2D projection, valid variance ratios, cosine matrix, deterministic signs, and zero leaks',
      () {
        final rawRows = <List<double>>[
          <double>[1.0, 0.2, 0.0, 0.0, 0.1, 0.0],
          <double>[0.9, 0.3, 0.05, 0.0, 0.0, 0.05],
          <double>[-1.0, 0.1, 0.0, 0.1, 0.0, 0.0],
          <double>[-0.9, -0.2, 0.0, 0.05, 0.1, 0.0],
          <double>[0.0, 1.0, 0.2, 0.0, 0.0, 0.1],
          <double>[0.1, -1.0, -0.2, 0.05, 0.0, 0.0],
        ];

        final embeddings = _unitRows(rawRows);
        final projectorA = PcaProjector.fit(embeddings);
        final projectorB = PcaProjector.fit(embeddings);

        try {
          // Shape & count checks.
          expect(projectorA.docPoints.length, rawRows.length);
          expect(
            projectorA.similarityMatrix.length,
            rawRows.length * rawRows.length,
          );

          // Explained variance ratios are non-negative, ordered, and sum <= 1.
          expect(projectorA.pc1VarianceRatio, greaterThan(0.0));
          expect(projectorA.pc2VarianceRatio, greaterThanOrEqualTo(0.0));
          expect(
            projectorA.pc1VarianceRatio,
            greaterThanOrEqualTo(projectorA.pc2VarianceRatio - 1e-9),
          );
          expect(
            projectorA.pc1VarianceRatio + projectorA.pc2VarianceRatio,
            lessThanOrEqualTo(1.0 + 1e-6),
          );

          // Deterministic sign canonicalization: repeated fits yield identical points.
          for (var i = 0; i < rawRows.length; i++) {
            expect(
              projectorA.docPoints[i].x,
              closeTo(projectorB.docPoints[i].x, 1e-9),
            );
            expect(
              projectorA.docPoints[i].y,
              closeTo(projectorB.docPoints[i].y, 1e-9),
            );
          }

          // Query projection of each corpus row matches its fitted docPoint.
          NDArray.scope(() {
            for (var i = 0; i < rawRows.length; i++) {
              final row1d = embeddings
                  .slice(<Slice>[Slice(start: i, stop: i + 1), Slice.all()])
                  .reshape(<int>[rawRows.first.length]);
              final projected = projectorA.projectQuery(row1d);
              expect(projected.x, closeTo(projectorA.docPoints[i].x, 1e-5));
              expect(projected.y, closeTo(projectorA.docPoints[i].y, 1e-5));
            }
          });

          // Cosine similarity matrix has 1.0 diagonal and symmetry.
          final n = rawRows.length;
          for (var i = 0; i < n; i++) {
            expect(projectorA.similarityMatrix[i * n + i], closeTo(1.0, 1e-5));
            for (var j = 0; j < n; j++) {
              expect(
                projectorA.similarityMatrix[i * n + j],
                closeTo(projectorA.similarityMatrix[j * n + i], 1e-5),
              );
            }
          }
        } finally {
          projectorA.dispose();
          projectorB.dispose();
          embeddings.dispose();
        }

        if (NDArray.trackAllocations) {
          expect(NDArray.checkNoLeaks(), isTrue);
        }
      },
    );

    test('handles single-document edge case without crashing', () {
      final single = _unitRows(<List<double>>[
        <double>[1.0, 0.0, 0.0, 0.0],
      ]);
      final projector = PcaProjector.fit(single);
      try {
        expect(projector.docPoints.length, 1);
        expect(projector.docPoints.first.x, closeTo(0.0, 1e-9));
        expect(projector.docPoints.first.y, closeTo(0.0, 1e-9));
        expect(projector.pc1VarianceRatio, 0.0);
        expect(projector.pc2VarianceRatio, 0.0);
      } finally {
        projector.dispose();
        single.dispose();
      }
      if (NDArray.trackAllocations) {
        expect(NDArray.checkNoLeaks(), isTrue);
      }
    });
  });

  group('Corpus & Synthetic BERT model', () {
    test('showcaseCorpus has 24 docs balanced across 4 categories', () {
      expect(showcaseCorpus.length, 24);
      expect(showcaseQueries.length, 5);
      for (final category in DocumentCategory.values) {
        final count = showcaseCorpus
            .where((d) => d.category == category)
            .length;
        expect(count, 6, reason: 'Expected 6 docs for $category');
      }
    });

    test(
      'all 5 showcaseQueries have strictly zero content-word or stem overlap with their expected target doc',
      () {
        const stopWords = <String>{
          'a',
          'an',
          'and',
          'at',
          'by',
          'for',
          'from',
          'how',
          'i',
          'in',
          'into',
          'is',
          'my',
          'of',
          'on',
          'or',
          'the',
          'to',
          'what',
          'when',
          'while',
          'with',
        };
        Set<String> contentWords(String text) => RegExp(r'[a-z]+')
            .allMatches(text.toLowerCase())
            .map((RegExpMatch m) => m.group(0)!)
            .where((String w) => w.length >= 3 && !stopWords.contains(w))
            .toSet();

        final byId = <String, CorpusDocument>{
          for (final doc in showcaseCorpus) doc.id: doc,
        };
        for (final curated in showcaseQueries) {
          final target = byId[curated.expectedDocId];
          expect(
            target,
            isNotNull,
            reason: 'Missing expectedDocId "${curated.expectedDocId}"',
          );
          expect(target!.category, curated.expectedCategory);
          final qWords = contentWords(curated.query);
          final dWords = contentWords(target.embeddingText);
          final overlaps = <String>[
            for (final q in qWords)
              for (final d in dWords)
                if (q == d ||
                    (q.length >= 3 && d.startsWith(q)) ||
                    (d.length >= 3 && q.startsWith(d)) ||
                    (q.length >= 4 && d.contains(q)) ||
                    (d.length >= 4 && q.contains(d)))
                  '$q~$d',
          ];
          expect(
            overlaps,
            isEmpty,
            reason:
                'Query "${curated.query}" overlaps target "${target.title}": '
                '$overlaps',
          );
        }
      },
    );

    test('buildSyntheticBertModel is deterministic and leaks nothing', () {
      final bundleA = buildSyntheticBertModel();
      final bundleB = buildSyntheticBertModel();
      expect(bundleA.safetensorsBytes, equals(bundleB.safetensorsBytes));
      expect(bundleA.config.numHiddenLayers, 2);
      expect(bundleA.parameterCount, greaterThan(0));
      if (NDArray.trackAllocations) {
        expect(NDArray.checkNoLeaks(), isTrue);
      }
    });
  });

  group('SemanticIndex', () {
    test(
      'supports nullable topK (all vs capped), batched addDocuments, and leak-free disposal',
      () {
        final index = SemanticIndex(backendLabel: 'Test Backend');
        try {
          expect(index.isInitialized, isFalse);
          expect(() => index.search(query: 'soup'), throwsStateError);

          final init = index.initializeSynthetic(documents: showcaseCorpus);
          expect(index.isInitialized, isTrue);
          expect(init.backendLabel, 'Test Backend');
          expect(init.documents.length, 24);

          final all = index.search(query: 'warm comforting soup');
          expect(all.results.length, 24);

          final top3 = index.search(query: 'warm comforting soup', topK: 3);
          expect(top3.results.length, 3);
          expect(top3.results.first.document.id, all.results.first.document.id);

          expect(
            () => index.search(query: 'soup', topK: 0),
            throwsArgumentError,
          );

          final added = index.addDocuments(
            documents: const <CorpusDocument>[
              CorpusDocument(
                id: 'idx-doc-1',
                title: 'Garlic Ginger Broth',
                body: 'Simmer miso and ginger in a warm soup bowl.',
                category: DocumentCategory.recipesKitchen,
                isUserAdded: true,
              ),
            ],
            activeQuery: 'warm comforting soup',
          );
          expect(added.documents.length, 25);
          expect(added.refreshedSearch?.results.length, 25);
        } finally {
          index.dispose();
        }

        expect(index.isInitialized, isFalse);
        if (NDArray.trackAllocations) {
          expect(NDArray.checkNoLeaks(), isTrue);
        }
      },
    );
  });

  group('IsolateSemanticEngine (syntheticDemo)', () {
    test(
      'initializes, ranks curated queries, emits WordPiece tokens, adds docs live, and disposes cleanly',
      () async {
        final engine = IsolateSemanticEngine();
        final progressMessages = <String>[];

        try {
          expect(engine.status, EngineStatus.idle);
          final init = await engine.initialize(
            EngineMode.syntheticDemo,
            onProgress: (msg, progress) => progressMessages.add(msg),
          );

          expect(engine.status, EngineStatus.ready);
          expect(engine.currentMode, EngineMode.syntheticDemo);
          expect(progressMessages, isNotEmpty);
          expect(init.documents.length, 24);
          expect(init.mapData.docPoints.length, 24);
          expect(init.mapData.similarityMatrix.length, 24 * 24);
          expect(init.layerCount, 2);
          expect(init.embeddingDim, 48);
          expect(init.mapData.pc1VarianceRatio, greaterThan(0.0));
          expect(
            init.mapData.pc1VarianceRatio + init.mapData.pc2VarianceRatio,
            lessThanOrEqualTo(1.0 + 1e-6),
          );

          // Verify all 5 preset queries rank their expected document #1 in
          // deterministic offline demo mode.
          for (final curated in showcaseQueries) {
            final response = await engine.search(curated.query, topK: 24);
            expect(response.results.length, 24);
            expect(response.results.first.rank, 1);
            expect(
              response.results.first.document.id,
              curated.expectedDocId,
              reason:
                  'Query "${curated.query}" ranked '
                  '"${response.results.first.document.title}" '
                  '(${response.results.first.document.id}) instead of '
                  '${curated.expectedDocId}',
            );
            // Scores must be monotonically non-increasing.
            for (var i = 1; i < response.results.length; i++) {
              expect(
                response.results[i - 1].score,
                greaterThanOrEqualTo(response.results[i].score - 1e-6),
              );
            }
            // WordPiece telemetry includes [CLS] and [SEP].
            expect(response.telemetry.tokens.first.text, '[CLS]');
            expect(response.telemetry.tokens.first.isSpecial, isTrue);
            expect(response.telemetry.tokens.last.text, '[SEP]');
            expect(response.telemetry.tokens.last.isSpecial, isTrue);
            expect(response.telemetry.queryLatencyMs, greaterThanOrEqualTo(0));
            expect(response.telemetry.embedLatencyMs, greaterThanOrEqualTo(0));
            expect(response.queryPoint.x.isFinite, isTrue);
            expect(response.queryPoint.y.isFinite, isTrue);
          }

          // Live addDocument appends to corpus, updates SVD map, and refreshes active query.
          const newDoc = CorpusDocument(
            id: 'user-doc-1',
            title: 'Spicy Thai Coconut Noodle Soup',
            body:
                'Simmer ginger, lemongrass, garlic, and red curry paste in '
                'coconut broth with rice noodles and fresh lime for a warm '
                'comforting bowl.',
            category: DocumentCategory.recipesKitchen,
            isUserAdded: true,
          );
          final added = await engine.addDocument(
            newDoc,
            activeQuery: 'warm comforting soup with Asian flavors',
            topK: 25,
          );

          expect(added.documents.length, 25);
          expect(added.documents.last.id, 'user-doc-1');
          expect(added.mapData.docPoints.length, 25);
          expect(added.mapData.similarityMatrix.length, 25 * 25);
          expect(added.mapData.queryPoint, isNotNull);
          expect(added.refreshedSearch, isNotNull);
          expect(added.refreshedSearch!.results.length, 25);
          expect(
            added.refreshedSearch!.results.first.document.category,
            DocumentCategory.recipesKitchen,
          );

          // Atomic multi-note batch addDocuments recomputes PCA once and stays leak-free.
          final batchAdded = await engine.addDocuments(
            const <CorpusDocument>[
              CorpusDocument(
                id: 'user-doc-2',
                title: 'Mountain Daypack Essentials',
                body:
                    'Pack waterproof shell, merino socks, map, and trail snacks.',
                category: DocumentCategory.travelOutdoors,
                isUserAdded: true,
              ),
              CorpusDocument(
                id: 'user-doc-3',
                title: 'Evening Reading Notes',
                body:
                    'Summarize chapter insights into spaced repetition flashcards.',
                category: DocumentCategory.booksIdeas,
                isUserAdded: true,
              ),
            ],
            activeQuery: 'what to pack for a multi-day mountain trek',
            topK: 27,
          );
          expect(batchAdded.documents.length, 27);
          expect(batchAdded.mapData.docPoints.length, 27);
          expect(batchAdded.mapData.similarityMatrix.length, 27 * 27);
          expect(batchAdded.refreshedSearch!.results.length, 27);
        } finally {
          await engine.dispose();
        }

        expect(engine.isDisposed, isTrue);
        expect(() => engine.search('test'), throwsStateError);
      },
    );

    test(
      'dispose during worker startup fails pending initialize promptly',
      () async {
        final engine = IsolateSemanticEngine();
        final initFuture = engine.initialize(EngineMode.syntheticDemo);
        final expectError = expectLater(initFuture, throwsStateError);
        await engine.dispose();
        await expectError.timeout(const Duration(seconds: 5));
        expect(engine.isDisposed, isTrue);
      },
    );
  });

  group('engine_codec', () {
    test(
      'round-trips EngineInitResult, SearchResponse, and AddDocumentResponse',
      () {
        final docs = showcaseCorpus.sublist(0, 2);
        final encodedDocs = encodeCorpusDocuments(docs);
        final decodedDocs = decodeCorpusDocuments(encodedDocs);
        expect(decodedDocs.length, 2);
        expect(decodedDocs[0].id, docs[0].id);
        expect(decodedDocs[1].category, docs[1].category);

        final mapData = EmbeddingMapData(
          documents: docs,
          docPoints: const <Point2D>[Point2D(0.25, -0.5), Point2D(-0.25, 0.5)],
          queryPoint: const Point2D(0.1, -0.2),
          pc1VarianceRatio: 0.65,
          pc2VarianceRatio: 0.35,
          similarityMatrix: Float32List.fromList(<double>[1.0, 0.4, 0.4, 1.0]),
          pcaLatencyMs: 1.25,
        );
        final init = EngineInitResult(
          mode: EngineMode.realMiniLm,
          documents: docs,
          mapData: mapData,
          initLatencyMs: 320.5,
          embeddingDim: 384,
          layerCount: 6,
          parameterCount: 22713216,
          modelLabel: 'all-MiniLM-L6-v2',
          backendLabel: 'Wasm128 · OpenBLAS + Highway SIMD',
        );
        final initRt = engineInitResultFromJson(
          jsonDecode(jsonEncode(engineInitResultToJson(init)))
              as Map<String, Object?>,
        );
        expect(initRt.mode, init.mode);
        expect(initRt.embeddingDim, 384);
        expect(initRt.mapData.queryPoint?.x, closeTo(0.1, 1e-6));
        expect(initRt.mapData.similarityAt(0, 1), closeTo(0.4, 1e-6));

        final search = SearchResponse(
          query: 'test query',
          results: <SearchResult>[
            SearchResult(docIndex: 0, document: docs[0], score: 0.82, rank: 1),
          ],
          queryPoint: const Point2D(0.1, -0.2),
          telemetry: QueryTelemetry(
            queryLatencyMs: 35.6,
            embedLatencyMs: 30.1,
            pcaLatencyMs: 5.5,
            tokens: const <TokenInfo>[
              TokenInfo(
                text: '[CLS]',
                id: 101,
                isSpecial: true,
                isContinuation: false,
              ),
              TokenInfo(
                text: 'test',
                id: 3231,
                isSpecial: false,
                isContinuation: false,
              ),
              TokenInfo(
                text: '##s',
                id: 2015,
                isSpecial: false,
                isContinuation: true,
              ),
            ],
            embeddingDim: 384,
            layerCount: 6,
            modelLabel: 'all-MiniLM-L6-v2',
            backendLabel: 'Wasm128 · OpenBLAS + Highway SIMD',
          ),
        );
        final searchRt = searchResponseFromJson(
          jsonDecode(jsonEncode(searchResponseToJson(search)))
              as Map<String, Object?>,
        );
        expect(searchRt.query, 'test query');
        expect(searchRt.results.single.score, closeTo(0.82, 1e-6));
        expect(searchRt.telemetry.tokens.length, 3);
        expect(searchRt.telemetry.tokens[2].isContinuation, isTrue);

        final added = AddDocumentResponse(
          addedDocument: docs[1],
          documents: docs,
          mapData: mapData,
          refreshedSearch: search,
        );
        final addedRt = addDocumentResponseFromJson(
          jsonDecode(jsonEncode(addDocumentResponseToJson(added)))
              as Map<String, Object?>,
        );
        expect(addedRt.addedDocument.id, docs[1].id);
        expect(addedRt.refreshedSearch?.query, 'test query');
      },
    );
  });

  group('IsolateSemanticEngine (realMiniLm when cached)', () {
    test(
      'retrieves exact zero-keyword-overlap semantic matches with cached all-MiniLM-L6-v2',
      () async {
        if (!hasCachedMiniLmModel()) {
          markTestSkipped(
            'Cached all-MiniLM-L6-v2 weights not present at '
            '${defaultMiniLmCacheDir()}',
          );
          return;
        }

        final engine = IsolateSemanticEngine();
        try {
          final init = await engine.initialize(EngineMode.realMiniLm);
          expect(init.embeddingDim, 384);
          expect(init.layerCount, 6);
          expect(init.documents.length, 24);
          expect(init.mapData.pc1VarianceRatio, greaterThan(0.0));
          expect(
            init.mapData.pc1VarianceRatio + init.mapData.pc2VarianceRatio,
            lessThanOrEqualTo(1.0 + 1e-6),
          );

          for (final curated in showcaseQueries) {
            final res = await engine.search(curated.query, topK: 24);
            expect(
              res.results.first.document.id,
              curated.expectedDocId,
              reason:
                  'MiniLM ranked "${res.results.first.document.title}" '
                  '(${res.results.first.score.toStringAsFixed(3)}) for '
                  '"${curated.query}" instead of ${curated.expectedDocId}',
            );
            expect(
              res.results.first.document.category,
              curated.expectedCategory,
            );
            expect(res.results.first.score, greaterThan(0.35));
            expect(
              res.results[0].score - res.results[1].score,
              greaterThan(0.07),
              reason: 'Expected clear #1 vs #2 margin for "${curated.query}"',
            );
          }
        } finally {
          await engine.dispose();
        }
      },
    );
  });
}
