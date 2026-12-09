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

import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_semantic_search/engine/corpus_data.dart';
import 'package:flutter_semantic_search/engine/engine_types.dart';
import 'package:flutter_semantic_search/engine/semantic_engine.dart';
import 'package:flutter_semantic_search/main.dart';
import 'package:flutter_semantic_search/ui/launch_config.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

/// Deterministic lightweight fake [SemanticEngine] for fast, isolated UI tests.
final class FakeSemanticEngine implements SemanticEngine {
  EngineMode? _mode;
  EngineStatus _status = EngineStatus.idle;
  bool _disposed = false;
  List<CorpusDocument> _documents = <CorpusDocument>[];

  /// Optional gate to pause a `realMiniLm` initialization in flight.
  Completer<void>? realInitGate;

  /// When `true`, [search] throws to test transient error snackbars.
  bool failNextSearch = false;

  /// Records every query executed against [search].
  final List<String> searchedQueries = <String>[];

  /// Records each document batch passed to [addDocuments].
  final List<List<CorpusDocument>> addedBatches = <List<CorpusDocument>>[];

  @override
  EngineMode? get currentMode => _mode;

  @override
  EngineStatus get status => _status;

  @override
  bool get isDisposed => _disposed;

  @override
  Future<EngineInitResult> initialize(
    EngineMode mode, {
    String? modelDir,
    List<CorpusDocument>? initialDocuments,
    void Function(String status, double? progress)? onProgress,
  }) async {
    if (mode == EngineMode.realMiniLm && realInitGate != null) {
      onProgress?.call('Downloading model.safetensors...', 0.2);
      await realInitGate!.future;
    } else {
      onProgress?.call('Loading fake model...', 0.5);
    }
    _mode = mode;
    _documents = List<CorpusDocument>.of(initialDocuments ?? showcaseCorpus);
    _status = EngineStatus.ready;
    onProgress?.call('Ready', 1.0);

    return EngineInitResult(
      mode: mode,
      documents: _documents,
      mapData: _buildMapData(_documents),
      initLatencyMs: 18.4,
      embeddingDim: mode == EngineMode.realMiniLm ? 384 : 128,
      layerCount: mode == EngineMode.realMiniLm ? 6 : 2,
      parameterCount: mode == EngineMode.realMiniLm ? 22713216 : 620000,
      modelLabel: mode == EngineMode.realMiniLm
          ? 'all-MiniLM-L6-v2'
          : 'Synthetic 2L BERT',
      backendLabel: 'OpenBLAS + Highway SIMD',
    );
  }

  @override
  Future<SearchResponse> search(String query, {int? topK}) async {
    if (failNextSearch) {
      failNextSearch = false;
      throw StateError('Simulated search failure');
    }
    searchedQueries.add(query);
    final preferred = _categoryForQuery(query);
    final scored = <({int index, double score})>[];
    for (var i = 0; i < _documents.length; i++) {
      final doc = _documents[i];
      final base = doc.category == preferred ? 0.78 : 0.22;
      final keywordBonus =
          doc.title.toLowerCase().contains(query.toLowerCase().split(' ').first)
          ? 0.14
          : 0.0;
      final score = (base + keywordBonus - (i % 4) * 0.04).clamp(0.05, 0.96);
      scored.add((index: i, score: score));
    }
    scored.sort((a, b) => b.score.compareTo(a.score));

    final k = topK == null ? scored.length : math.min(topK, scored.length);
    final results = <SearchResult>[
      for (var r = 0; r < k; r++)
        SearchResult(
          docIndex: scored[r].index,
          document: _documents[scored[r].index],
          score: scored[r].score,
          rank: r + 1,
        ),
    ];

    final words = query
        .trim()
        .toLowerCase()
        .split(RegExp(r'\s+'))
        .where((String w) => w.isNotEmpty)
        .toList();
    final tokens = <TokenInfo>[
      const TokenInfo(text: '[CLS]', id: 101, isSpecial: true),
      for (var i = 0; i < words.length; i++)
        if (words[i].endsWith('ing') && words[i].length > 5) ...<TokenInfo>[
          TokenInfo(
            text: words[i].substring(0, words[i].length - 3),
            id: 2000 + i * 2,
          ),
          TokenInfo(text: '##ing', id: 2001 + i * 2, isContinuation: true),
        ] else
          TokenInfo(text: words[i], id: 2000 + i * 2),
      const TokenInfo(text: '[SEP]', id: 102, isSpecial: true),
    ];

    return SearchResponse(
      query: query,
      results: results,
      queryPoint: _categoryCenter(preferred),
      telemetry: QueryTelemetry(
        queryLatencyMs: 11.2,
        embedLatencyMs: 9.8,
        pcaLatencyMs: 0.4,
        tokens: tokens,
        embeddingDim: _mode == EngineMode.realMiniLm ? 384 : 128,
        layerCount: _mode == EngineMode.realMiniLm ? 6 : 2,
        modelLabel: _mode == EngineMode.realMiniLm
            ? 'all-MiniLM-L6-v2'
            : 'Synthetic 2L BERT',
        backendLabel: 'OpenBLAS + Highway SIMD',
      ),
    );
  }

  @override
  Future<AddDocumentResponse> addDocument(
    CorpusDocument document, {
    String? activeQuery,
    int? topK,
  }) => addDocuments(
    <CorpusDocument>[document],
    activeQuery: activeQuery,
    topK: topK,
  );

  @override
  Future<AddDocumentResponse> addDocuments(
    List<CorpusDocument> documents, {
    String? activeQuery,
    int? topK,
  }) async {
    addedBatches.add(List<CorpusDocument>.unmodifiable(documents));
    _documents = <CorpusDocument>[..._documents, ...documents];
    SearchResponse? refreshed;
    if (activeQuery != null && activeQuery.trim().isNotEmpty) {
      refreshed = await search(activeQuery, topK: topK);
    }
    return AddDocumentResponse(
      addedDocument: documents.last,
      documents: _documents,
      mapData: _buildMapData(_documents, queryPoint: refreshed?.queryPoint),
      refreshedSearch: refreshed,
    );
  }

  @override
  Future<void> dispose() async {
    _disposed = true;
    _status = EngineStatus.idle;
  }

  static DocumentCategory _categoryForQuery(String query) {
    final lower = query.toLowerCase();
    if (lower.contains('soup') ||
        lower.contains('asian') ||
        lower.contains('pizza') ||
        lower.contains('bread')) {
      return DocumentCategory.recipesKitchen;
    }
    if (lower.contains('pack') ||
        lower.contains('luggage') ||
        lower.contains('flying') ||
        lower.contains('overseas') ||
        lower.contains('mountain') ||
        lower.contains('trek') ||
        lower.contains('trip')) {
      return DocumentCategory.travelOutdoors;
    }
    if (lower.contains('remember') ||
        lower.contains('read') ||
        lower.contains('book') ||
        lower.contains('jazz')) {
      return DocumentCategory.booksIdeas;
    }
    return DocumentCategory.homeHealth;
  }

  static Point2D _categoryCenter(DocumentCategory category) =>
      switch (category) {
        DocumentCategory.recipesKitchen => const Point2D(-0.75, 0.72),
        DocumentCategory.travelOutdoors => const Point2D(0.75, 0.68),
        DocumentCategory.booksIdeas => const Point2D(-0.68, -0.70),
        DocumentCategory.homeHealth => const Point2D(0.72, -0.68),
      };

  static EmbeddingMapData _buildMapData(
    List<CorpusDocument> docs, {
    Point2D? queryPoint,
  }) {
    final points = <Point2D>[];
    for (var i = 0; i < docs.length; i++) {
      final center = _categoryCenter(docs[i].category);
      final angle = (i % 6) * math.pi / 3;
      points.add(
        Point2D(
          center.x + math.cos(angle) * 0.22,
          center.y + math.sin(angle) * 0.22,
        ),
      );
    }
    final n = docs.length;
    final matrix = Float32List(n * n);
    for (var r = 0; r < n; r++) {
      for (var c = 0; c < n; c++) {
        if (r == c) {
          matrix[r * n + c] = 1.0;
        } else if (docs[r].category == docs[c].category) {
          matrix[r * n + c] = 0.72;
        } else {
          matrix[r * n + c] = 0.14;
        }
      }
    }
    return EmbeddingMapData(
      documents: docs,
      docPoints: points,
      queryPoint: queryPoint,
      pc1VarianceRatio: 0.342,
      pc2VarianceRatio: 0.218,
      similarityMatrix: matrix,
      pcaLatencyMs: 0.6,
    );
  }
}

void main() {
  testWidgets('renders cleanly at desktop 1280x760 with zero overflow', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(1280, 760);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final fakeEngine = FakeSemanticEngine();
    await tester.pumpWidget(
      SemanticSearchApp(
        engine: fakeEngine,
        launchConfig: const LaunchConfig(initialMode: EngineMode.realMiniLm),
      ),
    );
    await tester.pumpAndSettle();

    expect(tester.takeException(), isNull);
    expect(find.text('Scientific Dart'), findsOneWidget);
    expect(find.text('Ranked Semantic Matches'), findsOneWidget);
    expect(
      find.byKey(const ValueKey<String>('pca-map-canvas')),
      findsOneWidget,
    );
    expect(find.text('[CLS]'), findsOneWidget);
    expect(find.text('[SEP]'), findsOneWidget);
    expect(find.text('##ing'), findsAtLeastNWidgets(1));
    expect(find.textContaining('11.2 ms'), findsOneWidget);
    expect(fakeEngine.searchedQueries, isNotEmpty);
  });

  testWidgets('renders cleanly at mobile 390x844 with zero overflow', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final fakeEngine = FakeSemanticEngine();
    await tester.pumpWidget(
      SemanticSearchApp(
        engine: fakeEngine,
        launchConfig: const LaunchConfig(initialMode: EngineMode.syntheticDemo),
      ),
    );
    await tester.pumpAndSettle();

    expect(tester.takeException(), isNull);
    expect(find.text('Scientific Dart'), findsOneWidget);
    expect(
      find.byKey(const ValueKey<String>('mobile-tab-matches')),
      findsOneWidget,
    );
    expect(
      find.byKey(const ValueKey<String>('mobile-tab-visualizer')),
      findsOneWidget,
    );

    // Switch to the Math Visualizer tab on mobile.
    await tester.tap(
      find.byKey(const ValueKey<String>('mobile-tab-visualizer')),
    );
    await tester.pumpAndSettle();

    expect(tester.takeException(), isNull);
    expect(
      find.byKey(const ValueKey<String>('pca-map-canvas')),
      findsOneWidget,
    );
  });

  testWidgets(
    'clicking curated query chip updates results and WordPiece strip',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1280, 760);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final fakeEngine = FakeSemanticEngine();
      await tester.pumpWidget(SemanticSearchApp(engine: fakeEngine));
      await tester.pumpAndSettle();

      // Tap the Recipes & Cooking curated query chip.
      final soupChip = find.byKey(
        const ValueKey<String>('query-chip-Comforting soup'),
      );
      expect(soupChip, findsOneWidget);
      await tester.tap(soupChip);
      await tester.pumpAndSettle();

      expect(
        fakeEngine.searchedQueries.last,
        'warm comforting soup with Asian flavors',
      );
      expect(find.text('soup'), findsOneWidget);
      expect(find.text('asian'), findsOneWidget);
      expect(find.text('Rich Miso & Ginger Ramen Broth'), findsOneWidget);
    },
  );

  testWidgets('switches visualizer tab to Cosine Matrix (BLAS matmul)', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(1280, 760);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final fakeEngine = FakeSemanticEngine();
    await tester.pumpWidget(SemanticSearchApp(engine: fakeEngine));
    await tester.pumpAndSettle();

    expect(
      find.byKey(const ValueKey<String>('pca-map-canvas')),
      findsOneWidget,
    );

    await tester.tap(
      find.byKey(const ValueKey<String>('viz-tab-cosineMatrix')),
    );
    await tester.pumpAndSettle();

    expect(tester.takeException(), isNull);
    expect(
      find.byKey(const ValueKey<String>('cosine-matrix-canvas')),
      findsOneWidget,
    );
    expect(find.textContaining('matmul(E, E.transposed)'), findsOneWidget);
  });

  testWidgets('+ Add Doc dialog embeds and adds a live document', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(1280, 760);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final fakeEngine = FakeSemanticEngine();
    await tester.pumpWidget(SemanticSearchApp(engine: fakeEngine));
    await tester.pumpAndSettle();

    expect(find.text('24 docs'), findsOneWidget);

    await tester.tap(find.byKey(const ValueKey<String>('add-doc-button')));
    await tester.pumpAndSettle();

    expect(find.text('Add Notes to Vault'), findsOneWidget);

    await tester.enterText(
      find.byKey(const ValueKey<String>('add-doc-title-input')),
      'Cast-Iron Margherita Pizza Dough',
    );
    await tester.enterText(
      find.byKey(const ValueKey<String>('add-doc-body-input')),
      'Cold-ferment high-hydration dough for forty-eight hours and bake in a hot skillet.',
    );
    await tester.tap(
      find.byKey(const ValueKey<String>('add-doc-submit-button')),
    );
    await tester.pumpAndSettle();

    expect(tester.takeException(), isNull);
    expect(find.text('25 docs'), findsOneWidget);
  });

  testWidgets('+ Add Note bulk paste embeds multiple notes at once', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(1280, 760);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final fakeEngine = FakeSemanticEngine();
    await tester.pumpWidget(SemanticSearchApp(engine: fakeEngine));
    await tester.pumpAndSettle();

    expect(find.text('24 docs'), findsOneWidget);

    await tester.tap(find.byKey(const ValueKey<String>('add-doc-button')));
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const ValueKey<String>('add-doc-mode-bulk')));
    await tester.pumpAndSettle();

    await tester.enterText(
      find.byKey(const ValueKey<String>('add-doc-bulk-input')),
      'Pasta Carbonara: Whisk egg yolks with Pecorino and toss with hot guanciale.\n\n'
      '# Focus Breathing\nInhale four seconds, hold four seconds, exhale six seconds.\n\n'
      'Packing a compact headlamp and power bank saves every late trail descent.',
    );
    await tester.pumpAndSettle();

    expect(find.text('3 notes detected'), findsOneWidget);

    await tester.tap(
      find.byKey(const ValueKey<String>('add-doc-submit-button')),
    );
    await tester.pumpAndSettle();

    expect(tester.takeException(), isNull);
    expect(find.text('27 docs'), findsOneWidget);
    expect(fakeEngine.addedBatches.length, 1);
    expect(fakeEngine.addedBatches.single.length, 3);
  });

  testWidgets(
    'switching to Offline Demo mid-download ignores stale MiniLM completion',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1280, 760);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final gate = Completer<void>();
      final fakeEngine = FakeSemanticEngine()..realInitGate = gate;
      await tester.pumpWidget(SemanticSearchApp(engine: fakeEngine));
      await tester.pump();

      expect(find.text('Use Instant Offline Demo Instead'), findsOneWidget);

      await tester.tap(find.text('Use Instant Offline Demo Instead'));
      await tester.pumpAndSettle();

      // Offline Demo is now active and ready.
      expect(find.textContaining('Synthetic 2L BERT'), findsOneWidget);

      // Even if the superseded MiniLM init completes later, it must not clobber UI state.
      gate.complete();
      await tester.pumpAndSettle();

      expect(find.textContaining('Synthetic 2L BERT'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('search error surfaces in a visible SnackBar', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(1280, 760);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final fakeEngine = FakeSemanticEngine();
    await tester.pumpWidget(SemanticSearchApp(engine: fakeEngine));
    await tester.pumpAndSettle();

    fakeEngine.failNextSearch = true;
    await tester.tap(
      find.byKey(const ValueKey<String>('query-chip-Comforting soup')),
    );
    await tester.pumpAndSettle();

    expect(find.textContaining('Search failed:'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'disposing mid-demo-tour does not trigger defunct setState assertion',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1280, 760);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final fakeEngine = FakeSemanticEngine();
      await tester.pumpWidget(
        SemanticSearchApp(
          engine: fakeEngine,
          launchConfig: const LaunchConfig(
            initialMode: EngineMode.syntheticDemo,
            demoTour: true,
          ),
        ),
      );
      // Let initialization complete, post-frame callback start the tour, and
      // simulated typing begin before unmounting mid-tour.
      await tester.pump();
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 350));
      expect(find.text('DEMO TOUR'), findsOneWidget);

      // Unmount the page while the tour is actively running.
      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump(const Duration(milliseconds: 200));

      expect(tester.takeException(), isNull);
    },
  );
}
