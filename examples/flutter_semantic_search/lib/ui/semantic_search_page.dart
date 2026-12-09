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

import 'package:material_ui/material_ui.dart';

import '../engine/corpus_data.dart';
import '../engine/engine_types.dart';
import '../engine/semantic_engine.dart';
import '../theme/app_theme.dart';
import 'add_doc_dialog.dart';
import 'header_bar.dart';
import 'launch_config.dart';
import 'math_visualizer_pane.dart';
import 'platform_hooks.dart';
import 'results_pane.dart';
import 'search_controls.dart';
import 'showcase_controller.dart';

/// Main workspace page for the Scientific Dart on-device semantic search app.
final class SemanticSearchPage extends StatefulWidget {
  /// Optional injectable engine instance (defaults to [createSemanticEngine]).
  final SemanticEngine? engine;

  /// Parsed CLI and `--dart-define` launch configuration.
  final LaunchConfig launchConfig;

  /// Creates the semantic search showcase page.
  const SemanticSearchPage({
    super.key,
    this.engine,
    this.launchConfig = const LaunchConfig(),
  });

  @override
  State<SemanticSearchPage> createState() => _SemanticSearchPageState();
}

final class _SemanticSearchPageState extends State<SemanticSearchPage> {
  late final SemanticEngine _engine;
  late final bool _ownsEngine;

  final TextEditingController _searchController = TextEditingController();
  final FocusNode _searchFocusNode = FocusNode();

  late EngineMode _mode;
  EngineStatus _status = EngineStatus.idle;
  String _progressMessage = 'Starting semantic search worker...';
  double? _progressValue;
  String? _errorMessage;

  EngineInitResult? _initResult;
  List<CorpusDocument> _documents = List<CorpusDocument>.of(showcaseCorpus);
  EmbeddingMapData? _mapData;
  List<SearchResult> _results = const <SearchResult>[];
  QueryTelemetry? _telemetry;
  String _activeQuery = '';

  bool _isSearching = false;
  int _initGeneration = 0;
  int _searchGeneration = 0;
  Timer? _debounceTimer;

  int? _highlightedDocIndex;
  VisualizerTab _visualizerTab = VisualizerTab.pcaMap;
  int _mobilePaneIndex = 0; // 0 = Notebook, 1 = Math Visualizer

  ShowcaseTourController? _tourController;
  bool _isTourRunning = false;
  bool _isDisposed = false;

  @override
  void initState() {
    super.initState();
    _ownsEngine = widget.engine == null;
    _engine = widget.engine ?? createSemanticEngine();
    _mode = widget.launchConfig.initialMode;

    if (widget.launchConfig.demoTour) {
      _tourController = ShowcaseTourController(
        onTypeText: _handleTourTypeText,
        onExecuteSearch: (String query) => _executeSearch(query),
        onSelectVisualizerTab: (VisualizerTab tab) {
          if (!mounted || _isDisposed) return;
          setState(() => _visualizerTab = tab);
        },
        onRunningChanged: (bool running) {
          if (!mounted || _isDisposed) return;
          setState(() => _isTourRunning = running);
        },
        autoExitAfterTour: widget.launchConfig.autoExitAfterTour,
        onAutoExit: _handleAutoExit,
      );
    }

    unawaited(_initializeEngine(_mode));
  }

  @override
  void dispose() {
    _isDisposed = true;
    _tourController?.cancel(notify: false);
    _debounceTimer?.cancel();
    _searchController.dispose();
    _searchFocusNode.dispose();
    if (_ownsEngine) {
      unawaited(_engine.dispose());
    }
    super.dispose();
  }

  Future<void> _handleAutoExit() async {
    if (_ownsEngine) {
      await _engine.dispose();
    }
    exitShowcaseApp();
  }

  Future<void> _initializeEngine(
    EngineMode targetMode, {
    bool cancelTour = false,
  }) async {
    if (cancelTour) {
      _tourController?.cancel();
    }
    _debounceTimer?.cancel();
    final generation = ++_initGeneration;
    _searchGeneration++;
    final currentDocs = List<CorpusDocument>.unmodifiable(_documents);

    setState(() {
      _mode = targetMode;
      _status = EngineStatus.loading;
      _isSearching = false;
      _progressMessage = targetMode == EngineMode.realMiniLm
          ? 'Preparing all-MiniLM-L6-v2 weights...'
          : 'Building offline 2-layer BERT model...';
      _progressValue = null;
      _errorMessage = null;
    });

    try {
      final result = await _engine.initialize(
        targetMode,
        modelDir: widget.launchConfig.modelDir,
        initialDocuments: currentDocs,
        onProgress: (String message, double? progress) {
          if (!mounted || generation != _initGeneration) return;
          setState(() {
            _status = message.toLowerCase().contains('download')
                ? EngineStatus.downloading
                : EngineStatus.loading;
            _progressMessage = message;
            _progressValue = progress;
          });
        },
      );
      if (!mounted || generation != _initGeneration) return;

      setState(() {
        _initResult = result;
        _documents = result.documents;
        _mapData = result.mapData;
        _status = EngineStatus.ready;
        _progressValue = 1.0;
        _errorMessage = null;
      });

      final tour = _tourController;
      if (tour != null && !tour.isCancelled) {
        // Wait for the first ready frame to paint before printing SHOWCASE_READY.
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (mounted && generation == _initGeneration && !tour.isCancelled) {
            unawaited(tour.start());
          }
        });
      } else if (_activeQuery.trim().isNotEmpty) {
        await _executeSearch(_activeQuery);
      } else {
        final seedQuery =
            widget.launchConfig.initialQuery ?? showcaseQueries.first.query;
        _setSearchFieldText(seedQuery);
        await _executeSearch(seedQuery);
      }
    } catch (error) {
      if (!mounted || generation != _initGeneration) return;
      setState(() {
        _status = EngineStatus.error;
        _errorMessage = error.toString();
      });
    }
  }

  void _handleTourTypeText(String text) {
    if (!mounted || _isDisposed) return;
    _setSearchFieldText(text);
    setState(() {});
  }

  void _setSearchFieldText(String text) {
    _searchController.value = TextEditingValue(
      text: text,
      selection: TextSelection.collapsed(offset: text.length),
    );
  }

  void _handleUserQueryChanged(String value) {
    _tourController?.cancel();
    setState(() {});
    _debounceTimer?.cancel();

    final trimmed = value.trim();
    if (trimmed.isEmpty) {
      _searchGeneration++;
      setState(() {
        _activeQuery = '';
        _results = const <SearchResult>[];
        _telemetry = null;
        _isSearching = false;
        _mapData = _mapData?.withQueryPoint(null);
      });
      return;
    }

    _debounceTimer = Timer(const Duration(milliseconds: 120), () {
      if (mounted) {
        unawaited(_executeSearch(trimmed));
      }
    });
  }

  void _handleUserQuerySubmitted(String value) {
    _tourController?.cancel();
    _debounceTimer?.cancel();
    final trimmed = value.trim();
    if (trimmed.isNotEmpty) {
      unawaited(_executeSearch(trimmed));
    }
  }

  void _handleChipSelected(CuratedQuery curated) {
    _tourController?.cancel();
    _debounceTimer?.cancel();
    _setSearchFieldText(curated.query);
    setState(() {});
    unawaited(_executeSearch(curated.query));
  }

  void _handleClearQuery() {
    _tourController?.cancel();
    _debounceTimer?.cancel();
    _searchController.clear();
    _searchGeneration++;
    setState(() {
      _activeQuery = '';
      _results = const <SearchResult>[];
      _telemetry = null;
      _isSearching = false;
      _mapData = _mapData?.withQueryPoint(null);
    });
  }

  Future<void> _executeSearch(String rawQuery) async {
    final query = rawQuery.trim();
    if (query.isEmpty || _status != EngineStatus.ready) return;

    final generation = ++_searchGeneration;
    setState(() {
      _isSearching = true;
      _activeQuery = query;
    });

    try {
      final response = await _engine.search(query);
      if (!mounted || generation != _searchGeneration) return;

      setState(() {
        _results = response.results;
        _telemetry = response.telemetry;
        _mapData = _mapData?.withQueryPoint(response.queryPoint);
        _isSearching = false;
      });
    } catch (error) {
      if (!mounted || generation != _searchGeneration) return;
      setState(() => _isSearching = false);
      _showTransientError('Search failed: $error');
    }
  }

  Future<void> _handleAddDocPressed() async {
    _tourController?.cancel();
    if (_status != EngineStatus.ready) return;

    final newDocs = await showDialog<List<CorpusDocument>>(
      context: context,
      builder: (BuildContext context) =>
          AddDocDialog(nextIndex: _documents.length + 1),
    );
    if (newDocs == null ||
        newDocs.isEmpty ||
        !mounted ||
        _status != EngineStatus.ready) {
      return;
    }

    final generation = _initGeneration;
    _debounceTimer?.cancel();
    final addSearchGen = ++_searchGeneration;
    setState(() => _isSearching = true);
    try {
      final active = _activeQuery.trim().isEmpty ? null : _activeQuery;
      final response = await _engine.addDocuments(newDocs, activeQuery: active);
      if (!mounted || generation != _initGeneration) return;

      final addedIndex = response.documents.length - 1;
      setState(() {
        _documents = response.documents;
        _mapData = _activeQuery.trim().isEmpty
            ? response.mapData.withQueryPoint(null)
            : response.mapData;
        _highlightedDocIndex = addedIndex;
        if (addSearchGen == _searchGeneration) {
          if (response.refreshedSearch != null) {
            _results = response.refreshedSearch!.results;
            _telemetry = response.refreshedSearch!.telemetry;
          }
          _isSearching = false;
        }
      });
    } catch (error) {
      if (!mounted || generation != _initGeneration) return;
      if (addSearchGen == _searchGeneration) {
        setState(() => _isSearching = false);
      }
      _showTransientError('Failed to add note: $error');
    }
  }

  void _showTransientError(String message) {
    final messenger = ScaffoldMessenger.maybeOf(context);
    if (messenger == null) return;
    messenger
      ..hideCurrentSnackBar()
      ..showSnackBar(
        SnackBar(
          content: Text(message),
          backgroundColor: AppColors.error,
          behavior: SnackBarBehavior.floating,
        ),
      );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: AppColors.background,
      body: SafeArea(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            AppHeaderBar(
              mode: _mode,
              status: _status,
              initResult: _initResult,
              telemetry: _telemetry,
              documentCount: _documents.length,
              isBusy: _isSearching,
              onAddDocPressed: _handleAddDocPressed,
              onModeChanged: (EngineMode nextMode) =>
                  unawaited(_initializeEngine(nextMode, cancelTour: true)),
            ),
            Expanded(
              child: Padding(
                padding: const EdgeInsets.fromLTRB(14, 10, 14, 12),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    SearchControls(
                      controller: _searchController,
                      focusNode: _searchFocusNode,
                      activeQuery: _activeQuery,
                      telemetry: _telemetry,
                      enabled: _status == EngineStatus.ready,
                      isSearching: _isSearching,
                      isTourRunning: _isTourRunning,
                      onQueryChanged: _handleUserQueryChanged,
                      onQuerySubmitted: _handleUserQuerySubmitted,
                      onChipSelected: _handleChipSelected,
                      onClear: _handleClearQuery,
                      onStopTour: () => _tourController?.cancel(),
                    ),
                    const SizedBox(height: 10),
                    Expanded(child: _buildWorkspaceBody()),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildWorkspaceBody() {
    if (_status == EngineStatus.error) {
      return _ErrorPanel(
        message: _errorMessage ?? 'Initialization failed.',
        mode: _mode,
        onRetry: () => unawaited(_initializeEngine(_mode)),
        onSwitchToOffline: _mode == EngineMode.realMiniLm
            ? () => unawaited(_initializeEngine(EngineMode.syntheticDemo))
            : null,
      );
    }

    if (_status != EngineStatus.ready || _mapData == null) {
      return _LoadingPanel(
        mode: _mode,
        status: _status,
        message: _progressMessage,
        progress: _progressValue,
        onSwitchToOffline: _mode == EngineMode.realMiniLm
            ? () => unawaited(_initializeEngine(EngineMode.syntheticDemo))
            : null,
      );
    }

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final isWide = constraints.maxWidth >= 860;
        final resultsPane = ResultsPane(
          results: _results,
          documents: _documents,
          activeQuery: _activeQuery,
          highlightedDocIndex: _highlightedDocIndex,
          onHoverDoc: (int? idx) => setState(() => _highlightedDocIndex = idx),
          onSelectDoc: (int idx) => setState(
            () =>
                _highlightedDocIndex = _highlightedDocIndex == idx ? null : idx,
          ),
        );
        final mathPane = MathVisualizerPane(
          mapData: _mapData,
          results: _results,
          activeTab: _visualizerTab,
          highlightedDocIndex: _highlightedDocIndex,
          onTabChanged: (VisualizerTab tab) {
            _tourController?.cancel();
            setState(() => _visualizerTab = tab);
          },
          onHoverDoc: (int? idx) => setState(() => _highlightedDocIndex = idx),
          onSelectDoc: (int idx) => setState(
            () =>
                _highlightedDocIndex = _highlightedDocIndex == idx ? null : idx,
          ),
        );

        if (isWide) {
          return Row(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Expanded(flex: 48, child: resultsPane),
              const SizedBox(width: 12),
              Expanded(flex: 52, child: mathPane),
            ],
          );
        }

        // Compact mobile/narrow layout: clean 2-pane tab switcher.
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Container(
              padding: const EdgeInsets.all(3),
              decoration: BoxDecoration(
                color: AppColors.surface,
                borderRadius: BorderRadius.circular(9),
                border: Border.all(color: AppColors.border),
              ),
              child: Row(
                children: <Widget>[
                  Expanded(
                    child: _MobilePaneTab(
                      key: const ValueKey<String>('mobile-tab-matches'),
                      label: 'Notebook',
                      icon: Icons.menu_book_rounded,
                      selected: _mobilePaneIndex == 0,
                      onTap: () => setState(() => _mobilePaneIndex = 0),
                    ),
                  ),
                  const SizedBox(width: 4),
                  Expanded(
                    child: _MobilePaneTab(
                      key: const ValueKey<String>('mobile-tab-visualizer'),
                      label: 'Math Visualizer',
                      icon: Icons.scatter_plot_rounded,
                      selected: _mobilePaneIndex == 1,
                      onTap: () => setState(() => _mobilePaneIndex = 1),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 8),
            Expanded(child: _mobilePaneIndex == 0 ? resultsPane : mathPane),
          ],
        );
      },
    );
  }
}

final class _MobilePaneTab extends StatelessWidget {
  final String label;
  final IconData icon;
  final bool selected;
  final VoidCallback onTap;

  const _MobilePaneTab({
    super.key,
    required this.label,
    required this.icon,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(6),
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 7),
        decoration: BoxDecoration(
          color: selected
              ? AppColors.primary.withValues(alpha: 0.16)
              : Colors.transparent,
          borderRadius: BorderRadius.circular(6),
          border: selected
              ? Border.all(color: AppColors.primary.withValues(alpha: 0.45))
              : null,
        ),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 6),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: <Widget>[
              Icon(
                icon,
                size: 14,
                color: selected ? AppColors.primary : AppColors.textTertiary,
              ),
              const SizedBox(width: 6),
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 12,
                    fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                    color: selected
                        ? AppColors.primary
                        : AppColors.textSecondary,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

final class _LoadingPanel extends StatelessWidget {
  final EngineMode mode;
  final EngineStatus status;
  final String message;
  final double? progress;
  final VoidCallback? onSwitchToOffline;

  const _LoadingPanel({
    required this.mode,
    required this.status,
    required this.message,
    required this.progress,
    required this.onSwitchToOffline,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        color: AppColors.surface,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: AppColors.border),
      ),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 460),
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Container(
                  width: 44,
                  height: 44,
                  decoration: BoxDecoration(
                    color: AppColors.primary.withValues(alpha: 0.12),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(
                      color: AppColors.primary.withValues(alpha: 0.4),
                    ),
                  ),
                  child: const Icon(
                    Icons.memory_rounded,
                    color: AppColors.primary,
                    size: 24,
                  ),
                ),
                const SizedBox(height: 14),
                Text(
                  status == EngineStatus.downloading
                      ? 'Downloading ${mode.label} Weights'
                      : 'Initializing ${mode.label}',
                  style: const TextStyle(
                    color: AppColors.textPrimary,
                    fontSize: 16,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  message,
                  textAlign: TextAlign.center,
                  style: AppTextStyles.mono(
                    fontSize: 11.5,
                    color: AppColors.textSecondary,
                  ),
                ),
                const SizedBox(height: 16),
                ClipRRect(
                  borderRadius: BorderRadius.circular(999),
                  child: LinearProgressIndicator(
                    value: progress,
                    minHeight: 6,
                    backgroundColor: AppColors.surfaceInput,
                    valueColor: const AlwaysStoppedAnimation<Color>(
                      AppColors.primary,
                    ),
                  ),
                ),
                if (onSwitchToOffline != null) ...<Widget>[
                  const SizedBox(height: 14),
                  TextButton(
                    onPressed: onSwitchToOffline,
                    style: TextButton.styleFrom(
                      foregroundColor: AppColors.textSecondary,
                    ),
                    child: const Text('Use Instant Offline Demo Instead'),
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}

final class _ErrorPanel extends StatelessWidget {
  final String message;
  final EngineMode mode;
  final VoidCallback onRetry;
  final VoidCallback? onSwitchToOffline;

  const _ErrorPanel({
    required this.message,
    required this.mode,
    required this.onRetry,
    required this.onSwitchToOffline,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        color: AppColors.surface,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: AppColors.error.withValues(alpha: 0.45)),
      ),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 480),
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                const Icon(
                  Icons.error_outline_rounded,
                  size: 36,
                  color: AppColors.error,
                ),
                const SizedBox(height: 10),
                Text(
                  'Failed to initialize ${mode.label}',
                  style: const TextStyle(
                    color: AppColors.textPrimary,
                    fontSize: 15.5,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  message,
                  maxLines: 4,
                  overflow: TextOverflow.ellipsis,
                  textAlign: TextAlign.center,
                  style: AppTextStyles.mono(
                    fontSize: 11,
                    color: AppColors.textSecondary,
                  ),
                ),
                const SizedBox(height: 16),
                Wrap(
                  spacing: 10,
                  runSpacing: 8,
                  alignment: WrapAlignment.center,
                  children: <Widget>[
                    FilledButton(
                      onPressed: onRetry,
                      style: FilledButton.styleFrom(
                        backgroundColor: AppColors.primary,
                        foregroundColor: AppColors.background,
                      ),
                      child: const Text('Retry'),
                    ),
                    if (onSwitchToOffline != null)
                      OutlinedButton(
                        onPressed: onSwitchToOffline,
                        style: OutlinedButton.styleFrom(
                          foregroundColor: AppColors.textPrimary,
                          side: const BorderSide(color: AppColors.border),
                        ),
                        child: const Text('Switch to Offline Demo'),
                      ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
