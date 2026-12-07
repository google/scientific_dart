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

import '../engine/corpus_data.dart';
import 'math_visualizer_pane.dart';
import 'platform_hooks.dart';

/// Drives the automated ~16-second cinematic showcase tour when launched with
/// `--demo-tour` or `--dart-define=SHOWCASE_DEMO=true`.
///
/// Emits `SHOWCASE_READY` on stdout once the initial frame is painted and
/// `SHOWCASE_TOUR_DONE` as soon as the first full tour pass completes.
final class ShowcaseTourController {
  /// Callback to update the visible search input text during simulated typing.
  final void Function(String text) onTypeText;

  /// Callback to trigger an immediate semantic search and await its completion.
  final Future<void> Function(String query) onExecuteSearch;

  /// Callback to switch the right-hand `package:ndarray` visualizer tab.
  final void Function(VisualizerTab tab) onSelectVisualizerTab;

  /// Callback to notify UI when tour running state changes.
  final void Function(bool running) onRunningChanged;

  /// Optional callback invoked when `autoExitAfterTour` completes.
  final Future<void> Function()? onAutoExit;

  /// Whether to exit cleanly once the first tour pass completes.
  final bool autoExitAfterTour;

  bool _cancelled = false;
  bool _running = false;
  bool _notifyOnStop = true;
  bool _emittedReady = false;
  bool _emittedDone = false;

  /// Creates a showcase tour controller.
  ShowcaseTourController({
    required this.onTypeText,
    required this.onExecuteSearch,
    required this.onSelectVisualizerTab,
    required this.onRunningChanged,
    required this.autoExitAfterTour,
    this.onAutoExit,
  });

  /// Whether the automated tour is currently active.
  bool get isRunning => _running;

  /// Whether [cancel] has been called on this tour controller.
  bool get isCancelled => _cancelled;

  /// Emits the `SHOWCASE_READY` synchronization marker once on stdout.
  Future<void> notifyReady() async {
    if (_emittedReady) return;
    _emittedReady = true;
    await _emitMarker('SHOWCASE_READY');
  }

  /// Starts the cinematic demo sequence.
  Future<void> start() async {
    if (_running || _cancelled) return;
    _notifyOnStop = true;
    _running = true;
    onRunningChanged(true);

    try {
      await notifyReady();

      while (!_cancelled) {
        await _runSinglePass();
        if (_cancelled) break;

        if (!_emittedDone) {
          _emittedDone = true;
          await _emitMarker('SHOWCASE_TOUR_DONE');
        }

        if (autoExitAfterTour) {
          await _pause(const Duration(milliseconds: 150));
          await onAutoExit?.call();
          return;
        }

        // Brief breathing room before looping for interactive kiosk mode.
        await _pause(const Duration(milliseconds: 1200));
      }
    } finally {
      final shouldNotify = _running && _notifyOnStop;
      _running = false;
      if (shouldNotify) {
        onRunningChanged(false);
      }
    }
  }

  /// Cancels the tour immediately (e.g. on user interaction or widget dispose).
  ///
  /// Pass `notify: false` when cancelling from `State.dispose` so callbacks do
  /// not invoke `setState` on a defunct element.
  void cancel({bool notify = true}) {
    _cancelled = true;
    if (!notify) {
      _notifyOnStop = false;
    }
    if (_running) {
      _running = false;
      if (notify) {
        onRunningChanged(false);
      }
    }
  }

  Future<void> _runSinglePass() async {
    onSelectVisualizerTab(VisualizerTab.pcaMap);
    await _pause(const Duration(milliseconds: 220));
    if (_cancelled) return;

    // 1. Home & Health zero-keyword sleep query.
    await _typeAndSearch(
      showcaseQueries[0].query,
      charDelayMs: 20,
      holdDuration: const Duration(milliseconds: 3000),
    );
    if (_cancelled) return;

    // 2. Recipes & Cooking semantic query (star glides across the 2D SVD map).
    await _typeAndSearch(
      showcaseQueries[1].query,
      charDelayMs: 18,
      holdDuration: const Duration(milliseconds: 3000),
    );
    if (_cancelled) return;

    // 3. Travel & Outdoors carry-on luggage query.
    await _typeAndSearch(
      showcaseQueries[2].query,
      charDelayMs: 20,
      holdDuration: const Duration(milliseconds: 2800),
    );
    if (_cancelled) return;

    // 4. Flip to live BLAS matmul Cosine Similarity Matrix tab.
    onSelectVisualizerTab(VisualizerTab.cosineMatrix);
    await _pause(const Duration(milliseconds: 2500));
    if (_cancelled) return;

    // 5. Return to 2D PCA Map + Books & Learning query.
    onSelectVisualizerTab(VisualizerTab.pcaMap);
    await _pause(const Duration(milliseconds: 250));
    if (_cancelled) return;

    await _typeAndSearch(
      showcaseQueries[3].query,
      charDelayMs: 18,
      holdDuration: const Duration(milliseconds: 2400),
    );
  }

  Future<void> _typeAndSearch(
    String query, {
    required int charDelayMs,
    required Duration holdDuration,
  }) async {
    // Type 2 characters per step for silky smooth 24fps GIF motion.
    for (var i = 2; i <= query.length; i += 2) {
      if (_cancelled) return;
      onTypeText(query.substring(0, i));
      await _pause(Duration(milliseconds: charDelayMs));
    }
    if (_cancelled) return;
    onTypeText(query);
    await onExecuteSearch(query);
    if (_cancelled) return;
    await _pause(holdDuration);
  }

  Future<void> _pause(Duration duration) async {
    if (_cancelled) return;
    const slice = Duration(milliseconds: 50);
    var remaining = duration;
    while (remaining > Duration.zero && !_cancelled) {
      final step = remaining < slice ? remaining : slice;
      await Future<void>.delayed(step);
      remaining -= step;
    }
  }

  Future<void> _emitMarker(String marker) => emitShowcaseMarker(marker);
}
