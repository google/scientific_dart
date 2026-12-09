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

import '../engine/engine_types.dart';
import 'platform_hooks.dart';

/// Parsed CLI and `--dart-define` launch configuration for the showcase app.
final class LaunchConfig {
  /// Whether the automated cinematic showcase tour should run on startup.
  final bool demoTour;

  /// Whether the process should exit cleanly right after the tour finishes.
  final bool autoExitAfterTour;

  /// Initial transformer backend mode (`realMiniLm` or `syntheticDemo`).
  final EngineMode initialMode;

  /// Optional override directory for cached `all-MiniLM-L6-v2` weights.
  final String? modelDir;

  /// Optional initial search query executed once initialization finishes.
  final String? initialQuery;

  /// Creates an immutable launch configuration.
  const LaunchConfig({
    this.demoTour = false,
    this.autoExitAfterTour = false,
    this.initialMode = EngineMode.realMiniLm,
    this.modelDir,
    this.initialQuery,
  });

  /// Parses desktop CLI [args] combined with compile-time `--dart-define`
  /// environment flags (`SHOWCASE_DEMO`, `SHOWCASE_MODE`, `SHOWCASE_MODEL_DIR`).
  factory LaunchConfig.fromArgsAndEnvironment(List<String> args) {
    var demoTour = const bool.fromEnvironment('SHOWCASE_DEMO');
    var autoExitAfterTour = const bool.fromEnvironment('SHOWCASE_AUTO_EXIT');
    final envMode = const String.fromEnvironment('SHOWCASE_MODE');
    final envModelDir = const String.fromEnvironment('SHOWCASE_MODEL_DIR');

    EngineMode initialMode = _parseMode(envMode) ?? EngineMode.realMiniLm;
    String? modelDir = envModelDir.isEmpty ? null : envModelDir;
    String? initialQuery;

    for (var i = 0; i < args.length; i++) {
      final arg = args[i];
      if (arg == '--demo-tour' || arg == '--showcase-demo') {
        demoTour = true;
      } else if (arg == '--auto-exit-after-tour' || arg == '--auto-exit') {
        autoExitAfterTour = true;
      } else if (arg.startsWith('--mode=')) {
        final parsed = _parseMode(arg.substring('--mode='.length));
        if (parsed != null) initialMode = parsed;
      } else if (arg == '--mode' && i + 1 < args.length) {
        final parsed = _parseMode(args[++i]);
        if (parsed != null) initialMode = parsed;
      } else if (arg.startsWith('--model-dir=')) {
        final value = arg.substring('--model-dir='.length).trim();
        if (value.isNotEmpty) modelDir = value;
      } else if (arg == '--model-dir' && i + 1 < args.length) {
        final value = args[++i].trim();
        if (value.isNotEmpty) modelDir = value;
      } else if (arg.startsWith('--query=')) {
        final value = arg.substring('--query='.length).trim();
        if (value.isNotEmpty) initialQuery = value;
      } else if (arg == '--query' && i + 1 < args.length) {
        final value = args[++i].trim();
        if (value.isNotEmpty) initialQuery = value;
      }
    }

    final queryParams = platformQueryParameters();
    final webDemo = queryParams['demo'] ?? queryParams['demo-tour'];
    if (webDemo == '1' || webDemo == 'true') {
      demoTour = true;
    }
    final webMode = queryParams['mode'];
    if (webMode != null) {
      final parsed = _parseMode(webMode);
      if (parsed != null) initialMode = parsed;
    }
    final webModelUrl =
        queryParams['model-base-url'] ?? queryParams['model-dir'];
    if (webModelUrl != null && webModelUrl.trim().isNotEmpty) {
      modelDir = webModelUrl.trim();
    }
    final webQuery = queryParams['query'];
    if (webQuery != null && webQuery.trim().isNotEmpty) {
      initialQuery = webQuery.trim();
    }

    return LaunchConfig(
      demoTour: demoTour,
      autoExitAfterTour: autoExitAfterTour,
      initialMode: initialMode,
      modelDir: modelDir,
      initialQuery: initialQuery,
    );
  }

  static EngineMode? _parseMode(String raw) =>
      switch (raw.trim().toLowerCase()) {
        'real' || 'minilm' || 'real_minilm' => EngineMode.realMiniLm,
        'synthetic' || 'offline' || 'demo' => EngineMode.syntheticDemo,
        _ => null,
      };
}
