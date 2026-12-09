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

import 'package:material_ui/material_ui.dart';

import 'engine/semantic_engine.dart';
import 'theme/app_theme.dart';
import 'ui/launch_config.dart';
import 'ui/semantic_search_page.dart';

/// Launches the Scientific Dart on-device semantic search showcase app.
///
/// Supports optional desktop CLI flags:
/// - `--demo-tour` (or `--dart-define=SHOWCASE_DEMO=true`)
/// - `--auto-exit-after-tour`
/// - `--mode=real|synthetic`
/// - `--model-dir=/path/to/all-MiniLM-L6-v2`
/// - `--query="..."`
void main(List<String> args) {
  final launchConfig = LaunchConfig.fromArgsAndEnvironment(args);
  runApp(SemanticSearchApp(launchConfig: launchConfig));
}

/// Root Material 3 application widget for the semantic search showcase.
final class SemanticSearchApp extends StatelessWidget {
  /// Parsed launch configuration.
  final LaunchConfig launchConfig;

  /// Optional injectable engine for widget testing.
  final SemanticEngine? engine;

  /// Creates the root semantic search showcase app.
  const SemanticSearchApp({
    super.key,
    this.launchConfig = const LaunchConfig(),
    this.engine,
  });

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Scientific Dart — On-Device Semantic Search',
      debugShowCheckedModeBanner: false,
      theme: buildAppTheme(),
      home: SemanticSearchPage(engine: engine, launchConfig: launchConfig),
    );
  }
}
