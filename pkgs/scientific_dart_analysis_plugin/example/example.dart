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

/// Demonstrates configuring and inspecting `scientific_dart_analysis_plugin`.
///
/// To enable this plugin in your project, add it to the top-level `plugins:`
/// section of your package or workspace root `analysis_options.yaml`:
///
/// ```yaml
/// plugins:
///   scientific_dart_analysis_plugin: ^0.1.0
/// ```
///
/// Then run `dart analyze` (or restart the Dart Analysis Server in your IDE).
/// See `example/README.md` for per-rule configuration and ignore comments.
library;

import 'package:scientific_dart_analysis_plugin/scientific_dart_analysis_plugin.dart';

void main() {
  final plugin = ScientificDartAnalysisPlugin();
  final rules = createAllScientificDartRules();

  print('Plugin: ${plugin.name}');
  print('Registered rules (${rules.length}):');
  for (final rule in rules) {
    print('  - ${rule.name}: ${rule.description}');
  }
}
