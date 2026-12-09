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

import '../engine/engine_types.dart';
import '../theme/app_theme.dart';
import 'cosine_matrix_view.dart';
import 'pca_map_view.dart';

/// Visualizer tabs displayed in the right-hand `package:ndarray` math pane.
enum VisualizerTab {
  /// Interactive 2D PCA scatter map computed via LAPACK `svd`.
  pcaMap('2D PCA Map (LAPACK SVD)', Icons.scatter_plot_rounded),

  /// Pairwise `N x N` cosine similarity matrix computed via BLAS `matmul`.
  cosineMatrix('Cosine Matrix (BLAS matmul)', Icons.grid_on_rounded);

  /// Display label for the tab switcher.
  final String label;

  /// Leading icon for the tab button.
  final IconData icon;

  const VisualizerTab(this.label, this.icon);
}

/// Right workspace pane hosting the live `package:ndarray` math visualizers
/// with a 2-tab switcher inside the card header.
final class MathVisualizerPane extends StatelessWidget {
  /// Live 2D PCA projection and pairwise cosine similarity matrix snapshot.
  final EmbeddingMapData? mapData;

  /// Current ranked search results.
  final List<SearchResult> results;

  /// Active visualizer tab.
  final VisualizerTab activeTab;

  /// Currently hovered or selected document index.
  final int? highlightedDocIndex;

  /// Called when the user switches tabs.
  final ValueChanged<VisualizerTab> onTabChanged;

  /// Called when a map node is hovered.
  final ValueChanged<int?> onHoverDoc;

  /// Called when a map node is clicked.
  final ValueChanged<int> onSelectDoc;

  /// Creates the math visualizer workspace card.
  const MathVisualizerPane({
    super.key,
    required this.mapData,
    required this.results,
    required this.activeTab,
    required this.highlightedDocIndex,
    required this.onTabChanged,
    required this.onHoverDoc,
    required this.onSelectDoc,
  });

  @override
  Widget build(BuildContext context) {
    final data = mapData;
    return Container(
      decoration: BoxDecoration(
        color: AppColors.surface,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: AppColors.border),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          // Card header with crisp 2-tab switcher.
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            decoration: const BoxDecoration(
              border: Border(bottom: BorderSide(color: AppColors.border)),
            ),
            child: Row(
              children: <Widget>[
                Expanded(
                  child: SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: Container(
                      padding: const EdgeInsets.all(2),
                      decoration: BoxDecoration(
                        color: AppColors.surfaceInput,
                        borderRadius: BorderRadius.circular(8),
                        border: Border.all(color: AppColors.border),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: <Widget>[
                          for (final tab in VisualizerTab.values)
                            _VisualizerTabButton(
                              tab: tab,
                              selected: activeTab == tab,
                              onTap: () => onTabChanged(tab),
                            ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
          // Active visualization body.
          Expanded(
            child: Padding(
              padding: const EdgeInsets.all(10),
              child: data == null
                  ? const Center(
                      child: CircularProgressIndicator(
                        color: AppColors.primary,
                      ),
                    )
                  : AnimatedSwitcher(
                      duration: const Duration(milliseconds: 220),
                      switchInCurve: Curves.easeOutCubic,
                      switchOutCurve: Curves.easeInCubic,
                      child: switch (activeTab) {
                        VisualizerTab.pcaMap => PcaMapView(
                          key: const ValueKey<String>('viz-pca-map'),
                          mapData: data,
                          results: results,
                          highlightedDocIndex: highlightedDocIndex,
                          onHoverDoc: onHoverDoc,
                          onSelectDoc: onSelectDoc,
                        ),
                        VisualizerTab.cosineMatrix => CosineMatrixView(
                          key: const ValueKey<String>('viz-cosine-matrix'),
                          mapData: data,
                          highlightedDocIndex: highlightedDocIndex,
                        ),
                      },
                    ),
            ),
          ),
        ],
      ),
    );
  }
}

final class _VisualizerTabButton extends StatelessWidget {
  final VisualizerTab tab;
  final bool selected;
  final VoidCallback onTap;

  const _VisualizerTabButton({
    required this.tab,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return InkWell(
      key: ValueKey<String>('viz-tab-${tab.name}'),
      onTap: onTap,
      borderRadius: BorderRadius.circular(6),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 160),
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
        decoration: BoxDecoration(
          color: selected
              ? AppColors.primary.withValues(alpha: 0.16)
              : Colors.transparent,
          borderRadius: BorderRadius.circular(6),
          border: selected
              ? Border.all(color: AppColors.primary.withValues(alpha: 0.5))
              : null,
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              tab.icon,
              size: 14,
              color: selected ? AppColors.primary : AppColors.textTertiary,
            ),
            const SizedBox(width: 6),
            Text(
              tab.label,
              style: TextStyle(
                fontSize: 11.5,
                fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                color: selected ? AppColors.primary : AppColors.textSecondary,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
