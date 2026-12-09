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

import '../engine/engine_types.dart';
import '../theme/app_theme.dart';
import 'pca_map_painter.dart';

/// Interactive 2D PCA embedding map widget with smooth query-star interpolation,
/// pointer hover hit-testing, category legend strip, and ndarray math footer.
final class PcaMapView extends StatefulWidget {
  /// Snapshot of 2D PCA projection data.
  final EmbeddingMapData mapData;

  /// Current ranked search results for highlighting Top-3 rays and ranks.
  final List<SearchResult> results;

  /// Currently hovered or selected document index.
  final int? highlightedDocIndex;

  /// Callback when a node is hovered (`null` on exit).
  final ValueChanged<int?> onHoverDoc;

  /// Callback when a node is clicked/tapped.
  final ValueChanged<int> onSelectDoc;

  /// Creates the interactive 2D PCA map widget.
  const PcaMapView({
    super.key,
    required this.mapData,
    required this.results,
    required this.highlightedDocIndex,
    required this.onHoverDoc,
    required this.onSelectDoc,
  });

  @override
  State<PcaMapView> createState() => _PcaMapViewState();
}

final class _PcaMapViewState extends State<PcaMapView>
    with SingleTickerProviderStateMixin {
  late final AnimationController _moveController;
  Point2D? _fromQueryPoint;
  Point2D? _toQueryPoint;

  @override
  void initState() {
    super.initState();
    _moveController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 620),
    )..value = 1.0;
    _fromQueryPoint = widget.mapData.queryPoint;
    _toQueryPoint = widget.mapData.queryPoint;
  }

  @override
  void didUpdateWidget(covariant PcaMapView oldWidget) {
    super.didUpdateWidget(oldWidget);
    final nextTarget = widget.mapData.queryPoint;
    if (nextTarget != _toQueryPoint) {
      final currentAnimated = _interpolatedQueryPoint;
      _fromQueryPoint = currentAnimated ?? nextTarget;
      _toQueryPoint = nextTarget;
      if (nextTarget != null) {
        unawaited(_moveController.forward(from: 0.0));
      } else {
        _moveController.value = 1.0;
      }
    }
  }

  @override
  void dispose() {
    _moveController.dispose();
    super.dispose();
  }

  Point2D? get _interpolatedQueryPoint {
    final target = _toQueryPoint;
    if (target == null) return null;
    final start = _fromQueryPoint ?? target;
    final t = Curves.easeInOutCubic.transform(_moveController.value);
    return Point2D(
      start.x + (target.x - start.x) * t,
      start.y + (target.y - start.y) * t,
    );
  }

  int? _hitTestDoc(Offset localPosition, Size canvasSize) {
    final transform = PcaViewportTransform.fit(
      canvasSize: canvasSize,
      docPoints: widget.mapData.docPoints,
      queryPoint: _interpolatedQueryPoint ?? widget.mapData.queryPoint,
    );
    int? bestIndex;
    var bestDist = 20.0;
    for (var i = 0; i < widget.mapData.docPoints.length; i++) {
      final pos = transform.toCanvas(widget.mapData.docPoints[i]);
      final dist = (pos - localPosition).distance;
      if (dist < bestDist) {
        bestDist = dist;
        bestIndex = i;
      }
    }
    return bestIndex;
  }

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Expanded(
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final size = Size(constraints.maxWidth, constraints.maxHeight);
              return MouseRegion(
                onHover: (PointerEvent event) {
                  final hit = _hitTestDoc(event.localPosition, size);
                  if (hit != widget.highlightedDocIndex) {
                    widget.onHoverDoc(hit);
                  }
                },
                onExit: (_) => widget.onHoverDoc(null),
                child: GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onTapDown: (TapDownDetails details) {
                    final hit = _hitTestDoc(details.localPosition, size);
                    if (hit != null) {
                      widget.onSelectDoc(hit);
                    }
                  },
                  child: AnimatedBuilder(
                    animation: _moveController,
                    builder: (BuildContext context, Widget? _) {
                      return CustomPaint(
                        key: const ValueKey<String>('pca-map-canvas'),
                        size: size,
                        painter: PcaMapPainter(
                          mapData: widget.mapData,
                          results: widget.results,
                          animatedQueryPoint: _interpolatedQueryPoint,
                          arrivalProgress: _moveController.value,
                          highlightedDocIndex: widget.highlightedDocIndex,
                        ),
                      );
                    },
                  ),
                ),
              );
            },
          ),
        ),
        const SizedBox(height: 8),
        // Bottom category legend + ndarray math pipeline footer.
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
          decoration: BoxDecoration(
            color: AppColors.surfaceInput,
            borderRadius: BorderRadius.circular(8),
            border: Border.all(color: AppColors.border),
          ),
          child: Wrap(
            spacing: 12,
            runSpacing: 6,
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: <Widget>[
              Wrap(
                spacing: 10,
                runSpacing: 4,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: <Widget>[
                  for (final category in DocumentCategory.values)
                    _LegendItem(category: category),
                ],
              ),
              Text(
                'Computed live via ndarray: mean → subtract → svd → matmul '
                '(${widget.mapData.pcaLatencyMs.toStringAsFixed(1)} ms)',
                style: AppTextStyles.mono(
                  fontSize: 10,
                  color: AppColors.textSecondary,
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

final class _LegendItem extends StatelessWidget {
  final DocumentCategory category;

  const _LegendItem({required this.category});

  @override
  Widget build(BuildContext context) {
    final accent = AppColors.categoryColor(category);
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Container(
          width: 7.5,
          height: 7.5,
          decoration: BoxDecoration(color: accent, shape: BoxShape.circle),
        ),
        const SizedBox(width: 5),
        Text(
          category.shortLabel,
          style: const TextStyle(
            color: AppColors.textSecondary,
            fontSize: 10.5,
            fontWeight: FontWeight.w500,
          ),
        ),
      ],
    );
  }
}
