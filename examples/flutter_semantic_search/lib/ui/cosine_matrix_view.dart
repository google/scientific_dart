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

import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../engine/engine_types.dart';
import '../theme/app_theme.dart';

/// Interactive pairwise cosine-similarity heatmap (`N x N`) computed live via
/// OpenBLAS `matmul(E, E.transposed)`.
final class CosineMatrixView extends StatefulWidget {
  /// Snapshot containing corpus documents and flattened `N x N` similarity grid.
  final EmbeddingMapData mapData;

  /// Currently highlighted document index from the results pane.
  final int? highlightedDocIndex;

  /// Creates the interactive cosine-similarity heatmap widget.
  const CosineMatrixView({
    super.key,
    required this.mapData,
    required this.highlightedDocIndex,
  });

  @override
  State<CosineMatrixView> createState() => _CosineMatrixViewState();
}

final class _CosineMatrixViewState extends State<CosineMatrixView> {
  ({int row, int col})? _hoveredCell;

  ({int row, int col})? _hitTestCell(Offset localPosition, Size size) {
    final n = widget.mapData.documentCount;
    if (n <= 0) return null;
    final gridRect = _CosineMatrixPainter.computeGridRect(size);
    if (!gridRect.contains(localPosition)) return null;
    final cellSize = gridRect.width / n;
    final col = ((localPosition.dx - gridRect.left) / cellSize).floor().clamp(
      0,
      n - 1,
    );
    final row = ((localPosition.dy - gridRect.top) / cellSize).floor().clamp(
      0,
      n - 1,
    );
    return (row: row, col: col);
  }

  @override
  Widget build(BuildContext context) {
    final n = widget.mapData.documentCount;
    final activeCell =
        _hoveredCell ??
        (widget.highlightedDocIndex != null && widget.highlightedDocIndex! < n
            ? (
                row: widget.highlightedDocIndex!,
                col: widget.highlightedDocIndex!,
              )
            : null);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        // Top hover readout & scientific colormap scale bar.
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
          decoration: BoxDecoration(
            color: AppColors.surfaceInput,
            borderRadius: BorderRadius.circular(8),
            border: Border.all(color: AppColors.border),
          ),
          child: Row(
            children: <Widget>[
              Expanded(
                child: activeCell == null
                    ? Text(
                        'Hover any cell to inspect pairwise cosine similarity ($n×$n)',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: AppTextStyles.mono(
                          fontSize: 10.5,
                          color: AppColors.textSecondary,
                        ),
                      )
                    : Text.rich(
                        TextSpan(
                          children: <InlineSpan>[
                            TextSpan(
                              text:
                                  '${_shortDocName(widget.mapData.documents[activeCell.row].title)} × '
                                  '${_shortDocName(widget.mapData.documents[activeCell.col].title)}  ',
                              style: const TextStyle(
                                fontSize: 11,
                                color: AppColors.textSecondary,
                              ),
                            ),
                            TextSpan(
                              text:
                                  'cos = ${widget.mapData.similarityAt(activeCell.row, activeCell.col).toStringAsFixed(3)}',
                              style: AppTextStyles.mono(
                                fontSize: 11,
                                fontWeight: FontWeight.w700,
                                color: AppColors.emerald,
                              ),
                            ),
                          ],
                        ),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
              ),
              const SizedBox(width: 10),
              const _ColorbarScale(),
            ],
          ),
        ),
        const SizedBox(height: 8),
        // Heatmap canvas.
        Expanded(
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final size = Size(constraints.maxWidth, constraints.maxHeight);
              return MouseRegion(
                onHover: (PointerEvent event) {
                  final cell = _hitTestCell(event.localPosition, size);
                  if (cell != _hoveredCell) {
                    setState(() => _hoveredCell = cell);
                  }
                },
                onExit: (_) {
                  if (_hoveredCell != null) {
                    setState(() => _hoveredCell = null);
                  }
                },
                child: GestureDetector(
                  onTapDown: (TapDownDetails details) {
                    final cell = _hitTestCell(details.localPosition, size);
                    if (cell != null) {
                      setState(() => _hoveredCell = cell);
                    }
                  },
                  child: CustomPaint(
                    key: const ValueKey<String>('cosine-matrix-canvas'),
                    size: size,
                    painter: _CosineMatrixPainter(
                      mapData: widget.mapData,
                      hoveredCell: activeCell,
                    ),
                  ),
                ),
              );
            },
          ),
        ),
        const SizedBox(height: 8),
        // Bottom footer matching the PCA map tab.
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
          decoration: BoxDecoration(
            color: AppColors.surfaceInput,
            borderRadius: BorderRadius.circular(8),
            border: Border.all(color: AppColors.border),
          ),
          child: Wrap(
            spacing: 12,
            runSpacing: 4,
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: <Widget>[
              Text(
                'Block-diagonal clusters reflect shared semantic domains',
                style: TextStyle(
                  color: AppColors.textSecondary.withValues(alpha: 0.9),
                  fontSize: 10.5,
                ),
              ),
              Text(
                'Computed live via ndarray: matmul(E, E.transposed) ($n×$n)',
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

  static String _shortDocName(String title) {
    if (title.length <= 22) return title;
    return '${title.substring(0, 21).trimRight()}…';
  }
}

final class _ColorbarScale extends StatelessWidget {
  const _ColorbarScale();

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Text(
          '0.0',
          style: AppTextStyles.mono(
            fontSize: 9.5,
            color: AppColors.textTertiary,
          ),
        ),
        const SizedBox(width: 5),
        Container(
          width: 68,
          height: 8,
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(999),
            border: Border.all(color: AppColors.border, width: 0.6),
            gradient: const LinearGradient(
              colors: <Color>[
                Color(0xFF0B1326),
                Color(0xFF15294A),
                Color(0xFF13506B),
                Color(0xFF0D9488),
                Color(0xFF34D399),
                Color(0xFFA7F3D0),
              ],
            ),
          ),
        ),
        const SizedBox(width: 5),
        Text(
          '1.0',
          style: AppTextStyles.mono(fontSize: 9.5, color: AppColors.emerald),
        ),
      ],
    );
  }
}

final class _CosineMatrixPainter extends CustomPainter {
  final EmbeddingMapData mapData;
  final ({int row, int col})? hoveredCell;

  const _CosineMatrixPainter({
    required this.mapData,
    required this.hoveredCell,
  });

  static Rect computeGridRect(Size size) {
    const labelMarginLeft = 104.0;
    const categoryBarGap = 14.0;
    const padTop = 26.0;
    const padRight = 14.0;
    const padBottom = 14.0;

    final availW = math.max(
      40.0,
      size.width - labelMarginLeft - categoryBarGap - padRight,
    );
    final availH = math.max(
      40.0,
      size.height - padTop - categoryBarGap - padBottom,
    );
    final side = math.min(availW, availH);

    final left =
        labelMarginLeft + categoryBarGap + math.max(0.0, (availW - side) * 0.5);
    final top = padTop + categoryBarGap + math.max(0.0, (availH - side) * 0.5);

    return Rect.fromLTWH(left, top, side, side);
  }

  @override
  void paint(Canvas canvas, Size size) {
    final n = mapData.documentCount;
    if (n <= 0 || size.width < 80 || size.height < 80) return;

    final gridRect = computeGridRect(size);
    final cellSize = gridRect.width / n;
    final gap = cellSize > 14 ? 1.2 : 0.6;

    // Draw background well.
    canvas.drawRRect(
      RRect.fromRectAndRadius(gridRect.inflate(2), const Radius.circular(6)),
      Paint()..color = AppColors.surfaceInput,
    );

    // Draw N x N similarity cells.
    for (var row = 0; row < n; row++) {
      for (var col = 0; col < n; col++) {
        final sim = mapData.similarityAt(row, col);
        final rect = Rect.fromLTWH(
          gridRect.left + col * cellSize + gap * 0.5,
          gridRect.top + row * cellSize + gap * 0.5,
          math.max(1.0, cellSize - gap),
          math.max(1.0, cellSize - gap),
        );
        canvas.drawRRect(
          RRect.fromRectAndRadius(rect, const Radius.circular(2)),
          Paint()..color = AppColors.heatmapColor(sim),
        );
      }
    }

    // Draw category color marker strips along left & top edges + concise row labels.
    const bandThickness = 5.0;
    const bandOffset = 9.0;
    for (var i = 0; i < n; i++) {
      final doc = mapData.documents[i];
      final color = AppColors.categoryColor(doc.category);
      final cellStartX = gridRect.left + i * cellSize;
      final cellStartY = gridRect.top + i * cellSize;

      // Left category marker.
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTWH(
            gridRect.left - bandOffset,
            cellStartY + 1,
            bandThickness,
            math.max(2.0, cellSize - 2),
          ),
          const Radius.circular(2),
        ),
        Paint()..color = color,
      );

      // Top category marker.
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTWH(
            cellStartX + 1,
            gridRect.top - bandOffset,
            math.max(2.0, cellSize - 2),
            bandThickness,
          ),
          const Radius.circular(2),
        ),
        Paint()..color = color,
      );

      // Left concise row label.
      if (cellSize >= 12) {
        final isHoveredRow = hoveredCell?.row == i;
        final labelText = _compactRowLabel(doc.title);
        final painter = TextPainter(
          text: TextSpan(
            text: labelText,
            style: TextStyle(
              fontSize: math.min(10.0, cellSize * 0.55).clamp(7.5, 10.0),
              fontWeight: isHoveredRow ? FontWeight.w700 : FontWeight.w500,
              color: isHoveredRow
                  ? AppColors.textPrimary
                  : AppColors.textSecondary,
            ),
          ),
          textDirection: TextDirection.ltr,
          maxLines: 1,
          ellipsis: '…',
        )..layout(maxWidth: gridRect.left - bandOffset - 10);

        painter.paint(
          canvas,
          Offset(
            gridRect.left - bandOffset - 6 - painter.width,
            cellStartY + (cellSize - painter.height) * 0.5,
          ),
        );
      }

      // Column index marker along the top.
      if (cellSize >= 15) {
        final isHoveredCol = hoveredCell?.col == i;
        final colPainter = TextPainter(
          text: TextSpan(
            text: '${i + 1}',
            style: AppTextStyles.mono(
              fontSize: 9,
              fontWeight: isHoveredCol ? FontWeight.w700 : FontWeight.w500,
              color: isHoveredCol ? AppColors.primary : AppColors.textTertiary,
            ),
          ),
          textDirection: TextDirection.ltr,
        )..layout();
        colPainter.paint(
          canvas,
          Offset(
            cellStartX + (cellSize - colPainter.width) * 0.5,
            gridRect.top - bandOffset - colPainter.height - 3,
          ),
        );
      }
    }

    // Highlight hovered cell + crosshair outline.
    final hovered = hoveredCell;
    if (hovered != null && hovered.row < n && hovered.col < n) {
      final cellRect = Rect.fromLTWH(
        gridRect.left + hovered.col * cellSize,
        gridRect.top + hovered.row * cellSize,
        cellSize,
        cellSize,
      );
      canvas.drawRRect(
        RRect.fromRectAndRadius(cellRect, const Radius.circular(2.5)),
        Paint()
          ..color = AppColors.textPrimary
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.6,
      );
    }

    // Outer subtle border.
    canvas.drawRRect(
      RRect.fromRectAndRadius(gridRect.inflate(2), const Radius.circular(6)),
      Paint()
        ..color = AppColors.border
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.0,
    );
  }

  static String _compactRowLabel(String title) {
    final words = title.split(' ');
    if (words.length <= 2) return title;
    final candidate = '${words[0]} ${words[1]}';
    return candidate.length <= 15
        ? candidate
        : '${candidate.substring(0, 14)}…';
  }

  @override
  bool shouldRepaint(covariant _CosineMatrixPainter oldDelegate) =>
      oldDelegate.mapData != mapData || oldDelegate.hoveredCell != hoveredCell;
}
