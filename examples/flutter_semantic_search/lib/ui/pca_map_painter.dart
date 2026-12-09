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

/// Coordinate mapping from 2D PCA space `(PC1, PC2)` to canvas pixels.
final class PcaViewportTransform {
  /// Inner plot area in canvas coordinates.
  final Rect plotRect;

  /// Minimum X coordinate in PCA space.
  final double minX;

  /// Maximum X coordinate in PCA space.
  final double maxX;

  /// Minimum Y coordinate in PCA space.
  final double minY;

  /// Maximum Y coordinate in PCA space.
  final double maxY;

  const PcaViewportTransform._({
    required this.plotRect,
    required this.minX,
    required this.maxX,
    required this.minY,
    required this.maxY,
  });

  /// Computes a padded viewport covering all [docPoints] and optional
  /// [queryPoint] inside [canvasSize].
  factory PcaViewportTransform.fit({
    required Size canvasSize,
    required List<Point2D> docPoints,
    Point2D? queryPoint,
  }) {
    const padLeft = 46.0;
    const padRight = 24.0;
    const padTop = 28.0;
    const padBottom = 34.0;

    final plotRect = Rect.fromLTWH(
      padLeft,
      padTop,
      math.max(10.0, canvasSize.width - padLeft - padRight),
      math.max(10.0, canvasSize.height - padTop - padBottom),
    );

    if (docPoints.isEmpty) {
      return PcaViewportTransform._(
        plotRect: plotRect,
        minX: -1,
        maxX: 1,
        minY: -1,
        maxY: 1,
      );
    }

    var minX = docPoints.first.x;
    var maxX = docPoints.first.x;
    var minY = docPoints.first.y;
    var maxY = docPoints.first.y;

    for (final p in docPoints) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }

    if (queryPoint != null) {
      if (queryPoint.x < minX) minX = queryPoint.x;
      if (queryPoint.x > maxX) maxX = queryPoint.x;
      if (queryPoint.y < minY) minY = queryPoint.y;
      if (queryPoint.y > maxY) maxY = queryPoint.y;
    }

    final spanX = math.max(maxX - minX, 0.25);
    final spanY = math.max(maxY - minY, 0.25);

    // Generous breathing room so pill labels never crowd canvas edges.
    final marginX = spanX * 0.18;
    final marginY = spanY * 0.20;

    return PcaViewportTransform._(
      plotRect: plotRect,
      minX: minX - marginX,
      maxX: maxX + marginX,
      minY: minY - marginY,
      maxY: maxY + marginY,
    );
  }

  /// Projects a 2D PCA coordinate [point] into canvas pixel space.
  Offset toCanvas(Point2D point) {
    final nx = (point.x - minX) / (maxX - minX);
    final ny = (point.y - minY) / (maxY - minY);
    final dx = plotRect.left + nx * plotRect.width;
    // Flip Y so positive PC2 points upward.
    final dy = plotRect.bottom - ny * plotRect.height;
    return Offset(dx, dy);
  }
}

/// CustomPainter rendering the interactive 2D LAPACK SVD embedding map,
/// subtle category cluster halos, glowing animated query star, curved
/// top-3 similarity rays, and collision-free pill labels.
final class PcaMapPainter extends CustomPainter {
  /// Snapshot of 2D PCA document coordinates and explained variance.
  final EmbeddingMapData mapData;

  /// Current ranked search results (used to draw top-3 vector rays and ranks).
  final List<SearchResult> results;

  /// Smoothly interpolated query position in PCA space.
  final Point2D? animatedQueryPoint;

  /// Arrival animation progress in `[0, 1]` for ripple and ray glow polish.
  final double arrivalProgress;

  /// Currently hovered or selected document index.
  final int? highlightedDocIndex;

  /// Creates the 2D PCA map painter.
  const PcaMapPainter({
    required this.mapData,
    required this.results,
    required this.animatedQueryPoint,
    required this.arrivalProgress,
    required this.highlightedDocIndex,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (size.width < 40 || size.height < 40) return;

    final transform = PcaViewportTransform.fit(
      canvasSize: size,
      docPoints: mapData.docPoints,
      queryPoint: animatedQueryPoint ?? mapData.queryPoint,
    );
    final plotRect = transform.plotRect;

    // 1. Subtle radial ambient canvas backdrop inside plot area.
    final bgPaint = Paint()
      ..shader = RadialGradient(
        center: Alignment.center,
        radius: 0.9,
        colors: <Color>[
          const Color(0xFF14213B).withValues(alpha: 0.45),
          AppColors.surfaceInput.withValues(alpha: 0.90),
        ],
      ).createShader(plotRect);
    canvas.drawRRect(
      RRect.fromRectAndRadius(plotRect, const Radius.circular(8)),
      bgPaint,
    );

    // 2. Scientific coordinate grid & origin crosshairs.
    _drawCoordinateGrid(canvas, transform);

    // 3. Soft category cluster halos so the 4 semantic domains pop at a glance.
    _drawClusterHalos(canvas, transform);

    // Build rank lookup for Top-3 matches.
    final top3Results = results.take(3).toList(growable: false);
    final rankByDocIndex = <int, SearchResult>{
      for (final hit in top3Results) hit.docIndex: hit,
    };

    // 4. Curved dashed glowing vector rays from query star to Top-3 hits.
    final placedRects = <Rect>[];
    final queryOffset = animatedQueryPoint != null
        ? transform.toCanvas(animatedQueryPoint!)
        : null;
    if (queryOffset != null && top3Results.isNotEmpty) {
      _drawQueryRays(canvas, transform, queryOffset, top3Results, placedRects);
    }

    // 5. Document nodes.
    final nodePositions = <Offset>[
      for (final p in mapData.docPoints) transform.toCanvas(p),
    ];
    for (var i = 0; i < mapData.documents.length; i++) {
      final doc = mapData.documents[i];
      final pos = nodePositions[i];
      final hit = rankByDocIndex[i];
      final isHighlighted = highlightedDocIndex == i;
      _drawDocumentNode(
        canvas,
        pos: pos,
        category: doc.category,
        rank: hit?.rank,
        isHighlighted: isHighlighted,
        isUserAdded: doc.isUserAdded,
      );
    }

    // 6. Glowing animated query star (`★ Query`).
    if (queryOffset != null) {
      final starBadgeRect = _drawQueryStar(canvas, queryOffset, plotRect);
      placedRects.add(starBadgeRect.inflate(3));
      placedRects.add(Rect.fromCircle(center: queryOffset, radius: 16));
    }

    // Reserve small circles around all nodes so labels prefer open space.
    for (final pos in nodePositions) {
      placedRects.add(Rect.fromCircle(center: pos, radius: 9));
    }

    // 7. Non-overlapping pill labels for highlighted doc + Top-3 hits.
    final labeledDocIndices = <int>[];
    if (highlightedDocIndex != null &&
        highlightedDocIndex! >= 0 &&
        highlightedDocIndex! < mapData.documents.length) {
      labeledDocIndices.add(highlightedDocIndex!);
    }
    for (final hit in top3Results) {
      if (!labeledDocIndices.contains(hit.docIndex)) {
        labeledDocIndices.add(hit.docIndex);
      }
    }

    for (final docIndex in labeledDocIndices) {
      if (docIndex < 0 ||
          docIndex >= mapData.documents.length ||
          docIndex >= nodePositions.length) {
        continue;
      }
      final doc = mapData.documents[docIndex];
      final pos = nodePositions[docIndex];
      final hit = rankByDocIndex[docIndex];
      final labelRect = _drawPillLabel(
        canvas,
        anchor: pos,
        bounds: plotRect,
        placedRects: placedRects,
        rank: hit?.rank,
        title: _compactTitle(doc.title, maxChars: 21),
        accent: AppColors.categoryColor(doc.category),
        emphasized: highlightedDocIndex == docIndex || hit?.rank == 1,
      );
      if (labelRect != null) {
        placedRects.add(labelRect.inflate(4));
      }
    }

    // 8. Subtle muted labels for a few non-top-3 nodes when space permits
    //    (especially helpful before a query is run, or to anchor other clusters).
    for (var i = 0; i < mapData.documents.length; i++) {
      if (labeledDocIndices.contains(i)) continue;
      final doc = mapData.documents[i];
      final pos = nodePositions[i];
      final subtleRect = _drawSubtleHintLabel(
        canvas,
        anchor: pos,
        bounds: plotRect,
        placedRects: placedRects,
        text: _compactTitle(doc.title, maxChars: 18),
        accent: AppColors.categoryColor(doc.category),
      );
      if (subtleRect != null) {
        placedRects.add(subtleRect.inflate(3));
      }
    }

    // 9. Plot border & PC1 / PC2 explained variance axis labels.
    final framePaint = Paint()
      ..color = AppColors.border
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.0;
    canvas.drawRRect(
      RRect.fromRectAndRadius(plotRect, const Radius.circular(8)),
      framePaint,
    );
    _drawAxisLabels(canvas, size, plotRect);
  }

  void _drawCoordinateGrid(Canvas canvas, PcaViewportTransform transform) {
    final rect = transform.plotRect;
    final gridPaint = Paint()
      ..color = AppColors.gridLine.withValues(alpha: 0.75)
      ..strokeWidth = 0.8;

    const divisions = 4;
    for (var i = 1; i < divisions; i++) {
      final t = i / divisions;
      final x = rect.left + rect.width * t;
      final y = rect.top + rect.height * t;
      canvas.drawLine(Offset(x, rect.top), Offset(x, rect.bottom), gridPaint);
      canvas.drawLine(Offset(rect.left, y), Offset(rect.right, y), gridPaint);
    }

    // Origin crosshairs (PC1 = 0, PC2 = 0) if inside viewport.
    final origin = transform.toCanvas(const Point2D(0, 0));
    final originPaint = Paint()
      ..color = AppColors.border.withValues(alpha: 0.9)
      ..strokeWidth = 1.0;
    if (origin.dx > rect.left + 8 && origin.dx < rect.right - 8) {
      _drawDashedLine(
        canvas,
        Offset(origin.dx, rect.top),
        Offset(origin.dx, rect.bottom),
        originPaint,
        dash: 4,
        gap: 4,
      );
    }
    if (origin.dy > rect.top + 8 && origin.dy < rect.bottom - 8) {
      _drawDashedLine(
        canvas,
        Offset(rect.left, origin.dy),
        Offset(rect.right, origin.dy),
        originPaint,
        dash: 4,
        gap: 4,
      );
    }
  }

  void _drawClusterHalos(Canvas canvas, PcaViewportTransform transform) {
    for (final category in DocumentCategory.values) {
      final offsets = <Offset>[];
      for (var i = 0; i < mapData.documents.length; i++) {
        if (mapData.documents[i].category == category) {
          offsets.add(transform.toCanvas(mapData.docPoints[i]));
        }
      }
      if (offsets.isEmpty) continue;

      var cx = 0.0;
      var cy = 0.0;
      for (final o in offsets) {
        cx += o.dx;
        cy += o.dy;
      }
      final center = Offset(cx / offsets.length, cy / offsets.length);

      var maxDist = 28.0;
      for (final o in offsets) {
        final d = (o - center).distance;
        if (d > maxDist) maxDist = d;
      }
      final radius = (maxDist + 28.0).clamp(38.0, 120.0);
      final accent = AppColors.categoryColor(category);

      final haloPaint = Paint()
        ..shader = RadialGradient(
          colors: <Color>[
            accent.withValues(alpha: 0.10),
            accent.withValues(alpha: 0.03),
            accent.withValues(alpha: 0.0),
          ],
          stops: const <double>[0.0, 0.55, 1.0],
        ).createShader(Rect.fromCircle(center: center, radius: radius));

      canvas.save();
      canvas.clipRRect(
        RRect.fromRectAndRadius(transform.plotRect, const Radius.circular(8)),
      );
      canvas.drawCircle(center, radius, haloPaint);
      canvas.restore();
    }
  }

  void _drawQueryRays(
    Canvas canvas,
    PcaViewportTransform transform,
    Offset queryOffset,
    List<SearchResult> top3Results,
    List<Rect> placedRects,
  ) {
    final plotRect = transform.plotRect;
    for (var i = top3Results.length - 1; i >= 0; i--) {
      final hit = top3Results[i];
      if (hit.docIndex < 0 || hit.docIndex >= mapData.docPoints.length) {
        continue;
      }
      final target = transform.toCanvas(mapData.docPoints[hit.docIndex]);
      final isTop1 = hit.rank == 1;
      final rayColor = isTop1
          ? AppColors.emerald
          : AppColors.primary.withValues(alpha: hit.rank == 2 ? 0.78 : 0.52);

      // Gentle perpendicular curve so closely aligned rays remain distinct.
      final delta = target - queryOffset;
      final dist = delta.distance;
      if (dist < 4) continue;

      final mid = Offset(
        (queryOffset.dx + target.dx) * 0.5,
        (queryOffset.dy + target.dy) * 0.5,
      );
      final normal = Offset(-delta.dy / dist, delta.dx / dist);
      final bendDirection = i.isEven ? 1.0 : -1.0;
      final bend = math.min(26.0, dist * 0.16) * bendDirection;
      final control = mid + normal * bend;

      final path = Path()
        ..moveTo(queryOffset.dx, queryOffset.dy)
        ..quadraticBezierTo(control.dx, control.dy, target.dx, target.dy);

      // Outer soft glow.
      final glowPaint = Paint()
        ..color = rayColor.withValues(alpha: isTop1 ? 0.25 : 0.12)
        ..style = PaintingStyle.stroke
        ..strokeWidth = isTop1 ? 6.5 : 4.0
        ..strokeCap = StrokeCap.round;
      canvas.drawPath(path, glowPaint);

      // Core dashed or solid vector ray.
      final strokePaint = Paint()
        ..color = rayColor
        ..style = PaintingStyle.stroke
        ..strokeWidth = isTop1 ? 2.1 : 1.4
        ..strokeCap = StrokeCap.round;

      if (isTop1) {
        canvas.drawPath(path, strokePaint);
      } else {
        _drawDashedPath(canvas, path, strokePaint, dash: 6, gap: 4.5);
      }

      // Draw similarity score pill at the curve midpoint if long enough.
      if (dist > 44) {
        final curveMid = Offset(
          0.25 * queryOffset.dx + 0.5 * control.dx + 0.25 * target.dx,
          0.25 * queryOffset.dy + 0.5 * control.dy + 0.25 * target.dy,
        );
        final badgeRect = _drawRayScoreBadge(
          canvas,
          center: curveMid,
          bounds: plotRect,
          score: hit.score,
          accent: rayColor,
          isTop1: isTop1,
        );
        placedRects.add(badgeRect.inflate(2));
      }
    }
  }

  Rect _drawRayScoreBadge(
    Canvas canvas, {
    required Offset center,
    required Rect bounds,
    required double score,
    required Color accent,
    required bool isTop1,
  }) {
    final textPainter = TextPainter(
      text: TextSpan(
        text: score.toStringAsFixed(2),
        style: AppTextStyles.mono(
          fontSize: isTop1 ? 10.5 : 9.5,
          fontWeight: FontWeight.w700,
          color: isTop1 ? AppColors.emerald : AppColors.primary,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();

    final w = textPainter.width + 10;
    final h = textPainter.height + 4;
    final left = (center.dx - w / 2).clamp(
      bounds.left + 4.0,
      bounds.right - w - 4.0,
    );
    final top = (center.dy - h / 2).clamp(
      bounds.top + 4.0,
      bounds.bottom - h - 4.0,
    );
    final pillRect = Rect.fromLTWH(left, top, w, h);

    canvas.drawRRect(
      RRect.fromRectAndRadius(pillRect, const Radius.circular(999)),
      Paint()..color = AppColors.background.withValues(alpha: 0.92),
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(pillRect, const Radius.circular(999)),
      Paint()
        ..color = accent.withValues(alpha: 0.7)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.0,
    );
    textPainter.paint(canvas, Offset(left + 5, top + 2));
    return pillRect;
  }

  void _drawDocumentNode(
    Canvas canvas, {
    required Offset pos,
    required DocumentCategory category,
    required int? rank,
    required bool isHighlighted,
    required bool isUserAdded,
  }) {
    final accent = AppColors.categoryColor(category);
    final isTop1 = rank == 1;
    final isTop3 = rank != null && rank <= 3;

    final radius = isHighlighted
        ? 8.5
        : isTop1
        ? 8.0
        : isTop3
        ? 6.8
        : 5.2;

    if (isHighlighted || isTop3) {
      final glowRadius = radius + (isHighlighted || isTop1 ? 9.0 : 5.5);
      canvas.drawCircle(
        pos,
        glowRadius,
        Paint()
          ..shader = RadialGradient(
            colors: <Color>[
              (isTop1 ? AppColors.emerald : accent).withValues(alpha: 0.42),
              (isTop1 ? AppColors.emerald : accent).withValues(alpha: 0.0),
            ],
          ).createShader(Rect.fromCircle(center: pos, radius: glowRadius)),
      );
    }

    // Crisp outer ring for top hits / highlighted / user-added docs.
    if (isTop1 || isHighlighted) {
      canvas.drawCircle(
        pos,
        radius + 2.6,
        Paint()
          ..color = isHighlighted ? AppColors.textPrimary : AppColors.emerald
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.6,
      );
    } else if (isUserAdded) {
      canvas.drawCircle(
        pos,
        radius + 2.4,
        Paint()
          ..color = AppColors.primary
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.3,
      );
    }

    // Main node fill with subtle dark outline.
    canvas.drawCircle(
      pos,
      radius,
      Paint()
        ..color = isTop3 || isHighlighted
            ? accent
            : accent.withValues(alpha: 0.85),
    );
    canvas.drawCircle(
      pos,
      radius,
      Paint()
        ..color = AppColors.background
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.4,
    );

    // Bright center specular dot for top hits.
    if (isTop3 || isHighlighted) {
      canvas.drawCircle(
        pos,
        2.1,
        Paint()..color = AppColors.textPrimary.withValues(alpha: 0.9),
      );
    }
  }

  Rect _drawQueryStar(Canvas canvas, Offset center, Rect plotRect) {
    // Bounded arrival ripple ring (fades cleanly as arrivalProgress -> 1.0).
    if (arrivalProgress < 0.99) {
      final rippleRadius = 12.0 + arrivalProgress * 22.0;
      final rippleAlpha = (1.0 - arrivalProgress) * 0.55;
      canvas.drawCircle(
        center,
        rippleRadius,
        Paint()
          ..color = AppColors.primary.withValues(alpha: rippleAlpha)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.8,
      );
    }

    // Multi-layer radiant cyan halo.
    canvas.drawCircle(
      center,
      20,
      Paint()
        ..shader = RadialGradient(
          colors: <Color>[
            AppColors.primary.withValues(alpha: 0.45),
            AppColors.teal.withValues(alpha: 0.14),
            AppColors.primary.withValues(alpha: 0.0),
          ],
        ).createShader(Rect.fromCircle(center: center, radius: 20)),
    );

    // Crisp 5-point star shape.
    final starPath = _buildStarPath(
      center,
      outerRadius: 10.5,
      innerRadius: 4.8,
      points: 5,
    );
    canvas.drawPath(starPath, Paint()..color = AppColors.primary);
    canvas.drawPath(
      starPath,
      Paint()
        ..color = Colors.white
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.2,
    );
    canvas.drawCircle(center, 2.3, Paint()..color = Colors.white);

    // "★ Query" badge above or below the star (clamped inside plot).
    final textPainter = TextPainter(
      text: TextSpan(
        text: '★ Query',
        style: AppTextStyles.mono(
          fontSize: 10.5,
          fontWeight: FontWeight.w700,
          color: AppColors.background,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();

    final badgeW = textPainter.width + 12;
    final badgeH = textPainter.height + 5;
    final preferredTop = center.dy - 14 - badgeH;
    final top = preferredTop >= plotRect.top + 4
        ? preferredTop
        : math.min(plotRect.bottom - badgeH - 4, center.dy + 14);
    final left = (center.dx - badgeW / 2).clamp(
      plotRect.left + 6,
      plotRect.right - badgeW - 6,
    );
    final badgeRect = Rect.fromLTWH(left, top, badgeW, badgeH);

    canvas.drawRRect(
      RRect.fromRectAndRadius(badgeRect, const Radius.circular(999)),
      Paint()
        ..shader = const LinearGradient(
          colors: <Color>[AppColors.primary, AppColors.teal],
        ).createShader(badgeRect),
    );
    textPainter.paint(canvas, Offset(left + 6, top + 2.5));
    return badgeRect;
  }

  Rect? _drawPillLabel(
    Canvas canvas, {
    required Offset anchor,
    required Rect bounds,
    required List<Rect> placedRects,
    required int? rank,
    required String title,
    required Color accent,
    required bool emphasized,
  }) {
    final prefix = rank != null ? '#$rank ' : '';
    final textPainter = TextPainter(
      text: TextSpan(
        children: <InlineSpan>[
          if (prefix.isNotEmpty)
            TextSpan(
              text: prefix,
              style: AppTextStyles.mono(
                fontSize: 10.5,
                fontWeight: FontWeight.w700,
                color: rank == 1 ? AppColors.emerald : accent,
              ),
            ),
          TextSpan(
            text: title,
            style: TextStyle(
              fontSize: 10.5,
              fontWeight: emphasized ? FontWeight.w700 : FontWeight.w600,
              color: AppColors.textPrimary,
            ),
          ),
        ],
      ),
      textDirection: TextDirection.ltr,
      maxLines: 1,
    )..layout();

    final w = textPainter.width + 14;
    final h = textPainter.height + 7;
    final rect = _placeNonOverlappingRect(
      anchor: anchor,
      size: Size(w, h),
      bounds: bounds,
      placedRects: placedRects,
      allowOverlapFallback: true,
    );
    if (rect == null) return null;

    // Tiny leader line if nudged away from anchor.
    final center = rect.center;
    if ((center - anchor).distance > 22) {
      canvas.drawLine(
        anchor,
        Offset(
          center.dx.clamp(rect.left, rect.right),
          center.dy.clamp(rect.top, rect.bottom),
        ),
        Paint()
          ..color = accent.withValues(alpha: 0.45)
          ..strokeWidth = 0.9,
      );
    }

    final rrect = RRect.fromRectAndRadius(rect, const Radius.circular(6));
    canvas.drawRRect(
      rrect,
      Paint()..color = const Color(0xFF0A1020).withValues(alpha: 0.92),
    );
    canvas.drawRRect(
      rrect,
      Paint()
        ..color = (rank == 1 ? AppColors.emerald : accent).withValues(
          alpha: emphasized ? 0.85 : 0.55,
        )
        ..style = PaintingStyle.stroke
        ..strokeWidth = emphasized ? 1.2 : 0.9,
    );
    textPainter.paint(canvas, Offset(rect.left + 7, rect.top + 3.5));
    return rect;
  }

  Rect? _drawSubtleHintLabel(
    Canvas canvas, {
    required Offset anchor,
    required Rect bounds,
    required List<Rect> placedRects,
    required String text,
    required Color accent,
  }) {
    final textPainter = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          fontSize: 9.5,
          fontWeight: FontWeight.w500,
          color: AppColors.textSecondary.withValues(alpha: 0.72),
        ),
      ),
      textDirection: TextDirection.ltr,
      maxLines: 1,
    )..layout();

    final w = textPainter.width + 6;
    final h = textPainter.height + 2;
    final rect = _placeNonOverlappingRect(
      anchor: anchor,
      size: Size(w, h),
      bounds: bounds,
      placedRects: placedRects,
      allowOverlapFallback: false,
    );
    if (rect == null) return null;

    textPainter.paint(canvas, Offset(rect.left + 3, rect.top + 1));
    return rect;
  }

  Rect? _placeNonOverlappingRect({
    required Offset anchor,
    required Size size,
    required Rect bounds,
    required List<Rect> placedRects,
    required bool allowOverlapFallback,
  }) {
    final rings = allowOverlapFallback
        ? const <double>[12.0, 26.0, 44.0, 64.0]
        : const <double>[11.0];

    Rect? bestFallback;
    var bestOverlapArea = double.infinity;

    for (final gap in rings) {
      final candidates = <Offset>[
        Offset(anchor.dx + gap, anchor.dy - size.height / 2), // Right
        Offset(
          anchor.dx - size.width - gap,
          anchor.dy - size.height / 2,
        ), // Left
        Offset(
          anchor.dx - size.width / 2,
          anchor.dy - size.height - gap,
        ), // Top
        Offset(anchor.dx - size.width / 2, anchor.dy + gap), // Bottom
        Offset(anchor.dx + gap, anchor.dy - size.height - gap * 0.75), // TR
        Offset(
          anchor.dx - size.width - gap,
          anchor.dy - size.height - gap * 0.75,
        ), // TL
        Offset(anchor.dx + gap, anchor.dy + gap * 0.75), // BR
        Offset(anchor.dx - size.width - gap, anchor.dy + gap * 0.75), // BL
      ];

      for (final origin in candidates) {
        final clampedLeft = origin.dx
            .clamp(
              bounds.left + 6.0,
              math.max(bounds.left + 6.0, bounds.right - size.width - 6.0),
            )
            .toDouble();
        final clampedTop = origin.dy
            .clamp(
              bounds.top + 6.0,
              math.max(bounds.top + 6.0, bounds.bottom - size.height - 6.0),
            )
            .toDouble();
        final rect = Rect.fromLTWH(
          clampedLeft,
          clampedTop,
          size.width,
          size.height,
        );

        var overlapArea = 0.0;
        for (final existing in placedRects) {
          final intersection = rect.intersect(existing);
          if (!intersection.isEmpty) {
            overlapArea += intersection.width * intersection.height;
          }
        }
        if (overlapArea == 0.0) {
          return rect;
        }
        if (overlapArea < bestOverlapArea) {
          bestOverlapArea = overlapArea;
          bestFallback = rect;
        }
      }
    }

    return allowOverlapFallback ? bestFallback : null;
  }

  void _drawAxisLabels(Canvas canvas, Size size, Rect plotRect) {
    final pc1Pct = (mapData.pc1VarianceRatio * 100).toStringAsFixed(1);
    final pc2Pct = (mapData.pc2VarianceRatio * 100).toStringAsFixed(1);

    // X-axis label: PC1 explained variance.
    final pc1Painter = TextPainter(
      text: TextSpan(
        text: 'PC1  ($pc1Pct% variance) →',
        style: AppTextStyles.mono(
          fontSize: 10.5,
          fontWeight: FontWeight.w600,
          color: AppColors.textSecondary,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    pc1Painter.paint(
      canvas,
      Offset(plotRect.right - pc1Painter.width - 4, plotRect.bottom + 8),
    );

    // Top-left subtle caption for total 2D variance captured.
    final totalPct =
        ((mapData.pc1VarianceRatio + mapData.pc2VarianceRatio) * 100)
            .clamp(0.0, 100.0)
            .toStringAsFixed(1);
    final summaryPainter = TextPainter(
      text: TextSpan(
        text: 'LAPACK SVD · 2D captures $totalPct% var',
        style: AppTextStyles.mono(fontSize: 10, color: AppColors.textTertiary),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    summaryPainter.paint(canvas, Offset(plotRect.left + 4, 7));

    // Y-axis rotated label: PC2 explained variance.
    final pc2Painter = TextPainter(
      text: TextSpan(
        text: 'PC2  ($pc2Pct% variance) →',
        style: AppTextStyles.mono(
          fontSize: 10.5,
          fontWeight: FontWeight.w600,
          color: AppColors.textSecondary,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    canvas.save();
    canvas.translate(14, plotRect.top + pc2Painter.width + 6);
    canvas.rotate(-math.pi / 2);
    pc2Painter.paint(canvas, Offset.zero);
    canvas.restore();
  }

  static Path _buildStarPath(
    Offset center, {
    required double outerRadius,
    required double innerRadius,
    required int points,
  }) {
    final path = Path();
    final step = math.pi / points;
    for (var i = 0; i < points * 2; i++) {
      final radius = i.isEven ? outerRadius : innerRadius;
      final angle = -math.pi / 2 + i * step;
      final x = center.dx + math.cos(angle) * radius;
      final y = center.dy + math.sin(angle) * radius;
      if (i == 0) {
        path.moveTo(x, y);
      } else {
        path.lineTo(x, y);
      }
    }
    path.close();
    return path;
  }

  static void _drawDashedLine(
    Canvas canvas,
    Offset start,
    Offset end,
    Paint paint, {
    required double dash,
    required double gap,
  }) {
    final delta = end - start;
    final length = delta.distance;
    if (length <= 0) return;
    final dir = delta / length;
    var cursor = 0.0;
    while (cursor < length) {
      final next = math.min(cursor + dash, length);
      canvas.drawLine(start + dir * cursor, start + dir * next, paint);
      cursor = next + gap;
    }
  }

  static void _drawDashedPath(
    Canvas canvas,
    Path path,
    Paint paint, {
    required double dash,
    required double gap,
  }) {
    for (final metric in path.computeMetrics()) {
      var distance = 0.0;
      while (distance < metric.length) {
        final next = math.min(distance + dash, metric.length);
        canvas.drawPath(metric.extractPath(distance, next), paint);
        distance = next + gap;
      }
    }
  }

  static String _compactTitle(String title, {required int maxChars}) {
    if (title.length <= maxChars) return title;
    final cut = title.substring(0, maxChars - 1).trimRight();
    return '$cut…';
  }

  @override
  bool shouldRepaint(covariant PcaMapPainter oldDelegate) =>
      oldDelegate.mapData != mapData ||
      oldDelegate.results != results ||
      oldDelegate.animatedQueryPoint != animatedQueryPoint ||
      oldDelegate.arrivalProgress != arrivalProgress ||
      oldDelegate.highlightedDocIndex != highlightedDocIndex;
}
