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

/// Left workspace pane styled as a tactile archival field notebook displaying
/// cosine-ranked semantic matches with cross-highlighting to the dark
/// scientific 2D PCA map and cosine similarity heatmap.
final class ResultsPane extends StatelessWidget {
  /// Ranked search results (empty before first query).
  final List<SearchResult> results;

  /// Full document list shown before any query is executed.
  final List<CorpusDocument> documents;

  /// Active query string, if any.
  final String activeQuery;

  /// Currently hovered or selected document index (`0..documents.length-1`).
  final int? highlightedDocIndex;

  /// Callback when a result card is hovered (`null` on exit).
  final ValueChanged<int?> onHoverDoc;

  /// Callback when a result card is tapped/selected.
  final ValueChanged<int> onSelectDoc;

  /// Creates the field-notebook ranked matches pane.
  const ResultsPane({
    super.key,
    required this.results,
    required this.documents,
    required this.activeQuery,
    required this.highlightedDocIndex,
    required this.onHoverDoc,
    required this.onSelectDoc,
  });

  static const double _spineWidth = 22.0;
  static const double _marginRuleX = 30.0;
  static const double _headerHeight = 44.0;

  @override
  Widget build(BuildContext context) {
    final hasSearch = results.isNotEmpty && activeQuery.trim().isNotEmpty;
    final itemCount = hasSearch ? results.length : documents.length;
    const notebookRadius = BorderRadius.horizontal(
      left: Radius.circular(5),
      right: Radius.circular(12),
    );

    return Container(
      decoration: BoxDecoration(
        color: NotebookColors.paper,
        borderRadius: notebookRadius,
        border: Border.all(color: NotebookColors.border),
        boxShadow: <BoxShadow>[
          BoxShadow(
            color: Colors.black.withValues(alpha: 0.36),
            blurRadius: 16,
            offset: const Offset(0, 5),
          ),
        ],
      ),
      child: ClipRRect(
        borderRadius: notebookRadius,
        child: CustomPaint(
          painter: const _NotebookPaperPainter(
            spineWidth: _spineWidth,
            marginRuleX: _marginRuleX,
            headerHeight: _headerHeight,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              // Notebook top header band.
              Container(
                height: _headerHeight,
                padding: const EdgeInsets.fromLTRB(38, 0, 14, 0),
                decoration: const BoxDecoration(
                  border: Border(
                    bottom: BorderSide(color: NotebookColors.border),
                  ),
                ),
                child: Row(
                  children: <Widget>[
                    Expanded(
                      child: Row(
                        children: <Widget>[
                          const Icon(
                            Icons.menu_book_rounded,
                            size: 16,
                            color: NotebookColors.inkPrimary,
                          ),
                          const SizedBox(width: 8),
                          Flexible(
                            child: Text(
                              hasSearch
                                  ? 'Ranked Semantic Matches'
                                  : 'Personal Notebook',
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: AppTextStyles.serif(
                                fontSize: 14.5,
                                fontWeight: FontWeight.w700,
                                color: NotebookColors.inkPrimary,
                                letterSpacing: -0.1,
                              ),
                            ),
                          ),
                          const SizedBox(width: 8),
                          Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 7,
                              vertical: 2,
                            ),
                            decoration: BoxDecoration(
                              color: NotebookColors.paperCard,
                              borderRadius: BorderRadius.circular(999),
                              border: Border.all(color: NotebookColors.border),
                            ),
                            child: Text(
                              '$itemCount docs',
                              style: AppTextStyles.mono(
                                fontSize: 10.5,
                                color: NotebookColors.inkSecondary,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                    if (hasSearch) ...<Widget>[
                      const SizedBox(width: 8),
                      Text(
                        'cosine',
                        style: AppTextStyles.mono(
                          fontSize: 10.5,
                          color: NotebookColors.inkMuted,
                        ),
                      ),
                    ],
                  ],
                ),
              ),
              // Scrollable archival note cards aligned inside the margin rule.
              Expanded(
                child: Theme(
                  data: Theme.of(context).copyWith(
                    scrollbarTheme: ScrollbarThemeData(
                      thumbColor: WidgetStateProperty.all(
                        NotebookColors.inkMuted.withValues(alpha: 0.45),
                      ),
                      thickness: WidgetStateProperty.all(5),
                      radius: const Radius.circular(4),
                    ),
                  ),
                  child: itemCount == 0
                      ? const Center(
                          child: Text(
                            'No notes in this notebook yet.',
                            style: TextStyle(
                              color: NotebookColors.inkSecondary,
                            ),
                          ),
                        )
                      : ListView.separated(
                          key: const ValueKey<String>('results-list'),
                          padding: const EdgeInsets.fromLTRB(36, 10, 12, 12),
                          itemCount: itemCount,
                          separatorBuilder: (BuildContext _, int _) =>
                              const SizedBox(height: 8),
                          itemBuilder: (BuildContext context, int index) {
                            if (hasSearch) {
                              final result = results[index];
                              return _MatchCard(
                                key: ValueKey<String>(
                                  'match-${result.document.id}',
                                ),
                                document: result.document,
                                docIndex: result.docIndex,
                                rank: result.rank,
                                score: result.score,
                                isHighlighted:
                                    highlightedDocIndex == result.docIndex,
                                onHoverChanged: (bool hovering) => onHoverDoc(
                                  hovering ? result.docIndex : null,
                                ),
                                onTap: () => onSelectDoc(result.docIndex),
                              );
                            }
                            final doc = documents[index];
                            return _MatchCard(
                              key: ValueKey<String>('corpus-${doc.id}'),
                              document: doc,
                              docIndex: index,
                              rank: null,
                              score: null,
                              isHighlighted: highlightedDocIndex == index,
                              onHoverChanged: (bool hovering) =>
                                  onHoverDoc(hovering ? index : null),
                              onTap: () => onSelectDoc(index),
                            );
                          },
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

/// Paints subtle archival paper ruling lines, left binding spine eyelets,
/// header tint, and classic vertical rose margin rule behind the notes list.
final class _NotebookPaperPainter extends CustomPainter {
  final double spineWidth;
  final double marginRuleX;
  final double headerHeight;

  const _NotebookPaperPainter({
    required this.spineWidth,
    required this.marginRuleX,
    required this.headerHeight,
  });

  @override
  void paint(Canvas canvas, Size size) {
    // 1. Header linen band across the right of the spine.
    canvas.drawRect(
      Rect.fromLTWH(
        spineWidth,
        0,
        (size.width - spineWidth).clamp(0.0, size.width),
        headerHeight,
      ),
      Paint()..color = NotebookColors.paperHeader,
    );

    // 2. Faint horizontal notebook ruling lines below the header.
    const ruleStep = 26.0;
    final rulePaint = Paint()
      ..color = NotebookColors.ruledLine.withValues(alpha: 0.78)
      ..strokeWidth = 0.8;
    for (var y = headerHeight + 22.0; y < size.height; y += ruleStep) {
      canvas.drawLine(Offset(spineWidth, y), Offset(size.width, y), rulePaint);
    }

    // 3. Classic vertical pale-rose margin line.
    canvas.drawLine(
      Offset(marginRuleX, 0),
      Offset(marginRuleX, size.height),
      Paint()
        ..color = NotebookColors.marginRule.withValues(alpha: 0.55)
        ..strokeWidth = 1.0,
    );

    // 4. Left binding spine strip + crease shadow.
    canvas.drawRect(
      Rect.fromLTWH(0, 0, spineWidth, size.height),
      Paint()..color = NotebookColors.paperSpine,
    );
    canvas.drawLine(
      Offset(spineWidth, 0),
      Offset(spineWidth, size.height),
      Paint()
        ..color = NotebookColors.border
        ..strokeWidth = 1.0,
    );

    // 5. Geometric punched binding eyelets + subtle double wire ticks.
    const holeSpacing = 38.0;
    const holeRadius = 3.1;
    final holeX = spineWidth * 0.55;
    final holeFill = Paint()..color = NotebookColors.punchHole;
    final holeRim = Paint()
      ..color = NotebookColors.inkMuted.withValues(alpha: 0.45)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 0.9;
    final wirePaint = Paint()
      ..color = const Color(0xFF94A3B8).withValues(alpha: 0.75)
      ..strokeWidth = 1.4
      ..strokeCap = StrokeCap.round;

    for (var y = 22.0; y < size.height - 14.0; y += holeSpacing) {
      final center = Offset(holeX, y);
      canvas.drawCircle(center, holeRadius, holeFill);
      canvas.drawCircle(center, holeRadius, holeRim);
      canvas.drawLine(
        Offset(0, y - 1.2),
        Offset(holeX - holeRadius + 0.5, y - 1.2),
        wirePaint,
      );
      canvas.drawLine(
        Offset(0, y + 1.2),
        Offset(holeX - holeRadius + 0.5, y + 1.2),
        wirePaint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _NotebookPaperPainter oldDelegate) =>
      oldDelegate.spineWidth != spineWidth ||
      oldDelegate.marginRuleX != marginRuleX ||
      oldDelegate.headerHeight != headerHeight;
}

final class _MatchCard extends StatelessWidget {
  final CorpusDocument document;
  final int docIndex;
  final int? rank;
  final double? score;
  final bool isHighlighted;
  final ValueChanged<bool> onHoverChanged;
  final VoidCallback onTap;

  const _MatchCard({
    super.key,
    required this.document,
    required this.docIndex,
    required this.rank,
    required this.score,
    required this.isHighlighted,
    required this.onHoverChanged,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final categoryAccent = AppColors.categoryColor(document.category);
    final isTop1 = rank == 1;
    final isTop3 = rank != null && rank! <= 3;

    final borderColor = isHighlighted
        ? AppColors.primary
        : isTop1
        ? NotebookColors.emeraldInk.withValues(alpha: 0.55)
        : NotebookColors.border;

    final bgColor = isHighlighted
        ? NotebookColors.paperCardHover
        : isTop1
        ? NotebookColors.paperCardTopHit
        : NotebookColors.paperCard;

    final cardRadius = BorderRadius.circular(8);

    return MouseRegion(
      cursor: SystemMouseCursors.click,
      onEnter: (_) => onHoverChanged(true),
      onExit: (_) => onHoverChanged(false),
      child: GestureDetector(
        onTap: onTap,
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 180),
          curve: Curves.easeOutCubic,
          decoration: BoxDecoration(
            color: bgColor,
            borderRadius: cardRadius,
            border: Border.all(
              color: borderColor,
              width: isHighlighted || isTop1 ? 1.4 : 1.0,
            ),
            boxShadow: <BoxShadow>[
              BoxShadow(
                color: isHighlighted
                    ? AppColors.primary.withValues(alpha: 0.22)
                    : isTop1
                    ? NotebookColors.emeraldInk.withValues(alpha: 0.14)
                    : const Color(0xFF1C1917).withValues(alpha: 0.06),
                blurRadius: isHighlighted || isTop1 ? 10 : 4,
                offset: Offset(0, isHighlighted || isTop1 ? 2 : 1.5),
              ),
            ],
          ),
          child: ClipRRect(
            borderRadius: BorderRadius.circular(7),
            child: Stack(
              children: <Widget>[
                // Left colored index-tab bookmark ribbon matching the PCA map dot.
                Positioned(
                  left: 0,
                  top: 0,
                  bottom: 0,
                  width: 3.5,
                  child: ColoredBox(
                    color: isHighlighted ? AppColors.primary : categoryAccent,
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.fromLTRB(13, 9, 11, 9),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      // Top row: rank stamp + category pill + similarity bar.
                      Row(
                        crossAxisAlignment: CrossAxisAlignment.center,
                        children: <Widget>[
                          Expanded(
                            child: Row(
                              children: <Widget>[
                                if (rank != null) ...<Widget>[
                                  _RankBadge(rank: rank!),
                                  const SizedBox(width: 7),
                                ],
                                Flexible(
                                  child: _CategoryPill(
                                    category: document.category,
                                  ),
                                ),
                                if (document.isUserAdded) ...<Widget>[
                                  const SizedBox(width: 5),
                                  Container(
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 5,
                                      vertical: 1.5,
                                    ),
                                    decoration: BoxDecoration(
                                      color: NotebookColors.primaryInk
                                          .withValues(alpha: 0.10),
                                      borderRadius: BorderRadius.circular(4),
                                      border: Border.all(
                                        color: NotebookColors.primaryInk
                                            .withValues(alpha: 0.35),
                                      ),
                                    ),
                                    child: Text(
                                      'NEW',
                                      style: AppTextStyles.mono(
                                        fontSize: 9,
                                        fontWeight: FontWeight.w700,
                                        color: NotebookColors.primaryInk,
                                      ),
                                    ),
                                  ),
                                ],
                              ],
                            ),
                          ),
                          if (score != null) ...<Widget>[
                            const SizedBox(width: 8),
                            _AnimatedScoreBar(
                              score: score!,
                              isTopHit: isTop1,
                              isTop3: isTop3,
                            ),
                          ],
                        ],
                      ),
                      const SizedBox(height: 6),
                      // Serif note title with delicate index-card headline rule.
                      Text(
                        document.title,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: AppTextStyles.serif(
                          fontSize: 13.8,
                          fontWeight: isTop3
                              ? FontWeight.w700
                              : FontWeight.w600,
                          color: NotebookColors.inkPrimary,
                          height: 1.25,
                        ),
                      ),
                      Container(
                        margin: const EdgeInsets.only(top: 3, bottom: 4),
                        height: 0.8,
                        color: NotebookColors.ruledLine.withValues(alpha: 0.85),
                      ),
                      // Concise 2-line note body preview.
                      Text(
                        document.body,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          color: NotebookColors.inkSecondary,
                          fontSize: 12,
                          height: 1.38,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

final class _RankBadge extends StatelessWidget {
  final int rank;

  const _RankBadge({required this.rank});

  @override
  Widget build(BuildContext context) {
    final isTop1 = rank == 1;
    final isTop3 = rank <= 3;
    final Color bg;
    final Color fg;
    final Color border;
    if (isTop1) {
      bg = NotebookColors.emeraldInk.withValues(alpha: 0.12);
      fg = NotebookColors.emeraldInk;
      border = NotebookColors.emeraldInk.withValues(alpha: 0.45);
    } else if (isTop3) {
      bg = NotebookColors.primaryInk.withValues(alpha: 0.10);
      fg = NotebookColors.primaryInk;
      border = NotebookColors.primaryInk.withValues(alpha: 0.35);
    } else {
      bg = NotebookColors.paperHeader;
      fg = NotebookColors.inkMuted;
      border = NotebookColors.border;
    }

    return Container(
      constraints: const BoxConstraints(minWidth: 28),
      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
      alignment: Alignment.center,
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(5),
        border: Border.all(color: border),
      ),
      child: Text(
        '#$rank',
        style: AppTextStyles.mono(
          fontSize: 11,
          fontWeight: FontWeight.w700,
          color: fg,
        ),
      ),
    );
  }
}

final class _CategoryPill extends StatelessWidget {
  final DocumentCategory category;

  const _CategoryPill({required this.category});

  @override
  Widget build(BuildContext context) {
    final dotColor = AppColors.categoryColor(category);
    final inkColor = NotebookColors.categoryInk(category);
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
      decoration: BoxDecoration(
        color: NotebookColors.categorySurface(category),
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: NotebookColors.categoryBorder(category)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Container(
            width: 5.5,
            height: 5.5,
            decoration: BoxDecoration(color: dotColor, shape: BoxShape.circle),
          ),
          const SizedBox(width: 5),
          Flexible(
            child: Text(
              category.shortLabel,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: inkColor,
                fontSize: 10.5,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

final class _AnimatedScoreBar extends StatelessWidget {
  final double score;
  final bool isTopHit;
  final bool isTop3;

  const _AnimatedScoreBar({
    required this.score,
    required this.isTopHit,
    required this.isTop3,
  });

  @override
  Widget build(BuildContext context) {
    final normalized = score.clamp(0.0, 1.0);
    final scoreColor = isTopHit
        ? NotebookColors.emeraldInk
        : isTop3
        ? NotebookColors.primaryInk
        : NotebookColors.inkMuted;

    return TweenAnimationBuilder<double>(
      tween: Tween<double>(end: normalized),
      duration: const Duration(milliseconds: 360),
      curve: Curves.easeOutCubic,
      builder: (BuildContext context, double animatedFill, Widget? _) {
        return Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Container(
              width: 76,
              height: 6.5,
              decoration: BoxDecoration(
                color: NotebookColors.paperHeader,
                borderRadius: BorderRadius.circular(999),
                border: Border.all(color: NotebookColors.border, width: 0.8),
              ),
              clipBehavior: Clip.antiAlias,
              child: Align(
                alignment: Alignment.centerLeft,
                child: FractionallySizedBox(
                  widthFactor: animatedFill.clamp(0.04, 1.0),
                  child: Container(
                    decoration: BoxDecoration(
                      gradient: LinearGradient(
                        colors: isTopHit
                            ? const <Color>[
                                Color(0xFF0D9488),
                                Color(0xFF059669),
                              ]
                            : isTop3
                            ? const <Color>[
                                Color(0xFF0284C7),
                                Color(0xFF0D9488),
                              ]
                            : const <Color>[
                                Color(0xFFA8A29E),
                                Color(0xFF78716C),
                              ],
                      ),
                      borderRadius: BorderRadius.circular(999),
                    ),
                  ),
                ),
              ),
            ),
            const SizedBox(width: 8),
            SizedBox(
              width: 38,
              child: Text(
                score.toStringAsFixed(2),
                textAlign: TextAlign.right,
                style: AppTextStyles.mono(
                  fontSize: 12,
                  fontWeight: isTop3 ? FontWeight.w700 : FontWeight.w500,
                  color: scoreColor,
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}
