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

import '../engine/corpus_data.dart';
import '../engine/engine_types.dart';
import '../theme/app_theme.dart';

/// Hero semantic search input bar, curated zero-keyword-overlap query chips,
/// and live WordPiece token strip.
final class SearchControls extends StatelessWidget {
  /// Text controller bound to the search input.
  final TextEditingController controller;

  /// Focus node for the search input.
  final FocusNode focusNode;

  /// Active query string currently matched by the engine.
  final String activeQuery;

  /// Latest query telemetry providing WordPiece tokens and timing.
  final QueryTelemetry? telemetry;

  /// Whether the engine is ready to accept searches.
  final bool enabled;

  /// Whether a search request is currently running.
  final bool isSearching;

  /// Whether the automated demo tour is currently running.
  final bool isTourRunning;

  /// Called on debounced/live text edits.
  final ValueChanged<String> onQueryChanged;

  /// Called on explicit submit (Enter key).
  final ValueChanged<String> onQuerySubmitted;

  /// Called when the user clicks one of the preset curated query chips.
  final ValueChanged<CuratedQuery> onChipSelected;

  /// Called when the user clears the search bar.
  final VoidCallback onClear;

  /// Optional callback to stop the automated showcase tour.
  final VoidCallback? onStopTour;

  /// Creates the hero search bar, curated chips, and WordPiece token strip.
  const SearchControls({
    super.key,
    required this.controller,
    required this.focusNode,
    required this.activeQuery,
    required this.telemetry,
    required this.enabled,
    required this.isSearching,
    required this.isTourRunning,
    required this.onQueryChanged,
    required this.onQuerySubmitted,
    required this.onChipSelected,
    required this.onClear,
    this.onStopTour,
  });

  @override
  Widget build(BuildContext context) {
    final tokens = telemetry?.tokens ?? const <TokenInfo>[];

    return Container(
      padding: const EdgeInsets.fromLTRB(14, 12, 14, 10),
      decoration: BoxDecoration(
        color: AppColors.surface,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: AppColors.border),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Row(
            children: <Widget>[
              Expanded(
                child: SizedBox(
                  height: 42,
                  child: TextField(
                    key: const ValueKey<String>('semantic-search-input'),
                    controller: controller,
                    focusNode: focusNode,
                    enabled: enabled,
                    onChanged: onQueryChanged,
                    onSubmitted: onQuerySubmitted,
                    style: const TextStyle(
                      color: AppColors.textPrimary,
                      fontSize: 14.5,
                      fontWeight: FontWeight.w500,
                    ),
                    cursorColor: AppColors.primary,
                    decoration: InputDecoration(
                      hintText:
                          'Search by meaning (zero shared keywords needed)...',
                      prefixIcon: Padding(
                        padding: const EdgeInsets.only(left: 12, right: 8),
                        child: isSearching
                            ? const SizedBox(
                                width: 18,
                                height: 18,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                  color: AppColors.primary,
                                ),
                              )
                            : const Icon(
                                Icons.search_rounded,
                                size: 20,
                                color: AppColors.primary,
                              ),
                      ),
                      prefixIconConstraints: const BoxConstraints(
                        minWidth: 38,
                        minHeight: 38,
                      ),
                      suffixIcon: controller.text.isEmpty
                          ? null
                          : IconButton(
                              tooltip: 'Clear query',
                              onPressed: enabled ? onClear : null,
                              icon: const Icon(
                                Icons.close_rounded,
                                size: 17,
                                color: AppColors.textSecondary,
                              ),
                            ),
                      contentPadding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 10,
                      ),
                    ),
                  ),
                ),
              ),
              if (isTourRunning) ...<Widget>[
                const SizedBox(width: 10),
                _TourIndicatorBadge(onStop: onStopTour),
              ],
            ],
          ),
          const SizedBox(height: 9),
          // Curated zero-keyword-overlap query chips.
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              children: <Widget>[
                const Padding(
                  padding: EdgeInsets.only(right: 8),
                  child: Text(
                    'TRY:',
                    style: TextStyle(
                      color: AppColors.textTertiary,
                      fontSize: 10.5,
                      fontWeight: FontWeight.w700,
                      letterSpacing: 0.8,
                    ),
                  ),
                ),
                for (var i = 0; i < showcaseQueries.length; i++) ...<Widget>[
                  if (i > 0) const SizedBox(width: 6),
                  _CuratedQueryChip(
                    curated: showcaseQueries[i],
                    selected:
                        activeQuery.trim().toLowerCase() ==
                        showcaseQueries[i].query.toLowerCase(),
                    enabled: enabled,
                    onTap: () => onChipSelected(showcaseQueries[i]),
                  ),
                ],
              ],
            ),
          ),
          const SizedBox(height: 8),
          // WordPiece token strip.
          _WordPieceTokenStrip(tokens: tokens),
        ],
      ),
    );
  }
}

final class _TourIndicatorBadge extends StatelessWidget {
  final VoidCallback? onStop;

  const _TourIndicatorBadge({required this.onStop});

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onStop,
      borderRadius: BorderRadius.circular(8),
      child: Container(
        height: 42,
        padding: const EdgeInsets.symmetric(horizontal: 10),
        decoration: BoxDecoration(
          color: AppColors.primary.withValues(alpha: 0.12),
          borderRadius: BorderRadius.circular(8),
          border: Border.all(color: AppColors.primary.withValues(alpha: 0.45)),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Container(
              width: 7,
              height: 7,
              decoration: const BoxDecoration(
                color: AppColors.primary,
                shape: BoxShape.circle,
              ),
            ),
            const SizedBox(width: 6),
            Text(
              'DEMO TOUR',
              style: AppTextStyles.mono(
                fontSize: 10.5,
                fontWeight: FontWeight.w700,
                color: AppColors.primary,
                letterSpacing: 0.6,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

final class _CuratedQueryChip extends StatelessWidget {
  final CuratedQuery curated;
  final bool selected;
  final bool enabled;
  final VoidCallback onTap;

  const _CuratedQueryChip({
    required this.curated,
    required this.selected,
    required this.enabled,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final accent = AppColors.categoryColor(curated.expectedCategory);
    return Tooltip(
      message: '"${curated.query}"',
      child: InkWell(
        key: ValueKey<String>('query-chip-${curated.shortLabel}'),
        onTap: enabled ? onTap : null,
        borderRadius: BorderRadius.circular(999),
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 160),
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
          decoration: BoxDecoration(
            color: selected
                ? accent.withValues(alpha: 0.20)
                : AppColors.surfaceInput,
            borderRadius: BorderRadius.circular(999),
            border: Border.all(
              color: selected ? accent : AppColors.border,
              width: selected ? 1.2 : 1.0,
            ),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Container(
                width: 6.5,
                height: 6.5,
                decoration: BoxDecoration(
                  color: accent,
                  shape: BoxShape.circle,
                ),
              ),
              const SizedBox(width: 6),
              Text(
                curated.shortLabel,
                style: TextStyle(
                  fontSize: 11.5,
                  fontWeight: selected ? FontWeight.w600 : FontWeight.w500,
                  color: selected
                      ? AppColors.textPrimary
                      : AppColors.textSecondary,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

final class _WordPieceTokenStrip extends StatelessWidget {
  final List<TokenInfo> tokens;

  const _WordPieceTokenStrip({required this.tokens});

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: 26,
      child: Row(
        children: <Widget>[
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 3),
            decoration: BoxDecoration(
              color: AppColors.surfaceInput,
              borderRadius: BorderRadius.circular(5),
              border: Border.all(color: AppColors.border),
            ),
            child: Text(
              tokens.isEmpty ? 'WordPiece' : 'WordPiece · ${tokens.length} tok',
              style: AppTextStyles.mono(
                fontSize: 10.5,
                fontWeight: FontWeight.w600,
                color: AppColors.textSecondary,
              ),
            ),
          ),
          const SizedBox(width: 8),
          Expanded(
            child: tokens.isEmpty
                ? Align(
                    alignment: Alignment.centerLeft,
                    child: Text(
                      'Type a query or select a preset to inspect live BERT subword tokens',
                      overflow: TextOverflow.ellipsis,
                      style: AppTextStyles.mono(
                        fontSize: 10.5,
                        color: AppColors.textTertiary,
                      ),
                    ),
                  )
                : SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: Row(
                      children: <Widget>[
                        for (var i = 0; i < tokens.length; i++) ...<Widget>[
                          if (i > 0) const SizedBox(width: 4),
                          _TokenChip(token: tokens[i]),
                        ],
                      ],
                    ),
                  ),
          ),
        ],
      ),
    );
  }
}

final class _TokenChip extends StatelessWidget {
  final TokenInfo token;

  const _TokenChip({required this.token});

  @override
  Widget build(BuildContext context) {
    final Color bg;
    final Color fg;
    final Color border;
    if (token.isSpecial) {
      bg = const Color(0xFF1E293B);
      fg = AppColors.textTertiary;
      border = AppColors.border;
    } else if (token.isContinuation) {
      bg = AppColors.primary.withValues(alpha: 0.14);
      fg = AppColors.primary;
      border = AppColors.primary.withValues(alpha: 0.35);
    } else {
      bg = AppColors.surfaceElevated;
      fg = AppColors.textPrimary;
      border = AppColors.border;
    }

    return Tooltip(
      message: 'Token "${token.text}" · vocab id #${token.id}',
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
        decoration: BoxDecoration(
          color: bg,
          borderRadius: BorderRadius.circular(5),
          border: Border.all(color: border),
        ),
        child: Text(
          token.text,
          style: AppTextStyles.mono(
            fontSize: 10.5,
            fontWeight: token.isContinuation
                ? FontWeight.w600
                : FontWeight.w500,
            color: fg,
          ),
        ),
      ),
    );
  }
}
