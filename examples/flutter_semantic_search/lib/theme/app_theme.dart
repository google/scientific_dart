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

/// Scientific dark-mode color palette for the semantic search showcase.
abstract final class AppColors {
  /// Deep obsidian slate canvas background.
  static const Color background = Color(0xFF0B1020);

  /// Header and top chrome surface.
  static const Color headerSurface = Color(0xFF0E1528);

  /// Primary elevated card surface.
  static const Color surface = Color(0xFF131B2E);

  /// Hover and highlighted card surface.
  static const Color surfaceElevated = Color(0xFF1A2540);

  /// Inset surface for text inputs and segmented controls.
  static const Color surfaceInput = Color(0xFF0F172A);

  /// Subtle 1px slate card border.
  static const Color border = Color(0xFF24304D);

  /// Subtle internal divider / grid line color.
  static const Color gridLine = Color(0xFF1C2742);

  /// Primary vibrant cyan accent.
  static const Color primary = Color(0xFF38BDF8);

  /// Secondary teal accent for gradients.
  static const Color teal = Color(0xFF2DD4BF);

  /// Emerald accent for similarity bars and telemetry badges.
  static const Color emerald = Color(0xFF34D399);

  /// Warm gold highlight for query star glow.
  static const Color queryStar = Color(0xFF38BDF8);

  /// Crisp near-white primary text.
  static const Color textPrimary = Color(0xFFF1F5F9);

  /// Muted slate secondary text.
  static const Color textSecondary = Color(0xFF94A3B8);

  /// Subtle tertiary label and caption text.
  static const Color textTertiary = Color(0xFF7C8EA8);

  /// High-contrast danger/error coral.
  static const Color error = Color(0xFFFB7185);

  /// Distinct category accent color for [category].
  static Color categoryColor(DocumentCategory category) => switch (category) {
    DocumentCategory.recipesKitchen => const Color(0xFFF59E0B),
    DocumentCategory.travelOutdoors => const Color(0xFF38BDF8),
    DocumentCategory.booksIdeas => const Color(0xFFA78BFA),
    DocumentCategory.homeHealth => const Color(0xFFFB7185),
  };

  /// Scientific Viridis/Teal-Ocean colormap mapping cosine similarity
  /// (`-0.15..1.0`) to perceptually ordered colors on dark backgrounds.
  static Color heatmapColor(double similarity) {
    final t = ((similarity + 0.15) / 1.15).clamp(0.0, 1.0);
    const stops = <Color>[
      Color(0xFF0B1326), // <= -0.15: deep midnight
      Color(0xFF15294A), // ~0.15: slate blue
      Color(0xFF13506B), // ~0.42: ocean teal
      Color(0xFF0D9488), // ~0.68: rich teal
      Color(0xFF34D399), // ~0.88: bright emerald
      Color(0xFFA7F3D0), // 1.00: luminous mint-cyan
    ];
    final scaled = t * (stops.length - 1);
    final idx = scaled.floor().clamp(0, stops.length - 2);
    final frac = scaled - idx;
    return Color.lerp(stops[idx], stops[idx + 1], frac) ?? stops[idx];
  }
}

/// Warm archival field-notebook color palette for the personal notes pane and
/// note editor, contrasting with the dark scientific diagram surfaces.
abstract final class NotebookColors {
  /// Unbleached warm cream archival paper sheet background.
  static const Color paper = Color(0xFFF9F5EB);

  /// Slightly deeper linen header band at the top of the notebook.
  static const Color paperHeader = Color(0xFFF1EADA);

  /// Left ring-binding spine strip along the notebook edge.
  static const Color paperSpine = Color(0xFFE7DEC9);

  /// Elevated off-white index card surface for individual note entries.
  static const Color paperCard = Color(0xFFFFFDF8);

  /// Subtle sage-cream paper highlight for the `#1` semantic match.
  static const Color paperCardTopHit = Color(0xFFF2FAF5);

  /// Subtle sky-cream paper tint when hovered or cross-highlighted from PCA.
  static const Color paperCardHover = Color(0xFFEFF7FC);

  /// Crisp light paper surface for text fields inside the note composer.
  static const Color paperInput = Color(0xFFFFFEFA);

  /// Warm parchment border for notebook chrome and note cards.
  static const Color border = Color(0xFFD9CFBA);

  /// Soft horizontal notebook ruling lines.
  static const Color ruledLine = Color(0xFFE5DCC6);

  /// Classic pale rose vertical margin rule.
  static const Color marginRule = Color(0xFFD58484);

  /// Deep obsidian desk tone visible inside binding punch eyelets.
  static const Color punchHole = Color(0xFF172033);

  /// High-contrast fountain-pen charcoal-navy primary ink.
  static const Color inkPrimary = Color(0xFF1C2434);

  /// Comfortable slate-graphite secondary ink for note body text.
  static const Color inkSecondary = Color(0xFF475569);

  /// Muted pencil-graphite ink for labels and subtle metadata.
  static const Color inkMuted = Color(0xFF78716C);

  /// Deep forest-emerald ink for `#1` badges and top cosine scores on paper.
  static const Color emeraldInk = Color(0xFF047857);

  /// Deep ocean-cerulean ink for `#2`/`#3` badges and active accents on paper.
  static const Color primaryInk = Color(0xFF0369A1);

  /// Rich crimson ink for validation messages on paper.
  static const Color errorInk = Color(0xFFBE123C);

  /// Paper-legible rich ink hue corresponding to [AppColors.categoryColor].
  static Color categoryInk(DocumentCategory category) => switch (category) {
    DocumentCategory.recipesKitchen => const Color(0xFFB45309),
    DocumentCategory.travelOutdoors => const Color(0xFF0369A1),
    DocumentCategory.booksIdeas => const Color(0xFF6D28D9),
    DocumentCategory.homeHealth => const Color(0xFFBE123C),
  };

  /// Soft watercolor pill tint on paper for [category].
  static Color categorySurface(DocumentCategory category) =>
      categoryInk(category).withValues(alpha: 0.10);

  /// Crisp ink border for [category] pills on paper.
  static Color categoryBorder(DocumentCategory category) =>
      categoryInk(category).withValues(alpha: 0.28);
}

/// Shared monospace, editorial serif, and numeric typography helpers.
abstract final class AppTextStyles {
  /// Tabular monospace style for telemetry, scores, and math annotations.
  static TextStyle mono({
    double fontSize = 12,
    FontWeight fontWeight = FontWeight.w500,
    Color color = AppColors.textPrimary,
    double? height,
    double? letterSpacing,
  }) => TextStyle(
    fontFamily: 'monospace',
    fontFamilyFallback: const <String>[
      'JetBrains Mono',
      'Fira Code',
      'DejaVu Sans Mono',
      'SF Mono',
      'Menlo',
      'Consolas',
    ],
    fontSize: fontSize,
    fontWeight: fontWeight,
    color: color,
    height: height,
    letterSpacing: letterSpacing,
    fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
  );

  /// Editorial serif typography for notebook headings and note titles.
  static TextStyle serif({
    double fontSize = 14,
    FontWeight fontWeight = FontWeight.w700,
    Color color = NotebookColors.inkPrimary,
    double? height,
    double? letterSpacing,
  }) => TextStyle(
    fontFamily: 'Georgia',
    fontFamilyFallback: const <String>[
      'Noto Serif',
      'Liberation Serif',
      'DejaVu Serif',
      'Times New Roman',
      'serif',
    ],
    fontSize: fontSize,
    fontWeight: fontWeight,
    color: color,
    height: height,
    letterSpacing: letterSpacing,
  );
}

/// Builds the Material 3 scientific dark [ThemeData] for the application.
ThemeData buildAppTheme() {
  const colorScheme = ColorScheme.dark(
    primary: AppColors.primary,
    onPrimary: AppColors.background,
    secondary: AppColors.emerald,
    onSecondary: AppColors.background,
    surface: AppColors.surface,
    onSurface: AppColors.textPrimary,
    error: AppColors.error,
    onError: AppColors.background,
    outline: AppColors.border,
  );

  return ThemeData(
    useMaterial3: true,
    brightness: Brightness.dark,
    colorScheme: colorScheme,
    scaffoldBackgroundColor: AppColors.background,
    canvasColor: AppColors.background,
    cardColor: AppColors.surface,
    dividerColor: AppColors.border,
    splashFactory: InkRipple.splashFactory,
    tooltipTheme: TooltipThemeData(
      decoration: BoxDecoration(
        color: const Color(0xFF0A0F1E),
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: AppColors.border),
      ),
      textStyle: const TextStyle(
        color: AppColors.textPrimary,
        fontSize: 12,
        height: 1.3,
      ),
      waitDuration: const Duration(milliseconds: 350),
    ),
    scrollbarTheme: ScrollbarThemeData(
      thumbColor: WidgetStateProperty.all(
        AppColors.textTertiary.withValues(alpha: 0.45),
      ),
      thickness: WidgetStateProperty.all(5),
      radius: const Radius.circular(4),
    ),
    dialogTheme: DialogThemeData(
      backgroundColor: AppColors.surface,
      surfaceTintColor: Colors.transparent,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(14),
        side: const BorderSide(color: AppColors.border),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: AppColors.surfaceInput,
      hintStyle: const TextStyle(color: AppColors.textTertiary, fontSize: 14),
      contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(10),
        borderSide: const BorderSide(color: AppColors.border),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(10),
        borderSide: const BorderSide(color: AppColors.border),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(10),
        borderSide: const BorderSide(color: AppColors.primary, width: 1.5),
      ),
    ),
  );
}
