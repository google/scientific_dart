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

/// Compact scientific header bar showing model badges, live inference latency,
/// `+ Add Doc` action, and `MiniLM-L6-v2` / `Offline Demo` mode switcher.
final class AppHeaderBar extends StatelessWidget {
  /// Currently active engine backend mode.
  final EngineMode mode;

  /// Current engine lifecycle status.
  final EngineStatus status;

  /// Initialization metadata once loaded.
  final EngineInitResult? initResult;

  /// Telemetry from the most recent search query.
  final QueryTelemetry? telemetry;

  /// Total number of indexed documents.
  final int documentCount;

  /// Whether a search or document addition is actively in flight.
  final bool isBusy;

  /// Callback invoked when the user clicks `+ Add Doc`.
  final VoidCallback? onAddDocPressed;

  /// Callback invoked when the user switches model modes.
  final ValueChanged<EngineMode>? onModeChanged;

  /// Creates the top application header bar.
  const AppHeaderBar({
    super.key,
    required this.mode,
    required this.status,
    required this.initResult,
    required this.telemetry,
    required this.documentCount,
    required this.isBusy,
    required this.onAddDocPressed,
    required this.onModeChanged,
  });

  String get _subtitleText {
    final init = initResult;
    if (mode == EngineMode.syntheticDemo) {
      final dim = init?.embeddingDim ?? 128;
      return 'Synthetic 2L BERT · $dim-d · Offline Demo · 0 Python · 0 ONNX · 0 TFLite';
    }
    final dim = init?.embeddingDim ?? 384;
    return 'all-MiniLM-L6-v2 · 22M params · $dim-d · 0 Python · 0 ONNX · 0 TFLite';
  }

  String get _telemetryText {
    if (status == EngineStatus.downloading) {
      return 'Downloading weights...';
    }
    if (status == EngineStatus.loading || status == EngineStatus.idle) {
      return 'Indexing corpus...';
    }
    final t = telemetry;
    if (t != null) {
      return '${t.queryLatencyMs.toStringAsFixed(1)} ms · ${t.backendLabel}';
    }
    final backend = initResult?.backendLabel ?? 'OpenBLAS + Highway SIMD';
    return '$documentCount docs · $backend';
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final isCompact = constraints.maxWidth < 900;

        if (isCompact) {
          return _buildCompactHeader();
        }
        return Container(
          height: 58,
          padding: const EdgeInsets.symmetric(horizontal: 16),
          decoration: const BoxDecoration(
            color: AppColors.headerSurface,
            border: Border(bottom: BorderSide(color: AppColors.border)),
          ),
          child: Row(
            children: <Widget>[
              const _BrandMark(),
              const SizedBox(width: 10),
              Expanded(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    const Row(
                      children: <Widget>[
                        Text(
                          'Scientific Dart',
                          style: TextStyle(
                            color: AppColors.textPrimary,
                            fontSize: 15,
                            fontWeight: FontWeight.w700,
                            letterSpacing: -0.2,
                            height: 1.15,
                          ),
                        ),
                        Padding(
                          padding: EdgeInsets.symmetric(horizontal: 6),
                          child: Text(
                            '·',
                            style: TextStyle(
                              color: AppColors.primary,
                              fontSize: 15,
                              fontWeight: FontWeight.w700,
                              height: 1.15,
                            ),
                          ),
                        ),
                        Flexible(
                          child: Text(
                            'On-Device Semantic Search',
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: AppColors.textSecondary,
                              fontSize: 13.5,
                              fontWeight: FontWeight.w500,
                              height: 1.15,
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 2),
                    Text(
                      _subtitleText,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: AppTextStyles.mono(
                        fontSize: 10.5,
                        color: AppColors.primary.withValues(alpha: 0.85),
                        height: 1.2,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 12),
              _TelemetryPill(
                text: _telemetryText,
                isReady: status == EngineStatus.ready,
                isBusy: isBusy,
              ),
              const SizedBox(width: 10),
              _AddDocButton(
                onPressed: status == EngineStatus.ready
                    ? onAddDocPressed
                    : null,
              ),
              const SizedBox(width: 10),
              _ModeSegmentedSwitch(
                mode: mode,
                enabled:
                    status != EngineStatus.downloading &&
                    status != EngineStatus.loading,
                onChanged: onModeChanged,
              ),
            ],
          ),
        );
      },
    );
  }

  Widget _buildCompactHeader() {
    return Container(
      padding: const EdgeInsets.fromLTRB(12, 10, 12, 10),
      decoration: const BoxDecoration(
        color: AppColors.headerSurface,
        border: Border(bottom: BorderSide(color: AppColors.border)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Row(
            children: <Widget>[
              const _BrandMark(),
              const SizedBox(width: 8),
              const Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      'Scientific Dart',
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: AppColors.textPrimary,
                        fontSize: 14,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    Text(
                      'On-Device Semantic Search',
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: AppColors.textSecondary,
                        fontSize: 11,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              _AddDocButton(
                compact: true,
                onPressed: status == EngineStatus.ready
                    ? onAddDocPressed
                    : null,
              ),
            ],
          ),
          const SizedBox(height: 8),
          Row(
            children: <Widget>[
              Expanded(
                child: _TelemetryPill(
                  text: _telemetryText,
                  isReady: status == EngineStatus.ready,
                  isBusy: isBusy,
                ),
              ),
              const SizedBox(width: 8),
              _ModeSegmentedSwitch(
                mode: mode,
                compact: true,
                enabled:
                    status != EngineStatus.downloading &&
                    status != EngineStatus.loading,
                onChanged: onModeChanged,
              ),
            ],
          ),
        ],
      ),
    );
  }
}

final class _BrandMark extends StatelessWidget {
  const _BrandMark();

  @override
  Widget build(BuildContext context) {
    return Container(
      width: 30,
      height: 30,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(8),
        gradient: const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: <Color>[Color(0xFF0EA5E9), Color(0xFF10B981)],
        ),
        boxShadow: <BoxShadow>[
          BoxShadow(
            color: AppColors.primary.withValues(alpha: 0.28),
            blurRadius: 10,
            spreadRadius: 0.5,
          ),
        ],
      ),
      child: const Icon(
        Icons.scatter_plot_rounded,
        size: 18,
        color: AppColors.background,
      ),
    );
  }
}

final class _TelemetryPill extends StatelessWidget {
  final String text;
  final bool isReady;
  final bool isBusy;

  const _TelemetryPill({
    required this.text,
    required this.isReady,
    required this.isBusy,
  });

  @override
  Widget build(BuildContext context) {
    final accent = isReady ? AppColors.emerald : AppColors.primary;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
      decoration: BoxDecoration(
        color: accent.withValues(alpha: 0.10),
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: accent.withValues(alpha: 0.35)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            isBusy ? Icons.sync_rounded : Icons.bolt_rounded,
            size: 14,
            color: accent,
          ),
          const SizedBox(width: 4),
          Flexible(
            child: Text(
              text,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: AppTextStyles.mono(
                fontSize: 11,
                fontWeight: FontWeight.w600,
                color: accent,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

final class _AddDocButton extends StatelessWidget {
  final VoidCallback? onPressed;
  final bool compact;

  const _AddDocButton({required this.onPressed, this.compact = false});

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: 32,
      child: OutlinedButton.icon(
        key: const ValueKey<String>('add-doc-button'),
        onPressed: onPressed,
        icon: const Icon(Icons.add_rounded, size: 15),
        label: Text(compact ? 'Add' : 'Add Note'),
        style: OutlinedButton.styleFrom(
          foregroundColor: AppColors.primary,
          backgroundColor: AppColors.primary.withValues(alpha: 0.08),
          side: BorderSide(color: AppColors.primary.withValues(alpha: 0.45)),
          padding: EdgeInsets.symmetric(horizontal: compact ? 10 : 12),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
          textStyle: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
        ),
      ),
    );
  }
}

final class _ModeSegmentedSwitch extends StatelessWidget {
  final EngineMode mode;
  final bool enabled;
  final bool compact;
  final ValueChanged<EngineMode>? onChanged;

  const _ModeSegmentedSwitch({
    required this.mode,
    required this.enabled,
    required this.onChanged,
    this.compact = false,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      height: 32,
      padding: const EdgeInsets.all(2),
      decoration: BoxDecoration(
        color: AppColors.surfaceInput,
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: AppColors.border),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          for (final candidate in EngineMode.values)
            _ModeSegment(
              label: compact && candidate == EngineMode.realMiniLm
                  ? 'MiniLM'
                  : compact && candidate == EngineMode.syntheticDemo
                  ? 'Offline'
                  : candidate.label,
              selected: mode == candidate,
              enabled: enabled,
              onTap: () {
                if (enabled && candidate != mode) {
                  onChanged?.call(candidate);
                }
              },
            ),
        ],
      ),
    );
  }
}

final class _ModeSegment extends StatelessWidget {
  final String label;
  final bool selected;
  final bool enabled;
  final VoidCallback onTap;

  const _ModeSegment({
    required this.label,
    required this.selected,
    required this.enabled,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: enabled ? onTap : null,
      borderRadius: BorderRadius.circular(6),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 160),
        padding: const EdgeInsets.symmetric(horizontal: 10),
        alignment: Alignment.center,
        decoration: BoxDecoration(
          color: selected
              ? AppColors.primary.withValues(alpha: 0.18)
              : Colors.transparent,
          borderRadius: BorderRadius.circular(6),
          border: selected
              ? Border.all(color: AppColors.primary.withValues(alpha: 0.55))
              : null,
        ),
        child: Text(
          label,
          style: TextStyle(
            fontSize: 11.5,
            fontWeight: selected ? FontWeight.w600 : FontWeight.w500,
            color: selected ? AppColors.primary : AppColors.textSecondary,
          ),
        ),
      ),
    );
  }
}
