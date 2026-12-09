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

/// Input mode inside [AddDocDialog].
enum _AddMode { single, bulk }

/// Parses blank-line-separated notes into [CorpusDocument] items.
///
/// Each paragraph supports:
/// - `# Title\nBody text...` (Markdown heading on line 1)
/// - `Title: Body text...` (single-line colon-delimited note)
/// - Multi-line `Title\nBody text...`
/// - Plain paragraph (uses the first sentence or opening words as the title)
List<CorpusDocument> parseBulkNotes(
  String rawText, {
  required DocumentCategory category,
  required int startIndex,
}) {
  final blocks = rawText
      .replaceAll('\r\n', '\n')
      .split(RegExp(r'\n\s*\n+'))
      .map((String b) => b.trim())
      .where((String b) => b.isNotEmpty)
      .toList();

  final docs = <CorpusDocument>[];
  for (var i = 0; i < blocks.length; i++) {
    final block = blocks[i];
    final lines = block
        .split('\n')
        .map((String l) => l.trim())
        .where((String l) => l.isNotEmpty)
        .toList();
    if (lines.isEmpty) continue;

    late final String title;
    late final String body;

    if (lines.length >= 2) {
      title = lines.first.replaceFirst(RegExp(r'^#+\s*'), '').trim();
      body = lines.sublist(1).join(' ').trim();
    } else {
      final line = lines.first.replaceFirst(RegExp(r'^#+\s*'), '').trim();
      final colonIdx = line.indexOf(':');
      if (colonIdx > 2 && colonIdx < 64 && colonIdx < line.length - 1) {
        title = line.substring(0, colonIdx).trim();
        body = line.substring(colonIdx + 1).trim();
      } else {
        final words = line.split(RegExp(r'\s+'));
        title = words.length <= 6 ? line : '${words.take(6).join(' ')}…';
        body = line;
      }
    }

    docs.add(
      CorpusDocument(
        id: 'user-note-${startIndex + i}',
        title: title.isEmpty ? 'Note ${startIndex + i}' : title,
        body: body.isEmpty ? title : body,
        category: category,
        isUserAdded: true,
      ),
    );
  }
  return docs;
}

/// Modal dialog allowing users to add a single note or bulk-paste multiple
/// notes to the live vault, immediately embedding them and recomputing the
/// 2D LAPACK SVD PCA projection.
final class AddDocDialog extends StatefulWidget {
  /// Next sequential note index used for generating unique IDs.
  final int nextIndex;

  /// Creates the `+ Add Note` modal dialog.
  const AddDocDialog({super.key, required this.nextIndex});

  @override
  State<AddDocDialog> createState() => _AddDocDialogState();
}

final class _AddDocDialogState extends State<AddDocDialog> {
  static const List<({String title, String body, DocumentCategory category})>
  _singleSamples = <({String title, String body, DocumentCategory category})>[
    (
      title: 'Cast-Iron Margherita Pizza Dough',
      body:
          'Cold-ferment high-hydration dough for forty-eight hours, stretch '
          'into a blazing hot skillet with San Marzano tomatoes, fresh '
          'mozzarella, and basil.',
      category: DocumentCategory.recipesKitchen,
    ),
    (
      title: 'Iceland Ring Road Campervan Notes',
      body:
          'Fill the fuel tank before crossing the Eastfjords, pack a thermal '
          'sleeping bag, and soak in municipal geothermal pools after rainy '
          'hikes.',
      category: DocumentCategory.travelOutdoors,
    ),
    (
      title: 'Feynman Technique for Difficult Papers',
      body:
          'Close the textbook and explain the proof in plain English on a '
          'blank sheet; every place you stall reveals an exact gap to re-read.',
      category: DocumentCategory.booksIdeas,
    ),
    (
      title: 'Annual Dentist & Eye Exam Checklist',
      body:
          'Schedule six-month dental cleanings every April and October, keep '
          'updated glasses prescription in notes, and restock contact lenses '
          'before trips.',
      category: DocumentCategory.homeHealth,
    ),
  ];

  static const String _bulkSampleText = '''
Cast-Iron Margherita Pizza: Cold-ferment high-hydration dough for 48 hours and bake in a blazing hot skillet with crushed tomatoes, mozzarella, and fresh basil.

Green Shakshuka for Brunch: Simmer spinach, leeks, cumin, and feta in olive oil until silky, crack eggs into small wells, and cover until the whites set.

Homemade Pickled Red Onions: Pour warm apple cider vinegar, salt, peppercorns, and a pinch of sugar over thinly sliced red onions and chill overnight for tacos.''';

  final TextEditingController _titleController = TextEditingController();
  final TextEditingController _bodyController = TextEditingController();
  final TextEditingController _bulkController = TextEditingController();
  DocumentCategory _category = DocumentCategory.recipesKitchen;
  _AddMode _mode = _AddMode.single;
  int _sampleCursor = 0;
  String? _validationError;

  @override
  void dispose() {
    _titleController.dispose();
    _bodyController.dispose();
    _bulkController.dispose();
    super.dispose();
  }

  List<CorpusDocument> get _parsedBulkNotes => parseBulkNotes(
    _bulkController.text,
    category: _category,
    startIndex: widget.nextIndex,
  );

  void _submit() {
    if (_mode == _AddMode.bulk) {
      final parsed = _parsedBulkNotes;
      if (parsed.isEmpty) {
        setState(() {
          _validationError =
              'Paste at least one note (separate multiple notes with a blank line).';
        });
        return;
      }
      Navigator.of(context).pop<List<CorpusDocument>>(parsed);
      return;
    }

    final title = _titleController.text.trim();
    final body = _bodyController.text.trim();
    if (title.isEmpty || body.isEmpty) {
      setState(() {
        _validationError = 'Please enter both a title and note text.';
      });
      return;
    }
    Navigator.of(context).pop<List<CorpusDocument>>(<CorpusDocument>[
      CorpusDocument(
        id: 'user-note-${widget.nextIndex}',
        title: title,
        body: body,
        category: _category,
        isUserAdded: true,
      ),
    ]);
  }

  void _fillSample() {
    if (_mode == _AddMode.bulk) {
      setState(() {
        _bulkController.text = _bulkSampleText;
        _category = DocumentCategory.recipesKitchen;
        _validationError = null;
      });
      return;
    }

    final sample = _singleSamples[_sampleCursor % _singleSamples.length];
    _sampleCursor++;
    setState(() {
      _titleController.text = sample.title;
      _bodyController.text = sample.body;
      _category = sample.category;
      _validationError = null;
    });
  }

  @override
  Widget build(BuildContext context) {
    final bulkCount = _mode == _AddMode.bulk ? _parsedBulkNotes.length : 0;
    final submitLabel = _mode == _AddMode.bulk
        ? (bulkCount > 1 ? 'Embed & Add $bulkCount Notes' : 'Embed & Add Notes')
        : 'Embed & Project';

    final paperInputBorder = OutlineInputBorder(
      borderRadius: BorderRadius.circular(8),
      borderSide: const BorderSide(color: NotebookColors.border),
    );
    final paperFocusedBorder = OutlineInputBorder(
      borderRadius: BorderRadius.circular(8),
      borderSide: const BorderSide(
        color: NotebookColors.primaryInk,
        width: 1.5,
      ),
    );

    return Theme(
      data: ThemeData(
        useMaterial3: true,
        brightness: Brightness.light,
        colorScheme: const ColorScheme.light(
          primary: NotebookColors.primaryInk,
          onPrimary: NotebookColors.paper,
          secondary: NotebookColors.emeraldInk,
          onSecondary: NotebookColors.paper,
          surface: NotebookColors.paper,
          onSurface: NotebookColors.inkPrimary,
          error: NotebookColors.errorInk,
          onError: NotebookColors.paper,
          outline: NotebookColors.border,
        ),
        textSelectionTheme: TextSelectionThemeData(
          cursorColor: NotebookColors.primaryInk,
          selectionColor: AppColors.primary.withValues(alpha: 0.25),
        ),
        inputDecorationTheme: InputDecorationTheme(
          filled: true,
          fillColor: NotebookColors.paperInput,
          hintStyle: const TextStyle(
            color: NotebookColors.inkMuted,
            fontSize: 13,
          ),
          contentPadding: const EdgeInsets.symmetric(
            horizontal: 12,
            vertical: 10,
          ),
          border: paperInputBorder,
          enabledBorder: paperInputBorder,
          focusedBorder: paperFocusedBorder,
        ),
      ),
      child: AlertDialog(
        backgroundColor: NotebookColors.paper,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(12),
          side: const BorderSide(color: NotebookColors.border, width: 1.2),
        ),
        titlePadding: const EdgeInsets.fromLTRB(20, 18, 20, 0),
        contentPadding: const EdgeInsets.fromLTRB(20, 14, 20, 8),
        actionsPadding: const EdgeInsets.fromLTRB(20, 8, 20, 16),
        title: Row(
          children: <Widget>[
            Container(
              width: 28,
              height: 28,
              decoration: BoxDecoration(
                color: NotebookColors.primaryInk.withValues(alpha: 0.10),
                borderRadius: BorderRadius.circular(7),
                border: Border.all(
                  color: NotebookColors.primaryInk.withValues(alpha: 0.35),
                ),
              ),
              child: const Icon(
                Icons.edit_note_rounded,
                size: 17,
                color: NotebookColors.primaryInk,
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Text(
                'Add Notes to Vault',
                style: AppTextStyles.serif(
                  color: NotebookColors.inkPrimary,
                  fontSize: 16.5,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
            TextButton(
              onPressed: _fillSample,
              style: TextButton.styleFrom(
                foregroundColor: NotebookColors.inkSecondary,
                textStyle: const TextStyle(fontSize: 12),
              ),
              child: const Text('Fill sample'),
            ),
          ],
        ),
        content: SizedBox(
          width: 480,
          child: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                const Text(
                  'Notes are encoded on-device with BertEncoder and re-projected '
                  'onto the 2D LAPACK SVD map in real time.',
                  style: TextStyle(
                    color: NotebookColors.inkSecondary,
                    fontSize: 12.5,
                    height: 1.4,
                  ),
                ),
                const SizedBox(height: 12),
                Row(
                  children: <Widget>[
                    _ModeTabPill(
                      key: const ValueKey<String>('add-doc-mode-single'),
                      label: 'Single Note',
                      selected: _mode == _AddMode.single,
                      onTap: () => setState(() {
                        _mode = _AddMode.single;
                        _validationError = null;
                      }),
                    ),
                    const SizedBox(width: 8),
                    _ModeTabPill(
                      key: const ValueKey<String>('add-doc-mode-bulk'),
                      label: 'Bulk Paste (Multiple)',
                      selected: _mode == _AddMode.bulk,
                      onTap: () => setState(() {
                        _mode = _AddMode.bulk;
                        _validationError = null;
                      }),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                const Text(
                  'Category',
                  style: TextStyle(
                    color: NotebookColors.inkSecondary,
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 6,
                  runSpacing: 6,
                  children: <Widget>[
                    for (final category in DocumentCategory.values)
                      _CategorySelectChip(
                        category: category,
                        selected: _category == category,
                        onTap: () => setState(() => _category = category),
                      ),
                  ],
                ),
                const SizedBox(height: 12),
                if (_mode == _AddMode.single) ...<Widget>[
                  const Text(
                    'Title',
                    style: TextStyle(
                      color: NotebookColors.inkSecondary,
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 6),
                  TextField(
                    key: const ValueKey<String>('add-doc-title-input'),
                    controller: _titleController,
                    autofocus: true,
                    style: AppTextStyles.serif(
                      color: NotebookColors.inkPrimary,
                      fontSize: 14,
                      fontWeight: FontWeight.w600,
                    ),
                    decoration: const InputDecoration(
                      hintText: 'e.g. Cast-Iron Margherita Pizza Dough',
                    ),
                    onChanged: (_) {
                      if (_validationError != null) {
                        setState(() => _validationError = null);
                      }
                    },
                  ),
                  const SizedBox(height: 12),
                  const Text(
                    'Note',
                    style: TextStyle(
                      color: NotebookColors.inkSecondary,
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 6),
                  TextField(
                    key: const ValueKey<String>('add-doc-body-input'),
                    controller: _bodyController,
                    minLines: 3,
                    maxLines: 5,
                    style: const TextStyle(
                      color: NotebookColors.inkPrimary,
                      fontSize: 13.5,
                      height: 1.4,
                    ),
                    decoration: const InputDecoration(
                      hintText: 'Write 1–3 sentences about your note...',
                    ),
                    onChanged: (_) {
                      if (_validationError != null) {
                        setState(() => _validationError = null);
                      }
                    },
                  ),
                ] else ...<Widget>[
                  Row(
                    children: <Widget>[
                      const Expanded(
                        child: Text(
                          'Paste notes (separate each note with a blank line)',
                          style: TextStyle(
                            color: NotebookColors.inkSecondary,
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                      if (bulkCount > 0)
                        Text(
                          '$bulkCount ${bulkCount == 1 ? 'note' : 'notes'} detected',
                          style: AppTextStyles.mono(
                            fontSize: 11,
                            color: NotebookColors.emeraldInk,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  TextField(
                    key: const ValueKey<String>('add-doc-bulk-input'),
                    controller: _bulkController,
                    autofocus: true,
                    minLines: 6,
                    maxLines: 9,
                    style: const TextStyle(
                      color: NotebookColors.inkPrimary,
                      fontSize: 13,
                      height: 1.45,
                    ),
                    decoration: const InputDecoration(
                      hintText:
                          'Title One: Short note details here...\n\n'
                          'Title Two: Another note separated by a blank line...',
                    ),
                    onChanged: (_) => setState(() => _validationError = null),
                  ),
                ],
                if (_validationError != null) ...<Widget>[
                  const SizedBox(height: 8),
                  Text(
                    _validationError!,
                    style: const TextStyle(
                      color: NotebookColors.errorInk,
                      fontSize: 12,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
        actions: <Widget>[
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            style: TextButton.styleFrom(
              foregroundColor: NotebookColors.inkSecondary,
            ),
            child: const Text('Cancel'),
          ),
          FilledButton.icon(
            key: const ValueKey<String>('add-doc-submit-button'),
            onPressed: _submit,
            icon: const Icon(
              Icons.auto_awesome_rounded,
              size: 16,
              color: AppColors.primary,
            ),
            label: Text(submitLabel),
            style: FilledButton.styleFrom(
              backgroundColor: AppColors.background,
              foregroundColor: AppColors.textPrimary,
              textStyle: const TextStyle(
                fontSize: 12.5,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

final class _ModeTabPill extends StatelessWidget {
  final String label;
  final bool selected;
  final VoidCallback onTap;

  const _ModeTabPill({
    super.key,
    required this.label,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(8),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
        decoration: BoxDecoration(
          color: selected
              ? NotebookColors.primaryInk.withValues(alpha: 0.12)
              : NotebookColors.paperHeader,
          borderRadius: BorderRadius.circular(8),
          border: Border.all(
            color: selected ? NotebookColors.primaryInk : NotebookColors.border,
          ),
        ),
        child: Text(
          label,
          style: TextStyle(
            fontSize: 12,
            fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
            color: selected
                ? NotebookColors.primaryInk
                : NotebookColors.inkSecondary,
          ),
        ),
      ),
    );
  }
}

final class _CategorySelectChip extends StatelessWidget {
  final DocumentCategory category;
  final bool selected;
  final VoidCallback onTap;

  const _CategorySelectChip({
    required this.category,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final dotColor = AppColors.categoryColor(category);
    final inkColor = NotebookColors.categoryInk(category);
    return InkWell(
      key: ValueKey<String>('add-doc-cat-${category.name}'),
      onTap: onTap,
      borderRadius: BorderRadius.circular(999),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
        decoration: BoxDecoration(
          color: selected
              ? NotebookColors.categorySurface(category)
              : NotebookColors.paperInput,
          borderRadius: BorderRadius.circular(999),
          border: Border.all(
            color: selected ? inkColor : NotebookColors.border,
            width: selected ? 1.2 : 1.0,
          ),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Container(
              width: 7,
              height: 7,
              decoration: BoxDecoration(
                color: dotColor,
                shape: BoxShape.circle,
              ),
            ),
            const SizedBox(width: 6),
            Text(
              category.shortLabel,
              style: TextStyle(
                fontSize: 11.5,
                fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                color: selected ? inkColor : NotebookColors.inkSecondary,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
