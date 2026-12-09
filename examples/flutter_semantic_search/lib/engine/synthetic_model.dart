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
import 'dart:typed_data';

import 'package:ndarray/ndarray.dart';
import 'package:ndarray_transformer/ndarray_transformer.dart';

import 'corpus_data.dart';
import 'engine_types.dart';

/// Deterministic offline 2-layer BERT bundle packaged as a real `.safetensors`
/// binary archive for zero-network demos and unit/widget tests.
final class SyntheticBertBundle {
  /// Model hyperparameters.
  final BertConfig config;

  /// Canonical `.safetensors` binary payload.
  final Uint8List safetensorsBytes;

  /// WordPiece tokenizer aligned with [config] vocabulary IDs.
  final WordPieceTokenizer tokenizer;

  /// Approximate parameter count of the synthetic 2-layer model.
  final int parameterCount;

  /// Creates a synthetic BERT bundle.
  const SyntheticBertBundle({
    required this.config,
    required this.safetensorsBytes,
    required this.tokenizer,
    required this.parameterCount,
  });
}

/// Builds a deterministic 2-layer BERT `.safetensors` model whose token
/// embeddings encode clean orthogonal subspaces for the 4 personal vault
/// categories and their sub-topics, so offline demos exhibit realistic
/// clustering and zero-keyword-overlap semantic matching through the full
/// `BertEncoder` forward pass.
SyntheticBertBundle buildSyntheticBertModel({int seed = 202604}) {
  const hiddenSize = 48;
  const numLayers = 2;
  const numHeads = 4;
  const intermediateSize = 96;
  const maxPos = 128;

  // Domain-grouped vocabulary including realistic WordPiece continuation
  // subwords so the token strip renders authentic subword splits offline.
  final domainTokens = <DocumentCategory, List<String>>{
    DocumentCategory.recipesKitchen: <String>[
      'sourdough',
      'flour',
      'wheat',
      'dough',
      'crust',
      'oven',
      'bak',
      'bread',
      'miso',
      'ginger',
      'ramen',
      'broth',
      'soup',
      'asian',
      'flavor',
      'comfort',
      'warm',
      'noodle',
      'garlic',
      'sesame',
      'chili',
      'pasta',
      'pepper',
      'pecorino',
      'sauce',
      'coffee',
      'roast',
      'bean',
      'bloom',
      'jasmine',
      'tofu',
      'peanut',
      'stir',
      'fry',
      'soy',
      'cardamom',
      'brioche',
      'butter',
      'sugar',
      'pizza',
      'skillet',
      'tomato',
      'mozzarella',
      'basil',
      'coconut',
      'curry',
      'lime',
    ],
    DocumentCategory.travelOutdoors: <String>[
      'kyoto',
      'temple',
      'shinkansen',
      'tokyo',
      'rail',
      'ryokan',
      'maple',
      'jotunheimen',
      'hut',
      'pack',
      'merino',
      'jacket',
      'cabin',
      'mountain',
      'trek',
      'granite',
      'ridge',
      'glacial',
      'lake',
      'trail',
      'hike',
      'lisbon',
      'tram',
      'ferry',
      'seafood',
      'train',
      'sintra',
      'bicycle',
      'commut',
      'tire',
      'dynamo',
      'drivetrain',
      'glove',
      'dolomites',
      'road',
      'trip',
      'sunrise',
      'alpine',
      'guesthouse',
      'carry',
      'passport',
      'adapter',
      'backpack',
      'flight',
      'luggage',
      'flying',
      'overseas',
      'essential',
      'international',
      'earbud',
      'shell',
    ],
    DocumentCategory.booksIdeas: <String>[
      'data',
      'intensive',
      'application',
      'replicat',
      'consensus',
      'protocol',
      'distribut',
      'clock',
      'event',
      'log',
      'spaced',
      'repetition',
      'recall',
      'remember',
      'read',
      'chapter',
      'highlight',
      'flashcard',
      'review',
      'study',
      'learn',
      'walkable',
      'street',
      'essay',
      'urban',
      'library',
      'community',
      'jazz',
      'chord',
      'voic',
      'harmony',
      'fifth',
      'music',
      'typograph',
      'grid',
      'proportion',
      'caption',
      'baseline',
      'longitude',
      'marine',
      'chronometer',
      'navigator',
      'latitude',
      'harrison',
    ],
    DocumentCategory.homeHealth: <String>[
      'sleep',
      'asleep',
      'insomnia',
      'restless',
      'ceiling',
      'staring',
      'late',
      'night',
      'wired',
      'trouble',
      'bed',
      'bedroom',
      'evening',
      'caffeine',
      'screen',
      'wake',
      'marathon',
      'train',
      'aerobic',
      'run',
      'tempo',
      'kilometer',
      'houseplant',
      'repot',
      'monstera',
      'plant',
      'leaf',
      'soil',
      'water',
      'appliance',
      'espresso',
      'descal',
      'backflush',
      'boiler',
      'filter',
      'stand',
      'desk',
      'wrist',
      'hand',
      'fatigue',
      'shoulder',
      'stiffness',
      'working',
      'sore',
      'neck',
      'pain',
      'computer',
      'ergonom',
      'monitor',
      'elbow',
      'keyboard',
      'emergency',
      'fund',
      'budget',
      'expense',
      'rent',
      'savings',
      'subscription',
    ],
  };

  // Deterministic offline demo clusters align the 5 preset queries with their
  // corresponding notes in synthetic mode (true semantic retrieval is tested
  // with real all-MiniLM-L6-v2 weights).
  final subtopicTokens = <int, Set<String>>{
    // Subtopic 0: Sleep hygiene / restless insomnia staring at the ceiling late at night
    0: <String>{
      'restless',
      'insomnia',
      'staring',
      'ceiling',
      'late',
      'night',
      'sleep',
      'evening',
      'bed',
      'bedroom',
      'screen',
      'caffeine',
      'wake',
      'wind',
    },
    // Subtopic 1: Ramen broth / warm comforting soup with Asian flavors
    1: <String>{
      'warm',
      'comfort',
      'soup',
      'asian',
      'flavor',
      'miso',
      'ginger',
      'ramen',
      'broth',
      'noodle',
      'dashi',
      'chili',
      'sesame',
      'garlic',
    },
    // Subtopic 2: One-bag carry-on kit / essential luggage for flying light overseas
    2: <String>{
      'essential',
      'luggage',
      'flying',
      'light',
      'overseas',
      'international',
      'carry',
      'adapter',
      'passport',
      'earbud',
      'backpack',
      'travel',
      'kit',
    },
    // Subtopic 3: Spaced repetition / how to remember what I read long term
    3: <String>{
      'remember',
      'read',
      'long',
      'term',
      'spaced',
      'repetition',
      'active',
      'recall',
      'flashcard',
      'chapter',
      'highlight',
      'review',
      'card',
    },
    // Subtopic 4: Ergonomic desk / hand fatigue and shoulder stiffness working at a computer
    4: <String>{
      'hand',
      'fatigue',
      'shoulder',
      'stiffness',
      'working',
      'computer',
      'stand',
      'desk',
      'wrist',
      'ergonom',
      'monitor',
      'eye',
      'elbow',
      'keyboard',
      'sit',
    },
  };

  final vocab = <String, int>{'[PAD]': 0, '[UNK]': 1, '[CLS]': 2, '[SEP]': 3};
  void addToken(String token) {
    vocab.putIfAbsent(token, () => vocab.length);
  }

  // Neutral glue words + realistic WordPiece continuation suffixes.
  const neutralTokens = <String>[
    'a',
    'an',
    'and',
    'at',
    'across',
    'after',
    'before',
    'between',
    'by',
    'for',
    'from',
    'how',
    'i',
    'in',
    'inside',
    'into',
    'is',
    'my',
    'of',
    'on',
    'onto',
    'or',
    'over',
    'so',
    'the',
    'to',
    'what',
    'with',
    'without',
    '-',
    '&',
    '.',
    ',',
    '/',
    '(',
    ')',
    '##s',
    '##es',
    '##ing',
    '##ed',
    '##er',
    '##ers',
    '##al',
    '##ally',
    '##y',
    '##ly',
    '##ion',
    '##ions',
    '##tion',
    '##ation',
    '##ations',
    '##ics',
    '##ic',
    '##ment',
    '##ments',
    '##ness',
    '##e',
    '##r',
    '##d',
    '##t',
    '##n',
  ];
  for (final t in neutralTokens) {
    addToken(t);
  }

  final tokenCategory = <String, DocumentCategory>{};
  for (final entry in domainTokens.entries) {
    for (final token in entry.value) {
      addToken(token);
      tokenCategory.putIfAbsent(token, () => entry.key);
    }
  }

  // Ensure all corpus and showcase query lowercase base words tokenize cleanly.
  for (final doc in showcaseCorpus) {
    for (final raw in doc.embeddingText.toLowerCase().split(
      RegExp(r'[^a-z0-9]+'),
    )) {
      if (raw.isEmpty || vocab.containsKey(raw)) continue;
      final alreadyCovered = _hasPrefixInVocab(raw, vocab);
      if (!alreadyCovered) {
        addToken(raw);
        tokenCategory.putIfAbsent(raw, () => doc.category);
      }
    }
  }
  for (final q in showcaseQueries) {
    for (final raw in q.query.toLowerCase().split(RegExp(r'[^a-z0-9]+'))) {
      if (raw.isEmpty || vocab.containsKey(raw)) continue;
      if (!_hasPrefixInVocab(raw, vocab)) {
        addToken(raw);
        tokenCategory.putIfAbsent(raw, () => q.expectedCategory);
      }
    }
  }

  final tokenizer = WordPieceTokenizer.fromVocab(vocab);
  final config = BertConfig(
    vocabSize: vocab.length,
    hiddenSize: hiddenSize,
    numHiddenLayers: numLayers,
    numAttentionHeads: numHeads,
    intermediateSize: intermediateSize,
    maxPositionEmbeddings: maxPos,
    typeVocabSize: 2,
    layerNormEps: 1e-12,
  );

  final rng = math.Random(seed);

  // Build structured word embeddings:
  // - Dimensions 0..23: 4 orthogonal 6-dim category blocks (strong signal)
  // - Dimensions 24..43: 5 orthogonal 4-dim subtopic blocks (medium signal)
  // - Dimensions 44..47: small token-specific variation
  final wordEmbData = Float32List(config.vocabSize * hiddenSize);
  for (final entry in vocab.entries) {
    final token = entry.key;
    final id = entry.value;
    final rowOffset = id * hiddenSize;

    for (var d = 0; d < hiddenSize; d++) {
      wordEmbData[rowOffset + d] = (rng.nextDouble() * 2.0 - 1.0) * 0.08;
    }

    final cat = tokenCategory[token];
    if (cat != null) {
      final blockStart = cat.index * 6;
      for (var j = 0; j < 6; j++) {
        final polarity = j.isEven ? 1.0 : -1.0;
        wordEmbData[rowOffset + blockStart + j] +=
            polarity * (1.8 + rng.nextDouble() * 0.25);
      }
    }

    for (final subEntry in subtopicTokens.entries) {
      if (subEntry.value.contains(token)) {
        final subStart = 24 + subEntry.key * 4;
        for (var j = 0; j < 4; j++) {
          final polarity = j.isEven ? 1.0 : -1.0;
          wordEmbData[rowOffset + subStart + j] +=
              polarity * (1.2 + rng.nextDouble() * 0.15);
        }
      }
    }
  }

  NDArray<Float32> randArray(List<int> shape, double scale) {
    final count = shape.fold<int>(1, (a, b) => a * b);
    final data = Float32List(count);
    for (var i = 0; i < count; i++) {
      data[i] = (rng.nextDouble() * 2.0 - 1.0) * scale;
    }
    return NDArray<Float32>.fromTypedData(data, shape, DType.float32);
  }

  NDArray<Float32> onesArray(int size) {
    final data = Float32List(size)..fillRange(0, size, 1.0);
    return NDArray<Float32>.fromTypedData(data, [size], DType.float32);
  }

  NDArray<Float32> zerosArray(int size) =>
      NDArray<Float32>.fromTypedData(Float32List(size), [size], DType.float32);

  var paramCount = 0;
  final bytes = NDArray.scope(() {
    final tensors = <String, NDArray<DTypeTag>>{
      'embeddings.word_embeddings.weight': NDArray<Float32>.fromTypedData(
        wordEmbData,
        [config.vocabSize, hiddenSize],
        DType.float32,
      ),
      'embeddings.position_embeddings.weight': randArray([
        config.maxPositionEmbeddings,
        hiddenSize,
      ], 0.03),
      'embeddings.token_type_embeddings.weight': randArray([
        config.typeVocabSize,
        hiddenSize,
      ], 0.01),
      'embeddings.LayerNorm.weight': onesArray(hiddenSize),
      'embeddings.LayerNorm.bias': zerosArray(hiddenSize),
    };

    for (var i = 0; i < config.numHiddenLayers; i++) {
      final p = 'encoder.layer.$i';
      tensors['$p.attention.self.query.weight'] = randArray([
        hiddenSize,
        hiddenSize,
      ], 0.06);
      tensors['$p.attention.self.query.bias'] = zerosArray(hiddenSize);
      tensors['$p.attention.self.key.weight'] = randArray([
        hiddenSize,
        hiddenSize,
      ], 0.06);
      tensors['$p.attention.self.key.bias'] = zerosArray(hiddenSize);
      tensors['$p.attention.self.value.weight'] = randArray([
        hiddenSize,
        hiddenSize,
      ], 0.06);
      tensors['$p.attention.self.value.bias'] = zerosArray(hiddenSize);
      tensors['$p.attention.output.dense.weight'] = randArray([
        hiddenSize,
        hiddenSize,
      ], 0.05);
      tensors['$p.attention.output.dense.bias'] = zerosArray(hiddenSize);
      tensors['$p.attention.output.LayerNorm.weight'] = onesArray(hiddenSize);
      tensors['$p.attention.output.LayerNorm.bias'] = zerosArray(hiddenSize);
      tensors['$p.intermediate.dense.weight'] = randArray([
        intermediateSize,
        hiddenSize,
      ], 0.06);
      tensors['$p.intermediate.dense.bias'] = zerosArray(intermediateSize);
      tensors['$p.output.dense.weight'] = randArray([
        hiddenSize,
        intermediateSize,
      ], 0.05);
      tensors['$p.output.dense.bias'] = zerosArray(hiddenSize);
      tensors['$p.output.LayerNorm.weight'] = onesArray(hiddenSize);
      tensors['$p.output.LayerNorm.bias'] = zerosArray(hiddenSize);
    }

    for (final tensor in tensors.values) {
      paramCount += tensor.size;
    }

    return SafetensorsFile.encode(
      tensors,
      metadata: <String, String>{
        'format': 'pt',
        'model': 'scientific_dart_synthetic_bert_2l',
      },
    );
  });

  return SyntheticBertBundle(
    config: config,
    safetensorsBytes: bytes,
    tokenizer: tokenizer,
    parameterCount: paramCount,
  );
}

bool _hasPrefixInVocab(String word, Map<String, int> vocab) {
  for (var split = word.length - 1; split >= 3; split--) {
    final prefix = word.substring(0, split);
    final suffix = '##${word.substring(split)}';
    if (vocab.containsKey(prefix) && vocab.containsKey(suffix)) {
      return true;
    }
  }
  return false;
}
