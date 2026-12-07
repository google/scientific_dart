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

import 'dart:convert';
import 'dart:typed_data';

import 'engine_types.dart';

/// Serializes a [CorpusDocument] to a JSON-compatible map.
Map<String, Object?> corpusDocumentToJson(CorpusDocument doc) =>
    <String, Object?>{
      'id': doc.id,
      'title': doc.title,
      'body': doc.body,
      'category': doc.category.name,
      'isUserAdded': doc.isUserAdded,
    };

/// Deserializes a [CorpusDocument] from a JSON map.
CorpusDocument corpusDocumentFromJson(Map<String, Object?> map) =>
    CorpusDocument(
      id: map['id']! as String,
      title: map['title']! as String,
      body: map['body']! as String,
      category: DocumentCategory.values.byName(map['category']! as String),
      isUserAdded: map['isUserAdded'] as bool? ?? false,
    );

/// Serializes a list of [CorpusDocument]s to JSON text.
String encodeCorpusDocuments(List<CorpusDocument> documents) =>
    jsonEncode(<Map<String, Object?>>[
      for (final doc in documents) corpusDocumentToJson(doc),
    ]);

/// Deserializes a list of [CorpusDocument]s from JSON text.
List<CorpusDocument> decodeCorpusDocuments(String rawJson) {
  final list = jsonDecode(rawJson) as List<Object?>;
  return <CorpusDocument>[
    for (final item in list)
      corpusDocumentFromJson(item! as Map<String, Object?>),
  ];
}

/// Serializes a [Point2D] to a JSON map.
Map<String, Object?> point2DToJson(Point2D point) => <String, Object?>{
  'x': point.x,
  'y': point.y,
};

/// Deserializes a [Point2D] from a JSON map.
Point2D point2DFromJson(Map<String, Object?> map) =>
    Point2D((map['x']! as num).toDouble(), (map['y']! as num).toDouble());

/// Serializes [EmbeddingMapData] to a JSON map.
Map<String, Object?> embeddingMapDataToJson(EmbeddingMapData mapData) =>
    <String, Object?>{
      'documents': <Map<String, Object?>>[
        for (final doc in mapData.documents) corpusDocumentToJson(doc),
      ],
      'docPoints': <Map<String, Object?>>[
        for (final pt in mapData.docPoints) point2DToJson(pt),
      ],
      'queryPoint': mapData.queryPoint == null
          ? null
          : point2DToJson(mapData.queryPoint!),
      'pc1VarianceRatio': mapData.pc1VarianceRatio,
      'pc2VarianceRatio': mapData.pc2VarianceRatio,
      'similarityMatrix': <double>[for (final v in mapData.similarityMatrix) v],
      'pcaLatencyMs': mapData.pcaLatencyMs,
    };

/// Deserializes [EmbeddingMapData] from a JSON map.
EmbeddingMapData embeddingMapDataFromJson(Map<String, Object?> map) {
  final docsRaw = map['documents']! as List<Object?>;
  final ptsRaw = map['docPoints']! as List<Object?>;
  final queryRaw = map['queryPoint'] as Map<String, Object?>?;
  final simRaw = map['similarityMatrix']! as List<Object?>;
  final simMatrix = Float32List(simRaw.length);
  for (var i = 0; i < simRaw.length; i++) {
    simMatrix[i] = (simRaw[i]! as num).toDouble();
  }
  return EmbeddingMapData(
    documents: <CorpusDocument>[
      for (final d in docsRaw)
        corpusDocumentFromJson(d! as Map<String, Object?>),
    ],
    docPoints: <Point2D>[
      for (final p in ptsRaw) point2DFromJson(p! as Map<String, Object?>),
    ],
    queryPoint: queryRaw == null ? null : point2DFromJson(queryRaw),
    pc1VarianceRatio: (map['pc1VarianceRatio']! as num).toDouble(),
    pc2VarianceRatio: (map['pc2VarianceRatio']! as num).toDouble(),
    similarityMatrix: simMatrix,
    pcaLatencyMs: (map['pcaLatencyMs']! as num).toDouble(),
  );
}

/// Serializes [EngineInitResult] to a JSON map.
Map<String, Object?> engineInitResultToJson(EngineInitResult result) =>
    <String, Object?>{
      'mode': result.mode.name,
      'documents': <Map<String, Object?>>[
        for (final doc in result.documents) corpusDocumentToJson(doc),
      ],
      'mapData': embeddingMapDataToJson(result.mapData),
      'initLatencyMs': result.initLatencyMs,
      'embeddingDim': result.embeddingDim,
      'layerCount': result.layerCount,
      'parameterCount': result.parameterCount,
      'modelLabel': result.modelLabel,
      'backendLabel': result.backendLabel,
    };

/// Deserializes [EngineInitResult] from a JSON map.
EngineInitResult engineInitResultFromJson(Map<String, Object?> map) {
  final docsRaw = map['documents']! as List<Object?>;
  return EngineInitResult(
    mode: EngineMode.values.byName(map['mode']! as String),
    documents: <CorpusDocument>[
      for (final d in docsRaw)
        corpusDocumentFromJson(d! as Map<String, Object?>),
    ],
    mapData: embeddingMapDataFromJson(map['mapData']! as Map<String, Object?>),
    initLatencyMs: (map['initLatencyMs']! as num).toDouble(),
    embeddingDim: (map['embeddingDim']! as num).toInt(),
    layerCount: (map['layerCount']! as num).toInt(),
    parameterCount: (map['parameterCount']! as num).toInt(),
    modelLabel: map['modelLabel']! as String,
    backendLabel: map['backendLabel']! as String,
  );
}

/// Serializes [SearchResponse] to a JSON map.
Map<String, Object?> searchResponseToJson(SearchResponse response) =>
    <String, Object?>{
      'query': response.query,
      'results': <Map<String, Object?>>[
        for (final r in response.results)
          <String, Object?>{
            'docIndex': r.docIndex,
            'document': corpusDocumentToJson(r.document),
            'score': r.score,
            'rank': r.rank,
          },
      ],
      'queryPoint': point2DToJson(response.queryPoint),
      'telemetry': <String, Object?>{
        'queryLatencyMs': response.telemetry.queryLatencyMs,
        'embedLatencyMs': response.telemetry.embedLatencyMs,
        'pcaLatencyMs': response.telemetry.pcaLatencyMs,
        'tokens': <Map<String, Object?>>[
          for (final t in response.telemetry.tokens)
            <String, Object?>{
              'text': t.text,
              'id': t.id,
              'isSpecial': t.isSpecial,
              'isContinuation': t.isContinuation,
            },
        ],
        'embeddingDim': response.telemetry.embeddingDim,
        'layerCount': response.telemetry.layerCount,
        'modelLabel': response.telemetry.modelLabel,
        'backendLabel': response.telemetry.backendLabel,
      },
    };

/// Deserializes [SearchResponse] from a JSON map.
SearchResponse searchResponseFromJson(Map<String, Object?> map) {
  final resultsRaw = map['results']! as List<Object?>;
  final telemetryMap = map['telemetry']! as Map<String, Object?>;
  final tokensRaw = telemetryMap['tokens']! as List<Object?>;
  return SearchResponse(
    query: map['query']! as String,
    results: <SearchResult>[
      for (final item in resultsRaw)
        () {
          final m = item! as Map<String, Object?>;
          return SearchResult(
            docIndex: (m['docIndex']! as num).toInt(),
            document: corpusDocumentFromJson(
              m['document']! as Map<String, Object?>,
            ),
            score: (m['score']! as num).toDouble(),
            rank: (m['rank']! as num).toInt(),
          );
        }(),
    ],
    queryPoint: point2DFromJson(map['queryPoint']! as Map<String, Object?>),
    telemetry: QueryTelemetry(
      queryLatencyMs: (telemetryMap['queryLatencyMs']! as num).toDouble(),
      embedLatencyMs: (telemetryMap['embedLatencyMs']! as num).toDouble(),
      pcaLatencyMs: (telemetryMap['pcaLatencyMs']! as num).toDouble(),
      tokens: <TokenInfo>[
        for (final t in tokensRaw)
          () {
            final m = t! as Map<String, Object?>;
            return TokenInfo(
              text: m['text']! as String,
              id: (m['id']! as num).toInt(),
              isSpecial: m['isSpecial']! as bool,
              isContinuation: m['isContinuation']! as bool,
            );
          }(),
      ],
      embeddingDim: (telemetryMap['embeddingDim']! as num).toInt(),
      layerCount: (telemetryMap['layerCount']! as num).toInt(),
      modelLabel: telemetryMap['modelLabel']! as String,
      backendLabel: telemetryMap['backendLabel']! as String,
    ),
  );
}

/// Serializes [AddDocumentResponse] to a JSON map.
Map<String, Object?> addDocumentResponseToJson(AddDocumentResponse response) =>
    <String, Object?>{
      'addedDocument': corpusDocumentToJson(response.addedDocument),
      'documents': <Map<String, Object?>>[
        for (final doc in response.documents) corpusDocumentToJson(doc),
      ],
      'mapData': embeddingMapDataToJson(response.mapData),
      'refreshedSearch': response.refreshedSearch == null
          ? null
          : searchResponseToJson(response.refreshedSearch!),
    };

/// Deserializes [AddDocumentResponse] from a JSON map.
AddDocumentResponse addDocumentResponseFromJson(Map<String, Object?> map) {
  final docsRaw = map['documents']! as List<Object?>;
  final refreshedRaw = map['refreshedSearch'] as Map<String, Object?>?;
  return AddDocumentResponse(
    addedDocument: corpusDocumentFromJson(
      map['addedDocument']! as Map<String, Object?>,
    ),
    documents: <CorpusDocument>[
      for (final d in docsRaw)
        corpusDocumentFromJson(d! as Map<String, Object?>),
    ],
    mapData: embeddingMapDataFromJson(map['mapData']! as Map<String, Object?>),
    refreshedSearch: refreshedRaw == null
        ? null
        : searchResponseFromJson(refreshedRaw),
  );
}
