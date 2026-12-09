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

import 'engine_types.dart';

/// Curated 24-note personal knowledge vault spanning 4 distinct everyday
/// categories (6 notes per category).
const List<CorpusDocument> showcaseCorpus = <CorpusDocument>[
  // Recipes & Cooking (6)
  CorpusDocument(
    id: 'sourdough-boule',
    title: 'Overnight Country Sourdough',
    body:
        'Autolyse bread flour with thirty percent whole wheat, fold four times '
        'over two hours, cold-proof overnight, and bake covered in a preheated '
        'cast-iron Dutch oven for a blistered crust.',
    category: DocumentCategory.recipesKitchen,
  ),
  CorpusDocument(
    id: 'ramen-broth',
    title: 'Rich Miso & Ginger Ramen Broth',
    body:
        'Saute grated ginger, garlic, and scallions in sesame oil before '
        'whisking in white miso paste, kombu dashi, and a splash of toasted '
        'chili crisp over springy noodles.',
    category: DocumentCategory.recipesKitchen,
  ),
  CorpusDocument(
    id: 'cacio-pepe',
    title: 'Weeknight Cacio e Pepe',
    body:
        'Toast coarsely cracked black peppercorns in olive oil, then emulsify '
        'finely grated Pecorino Romano with starchy pasta water off the heat '
        'for a glossy sauce.',
    category: DocumentCategory.recipesKitchen,
  ),
  CorpusDocument(
    id: 'pour-over-coffee',
    title: 'V60 Ethiopian Pour-Over Dial-In',
    body:
        'Grind light-roast washed beans medium-fine, bloom forty-five grams of '
        'ninety-three-degree water for forty seconds, and finish pouring by '
        'three minutes for bright jasmine notes.',
    category: DocumentCategory.recipesKitchen,
  ),
  CorpusDocument(
    id: 'crispy-tofu-stirfry',
    title: 'Crispy Peanut Chili Tofu Stir-Fry',
    body:
        'Press extra-firm tofu dry, toss in cornstarch, pan-sear until golden, '
        'and glaze with lime juice, roasted peanut butter, soy sauce, and '
        'charred broccolini.',
    category: DocumentCategory.recipesKitchen,
  ),
  CorpusDocument(
    id: 'cardamom-buns',
    title: 'Swedish Cardamom Knot Buns',
    body:
        'Enriched brioche dough twisted around freshly mortar-crushed green '
        'cardamom seeds, browned butter, and pearl sugar, baked until fragrant '
        'and pillowy.',
    category: DocumentCategory.recipesKitchen,
  ),

  // Travel & Outdoors (6)
  CorpusDocument(
    id: 'kyoto-autumn',
    title: 'Kyoto Temple Walk & Rail Pass Notes',
    body:
        'Take the early Shinkansen from Tokyo to Kyoto, walk the '
        'Philosopher\'s Path before tour buses arrive, and book a ryokan near '
        'Arashiyama for maple foliage.',
    category: DocumentCategory.travelOutdoors,
  ),
  CorpusDocument(
    id: 'norway-cabins',
    title: 'Jotunheimen Hut-to-Hut Packing List',
    body:
        'Pack merino base layers, shell jacket, blister tape, and DNT cabin '
        'key for four days crossing granite ridges and glacial lakes above the '
        'treeline.',
    category: DocumentCategory.travelOutdoors,
  ),
  CorpusDocument(
    id: 'lisbon-weekend',
    title: 'Lisbon Tram 28 & Alfama Rooftops',
    body:
        'Stay in Chiado, ride the ferry across the Tagus to Cacilhas for '
        'sunset seafood, and wander tiled alleyways down to the waterfront '
        'before catching the morning train to Sintra.',
    category: DocumentCategory.travelOutdoors,
  ),
  CorpusDocument(
    id: 'winter-bike-commute',
    title: 'Winter Bicycle Commuting Checklist',
    body:
        'Swap to wider puncture-resistant tires, recharge front dynamo lights, '
        'oil the drivetrain weekly after salted slush, and keep windproof '
        'lobster gloves by the hallway door.',
    category: DocumentCategory.travelOutdoors,
  ),
  CorpusDocument(
    id: 'dolomites-pass',
    title: 'Dolomites Autumn Road Trip Loop',
    body:
        'Drive over Passo Gardena and Passo Giau at sunrise, pause at Lago di '
        'Braies before midday crowds, and stay overnight in an alpine '
        'guesthouse in Ortisei.',
    category: DocumentCategory.travelOutdoors,
  ),
  CorpusDocument(
    id: 'carryon-checklist',
    title: 'International One-Bag Carry-On Kit',
    body:
        'Universal GaN USB-C travel adapter, passport scan in offline '
        'encrypted storage, noise-canceling earbuds, packable rain shell, and '
        'spare contacts in a thirty-liter backpack.',
    category: DocumentCategory.travelOutdoors,
  ),

  // Books & Learning (6)
  CorpusDocument(
    id: 'ddia-notes',
    title: 'Designing Data-Intensive Applications Takeaways',
    body:
        'Distinguish leader-based replication from consensus protocols, treat '
        'distributed clocks as unreliable intervals, and prefer append-only '
        'event logs for auditable state.',
    category: DocumentCategory.booksIdeas,
  ),
  CorpusDocument(
    id: 'memory-palace',
    title: 'Spaced Repetition & Active Recall Routine',
    body:
        'Convert dense chapter highlights into atomic question-answer '
        'flashcards, review ten minutes over morning coffee, and prune any '
        'card you fail three times in a row.',
    category: DocumentCategory.booksIdeas,
  ),
  CorpusDocument(
    id: 'urban-design',
    title: 'Walkable Streets & Third Places Essay',
    body:
        'Mixed-use ground floors, protected bicycle lanes, shaded benches, and '
        'neighborhood libraries turn passive commuter corridors into lively '
        'community spaces.',
    category: DocumentCategory.booksIdeas,
  ),
  CorpusDocument(
    id: 'jazz-harmony',
    title: 'Jazz Chord Voicings & Circle of Fifths',
    body:
        'Practice rootless ii-V-I shell voicings in all twelve keys, using '
        'guide-tone voice leading between the third and seventh to keep '
        'comping smooth.',
    category: DocumentCategory.booksIdeas,
  ),
  CorpusDocument(
    id: 'typography-rules',
    title: 'Practical Typography & Grid Proportions',
    body:
        'Keep body line lengths between fifty-five and seventy characters, '
        'pair generous line height with subtle weight contrast, and align '
        'captions to a consistent baseline grid.',
    category: DocumentCategory.booksIdeas,
  ),
  CorpusDocument(
    id: 'history-clocks',
    title: 'Longitude Prize & Marine Chronometers',
    body:
        'Eighteenth-century navigators could measure latitude from the stars, '
        'but solving ocean longitude required John Harrison\'s '
        'temperature-compensated pocket sea watch.',
    category: DocumentCategory.booksIdeas,
  ),

  // Home & Health (6)
  CorpusDocument(
    id: 'sleep-hygiene',
    title: 'Better Sleep & Evening Wind-Down Protocol',
    body:
        'Dim overhead screens ninety minutes before bed, keep the bedroom cool '
        'around eighteen degrees, stop caffeine after two in the afternoon, '
        'and wake at a consistent hour.',
    category: DocumentCategory.homeHealth,
  ),
  CorpusDocument(
    id: 'half-marathon-plan',
    title: 'Twelve-Week Half-Marathon Training Block',
    body:
        'Build aerobic base with three conversational easy runs per week, one '
        'threshold tempo session on Thursdays, and a gradual Sunday long run '
        'peaking at eighteen kilometers.',
    category: DocumentCategory.homeHealth,
  ),
  CorpusDocument(
    id: 'monstera-care',
    title: 'Houseplant Repotting & Monstera Light Guide',
    body:
        'Place split-leaf plants near bright indirect east windows, water only '
        'when the top two inches of chunky bark-perlite soil feel dry, and '
        'wipe dusty leaves monthly.',
    category: DocumentCategory.homeHealth,
  ),
  CorpusDocument(
    id: 'espresso-descaling',
    title: 'Home Appliance & Espresso Machine Maintenance',
    body:
        'Backflush the group head weekly with blind basket detergent, descale '
        'the boiler with citric acid every ninety days, and replace the water '
        'filter cartridge twice a year.',
    category: DocumentCategory.homeHealth,
  ),
  CorpusDocument(
    id: 'ergonomic-desk',
    title: 'Standing Desk & Wrist Ergonomics Setup',
    body:
        'Position the top bezel of the monitor at eye level, keep elbows bent '
        'at ninety degrees on a split mechanical keyboard, and alternate '
        'sitting and standing every forty-five minutes.',
    category: DocumentCategory.homeHealth,
  ),
  CorpusDocument(
    id: 'rainy-day-budget',
    title: 'Emergency Fund & Monthly Expense Audit',
    body:
        'Keep six months of rent, groceries, and utility bills in a liquid '
        'high-yield savings account, automate index transfers on payday, and '
        'cancel unused annual subscriptions.',
    category: DocumentCategory.homeHealth,
  ),
];

/// Five curated zero-keyword-overlap queries demonstrating true neural
/// semantic retrieval across the personal notes vault.
///
/// Every query shares zero content words or 3+-character stems with its `#1`
/// target note (`expectedDocId`), verified on real `all-MiniLM-L6-v2` weights.
const List<CuratedQuery> showcaseQueries = <CuratedQuery>[
  CuratedQuery(
    query: 'restless insomnia staring at the ceiling late at night',
    shortLabel: 'Insomnia at night',
    expectedCategory: DocumentCategory.homeHealth,
    expectedDocId: 'sleep-hygiene',
  ),
  CuratedQuery(
    query: 'warm comforting soup with Asian flavors',
    shortLabel: 'Comforting soup',
    expectedCategory: DocumentCategory.recipesKitchen,
    expectedDocId: 'ramen-broth',
  ),
  CuratedQuery(
    query: 'essential luggage for flying light overseas',
    shortLabel: 'Light air travel',
    expectedCategory: DocumentCategory.travelOutdoors,
    expectedDocId: 'carryon-checklist',
  ),
  CuratedQuery(
    query: 'how to remember what I read long term',
    shortLabel: 'Remember reading',
    expectedCategory: DocumentCategory.booksIdeas,
    expectedDocId: 'memory-palace',
  ),
  CuratedQuery(
    query: 'hand fatigue and shoulder stiffness working at a computer',
    shortLabel: 'Desk posture pain',
    expectedCategory: DocumentCategory.homeHealth,
    expectedDocId: 'ergonomic-desk',
  ),
];
