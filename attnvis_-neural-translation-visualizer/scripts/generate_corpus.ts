import fs from 'fs';
import path from 'path';

interface SubjectEntry {
  en: string;
  fr: string;
  person: '1s' | '2s' | '3s' | '1p' | '2p' | '3p';
  gender: 'm' | 'f';
  plural: boolean;
}

interface NounEntry {
  en: string;
  enPl: string;
  fr: string;
  frPl: string;
  gender: 'm' | 'f';
  startsVowel: boolean;
  category: 'readable' | 'edible' | 'wearable' | 'place' | 'object' | 'animate';
}

interface AdjEntry {
  en: string;
  frMs: string;
  frFs: string;
  frMp: string;
  frFp: string;
  beforeNoun: boolean;
}

interface VerbEntry {
  enBase: string;
  en3s: string;
  enPast: string;
  fr1s: string;
  fr2s: string;
  fr3s: string;
  fr1p: string;
  fr2p: string;
  fr3p: string;
  frInf: string;
  frPastPart: string;
  elide?: boolean;
  objCategory: NounEntry['category'][];
  takesPrep?: { en: string; fr: string };
}

interface PrepPlace {
  en: string;
  fr: string;
}

interface TimeAdv {
  en: string;
  fr: string;
}

const PRONOUN_SUBJECTS: SubjectEntry[] = [
  { en: 'I', fr: 'je', person: '1s', gender: 'm', plural: false },
  { en: 'you', fr: 'tu', person: '2s', gender: 'm', plural: false },
  { en: 'he', fr: 'il', person: '3s', gender: 'm', plural: false },
  { en: 'she', fr: 'elle', person: '3s', gender: 'f', plural: false },
  { en: 'we', fr: 'nous', person: '1p', gender: 'm', plural: true },
  { en: 'they', fr: 'ils', person: '3p', gender: 'm', plural: true },
];

const NOUN_SUBJECTS: {
  en: string;
  fr: string;
  gender: 'm' | 'f';
  startsVowel: boolean;
  person: '3s' | '3p';
  plural: boolean;
}[] = [
  { en: 'the student', fr: "l'étudiant", gender: 'm', startsVowel: true, person: '3s', plural: false },
  { en: 'the teacher', fr: 'le professeur', gender: 'm', startsVowel: false, person: '3s', plural: false },
  { en: 'the scientist', fr: 'le scientifique', gender: 'm', startsVowel: false, person: '3s', plural: false },
  { en: 'the engineer', fr: "l'ingénieur", gender: 'm', startsVowel: true, person: '3s', plural: false },
  { en: 'the artist', fr: "l'artiste", gender: 'f', startsVowel: true, person: '3s', plural: false },
  { en: 'the doctor', fr: 'le médecin', gender: 'm', startsVowel: false, person: '3s', plural: false },
  { en: 'the cat', fr: 'le chat', gender: 'm', startsVowel: false, person: '3s', plural: false },
  { en: 'the dog', fr: 'le chien', gender: 'm', startsVowel: false, person: '3s', plural: false },
  { en: 'the woman', fr: 'la femme', gender: 'f', startsVowel: false, person: '3s', plural: false },
  { en: 'the man', fr: "l'homme", gender: 'm', startsVowel: true, person: '3s', plural: false },
  { en: 'the child', fr: "l'enfant", gender: 'm', startsVowel: true, person: '3s', plural: false },
  { en: 'my friend', fr: 'mon ami', gender: 'm', startsVowel: true, person: '3s', plural: false },
  { en: 'my sister', fr: 'ma sœur', gender: 'f', startsVowel: false, person: '3s', plural: false },
  { en: 'my brother', fr: 'mon frère', gender: 'm', startsVowel: false, person: '3s', plural: false },
  { en: 'the students', fr: 'les étudiants', gender: 'm', startsVowel: false, person: '3p', plural: true },
  { en: 'the researchers', fr: 'les chercheurs', gender: 'm', startsVowel: false, person: '3p', plural: true },
];

const OBJECT_NOUNS: NounEntry[] = [
  { en: 'book', enPl: 'books', fr: 'livre', frPl: 'livres', gender: 'm', startsVowel: false, category: 'readable' },
  { en: 'letter', enPl: 'letters', fr: 'lettre', frPl: 'lettres', gender: 'f', startsVowel: false, category: 'readable' },
  { en: 'article', enPl: 'articles', fr: 'article', frPl: 'articles', gender: 'm', startsVowel: true, category: 'readable' },
  { en: 'report', enPl: 'reports', fr: 'rapport', frPl: 'rapports', gender: 'm', startsVowel: false, category: 'readable' },
  { en: 'story', enPl: 'stories', fr: 'histoire', frPl: 'histoires', gender: 'f', startsVowel: true, category: 'readable' },
  { en: 'message', enPl: 'messages', fr: 'message', frPl: 'messages', gender: 'm', startsVowel: false, category: 'readable' },
  { en: 'apple', enPl: 'apples', fr: 'pomme', frPl: 'pommes', gender: 'f', startsVowel: false, category: 'edible' },
  { en: 'bread', enPl: 'breads', fr: 'pain', frPl: 'pains', gender: 'm', startsVowel: false, category: 'edible' },
  { en: 'coffee', enPl: 'coffees', fr: 'café', frPl: 'cafés', gender: 'm', startsVowel: false, category: 'edible' },
  { en: 'tea', enPl: 'teas', fr: 'thé', frPl: 'thés', gender: 'm', startsVowel: false, category: 'edible' },
  { en: 'cake', enPl: 'cakes', fr: 'gâteau', frPl: 'gâteaux', gender: 'm', startsVowel: false, category: 'edible' },
  { en: 'soup', enPl: 'soups', fr: 'soupe', frPl: 'soupes', gender: 'f', startsVowel: false, category: 'edible' },
  { en: 'house', enPl: 'houses', fr: 'maison', frPl: 'maisons', gender: 'f', startsVowel: false, category: 'place' },
  { en: 'garden', enPl: 'gardens', fr: 'jardin', frPl: 'jardins', gender: 'm', startsVowel: false, category: 'place' },
  { en: 'library', enPl: 'libraries', fr: 'bibliothèque', frPl: 'bibliothèques', gender: 'f', startsVowel: false, category: 'place' },
  { en: 'museum', enPl: 'museums', fr: 'musée', frPl: 'musées', gender: 'm', startsVowel: false, category: 'place' },
  { en: 'station', enPl: 'stations', fr: 'gare', frPl: 'gares', gender: 'f', startsVowel: false, category: 'place' },
  { en: 'office', enPl: 'offices', fr: 'bureau', frPl: 'bureaux', gender: 'm', startsVowel: false, category: 'place' },
  { en: 'school', enPl: 'schools', fr: 'école', frPl: 'écoles', gender: 'f', startsVowel: true, category: 'place' },
  { en: 'car', enPl: 'cars', fr: 'voiture', frPl: 'voitures', gender: 'f', startsVowel: false, category: 'object' },
  { en: 'train', enPl: 'trains', fr: 'train', frPl: 'trains', gender: 'm', startsVowel: false, category: 'object' },
  { en: 'computer', enPl: 'computers', fr: 'ordinateur', frPl: 'ordinateurs', gender: 'm', startsVowel: true, category: 'object' },
  { en: 'camera', enPl: 'cameras', fr: 'caméra', frPl: 'caméras', gender: 'f', startsVowel: false, category: 'object' },
  { en: 'guitar', enPl: 'guitars', fr: 'guitare', frPl: 'guitares', gender: 'f', startsVowel: false, category: 'object' },
  { en: 'key', enPl: 'keys', fr: 'clé', frPl: 'clés', gender: 'f', startsVowel: false, category: 'object' },
  { en: 'model', enPl: 'models', fr: 'modèle', frPl: 'modèles', gender: 'm', startsVowel: false, category: 'object' },
  { en: 'system', enPl: 'systems', fr: 'système', frPl: 'systèmes', gender: 'm', startsVowel: false, category: 'object' },
  { en: 'network', enPl: 'networks', fr: 'réseau', frPl: 'réseaux', gender: 'm', startsVowel: false, category: 'object' },
  { en: 'sentence', enPl: 'sentences', fr: 'phrase', frPl: 'phrases', gender: 'f', startsVowel: false, category: 'readable' },
  { en: 'word', enPl: 'words', fr: 'mot', frPl: 'mots', gender: 'm', startsVowel: false, category: 'readable' },
  { en: 'coat', enPl: 'coats', fr: 'manteau', frPl: 'manteaux', gender: 'm', startsVowel: false, category: 'wearable' },
  { en: 'hat', enPl: 'hats', fr: 'chapeau', frPl: 'chapeaux', gender: 'm', startsVowel: false, category: 'wearable' },
  { en: 'shirt', enPl: 'shirts', fr: 'chemise', frPl: 'chemises', gender: 'f', startsVowel: false, category: 'wearable' },
  { en: 'flower', enPl: 'flowers', fr: 'fleur', frPl: 'fleurs', gender: 'f', startsVowel: false, category: 'object' },
  { en: 'bird', enPl: 'birds', fr: 'oiseau', frPl: 'oiseaux', gender: 'm', startsVowel: true, category: 'animate' },
  { en: 'horse', enPl: 'horses', fr: 'cheval', frPl: 'chevaux', gender: 'm', startsVowel: false, category: 'animate' },
];

const ADJECTIVES: AdjEntry[] = [
  { en: 'red', frMs: 'rouge', frFs: 'rouge', frMp: 'rouges', frFp: 'rouges', beforeNoun: false },
  { en: 'blue', frMs: 'bleu', frFs: 'bleue', frMp: 'bleus', frFp: 'bleues', beforeNoun: false },
  { en: 'green', frMs: 'vert', frFs: 'verte', frMp: 'verts', frFp: 'vertes', beforeNoun: false },
  { en: 'black', frMs: 'noir', frFs: 'noire', frMp: 'noirs', frFp: 'noires', beforeNoun: false },
  { en: 'white', frMs: 'blanc', frFs: 'blanche', frMp: 'blancs', frFp: 'blanches', beforeNoun: false },
  { en: 'yellow', frMs: 'jaune', frFs: 'jaune', frMp: 'jaunes', frFp: 'jaunes', beforeNoun: false },
  { en: 'new', frMs: 'nouveau', frFs: 'nouvelle', frMp: 'nouveaux', frFp: 'nouvelles', beforeNoun: true },
  { en: 'old', frMs: 'vieux', frFs: 'vieille', frMp: 'vieux', frFp: 'vieilles', beforeNoun: true },
  { en: 'big', frMs: 'grand', frFs: 'grande', frMp: 'grands', frFp: 'grandes', beforeNoun: true },
  { en: 'small', frMs: 'petit', frFs: 'petite', frMp: 'petits', frFp: 'petites', beforeNoun: true },
  { en: 'good', frMs: 'bon', frFs: 'bonne', frMp: 'bons', frFp: 'bonnes', beforeNoun: true },
  { en: 'beautiful', frMs: 'beau', frFs: 'belle', frMp: 'beaux', frFp: 'belles', beforeNoun: true },
  { en: 'interesting', frMs: 'intéressant', frFs: 'intéressante', frMp: 'intéressants', frFp: 'intéressantes', beforeNoun: false },
  { en: 'important', frMs: 'important', frFs: 'importante', frMp: 'importants', frFp: 'importantes', beforeNoun: false },
  { en: 'simple', frMs: 'simple', frFs: 'simple', frMp: 'simples', frFp: 'simples', beforeNoun: false },
  { en: 'complex', frMs: 'complexe', frFs: 'complexe', frMp: 'complexes', frFp: 'complexes', beforeNoun: false },
  { en: 'fast', frMs: 'rapide', frFs: 'rapide', frMp: 'rapides', frFp: 'rapides', beforeNoun: false },
  { en: 'quiet', frMs: 'calme', frFs: 'calme', frMp: 'calmes', frFp: 'calmes', beforeNoun: false },
  { en: 'warm', frMs: 'chaud', frFs: 'chaude', frMp: 'chauds', frFp: 'chaudes', beforeNoun: false },
  { en: 'cold', frMs: 'froid', frFs: 'froide', frMp: 'froids', frFp: 'froides', beforeNoun: false },
  { en: 'modern', frMs: 'moderne', frFs: 'moderne', frMp: 'modernes', frFp: 'modernes', beforeNoun: false },
];

const VERBS: VerbEntry[] = [
  {
    enBase: 'read', en3s: 'reads', enPast: 'read',
    fr1s: 'lis', fr2s: 'lis', fr3s: 'lit', fr1p: 'lisons', fr2p: 'lisez', fr3p: 'lisent',
    frInf: 'lire', frPastPart: 'lu',
    objCategory: ['readable'],
  },
  {
    enBase: 'write', en3s: 'writes', enPast: 'wrote',
    fr1s: 'écris', fr2s: 'écris', fr3s: 'écrit', fr1p: 'écrivons', fr2p: 'écrivez', fr3p: 'écrivent',
    frInf: 'écrire', frPastPart: 'écrit', elide: true,
    objCategory: ['readable'],
  },
  {
    enBase: 'translate', en3s: 'translates', enPast: 'translated',
    fr1s: 'traduis', fr2s: 'traduis', fr3s: 'traduit', fr1p: 'traduisons', fr2p: 'traduisez', fr3p: 'traduisent',
    frInf: 'traduire', frPastPart: 'traduit',
    objCategory: ['readable'],
  },
  {
    enBase: 'understand', en3s: 'understands', enPast: 'understood',
    fr1s: 'comprends', fr2s: 'comprends', fr3s: 'comprend', fr1p: 'comprenons', fr2p: 'comprenez', fr3p: 'comprennent',
    frInf: 'comprendre', frPastPart: 'compris',
    objCategory: ['readable', 'object'],
  },
  {
    enBase: 'eat', en3s: 'eats', enPast: 'ate',
    fr1s: 'mange', fr2s: 'manges', fr3s: 'mange', fr1p: 'mangeons', fr2p: 'mangez', fr3p: 'mangent',
    frInf: 'manger', frPastPart: 'mangé',
    objCategory: ['edible'],
  },
  {
    enBase: 'drink', en3s: 'drinks', enPast: 'drank',
    fr1s: 'bois', fr2s: 'bois', fr3s: 'boit', fr1p: 'buvons', fr2p: 'buvez', fr3p: 'boivent',
    frInf: 'boire', frPastPart: 'bu',
    objCategory: ['edible'],
  },
  {
    enBase: 'like', en3s: 'likes', enPast: 'liked',
    fr1s: 'aime', fr2s: 'aimes', fr3s: 'aime', fr1p: 'aimons', fr2p: 'aimez', fr3p: 'aiment',
    frInf: 'aimer', frPastPart: 'aimé', elide: true,
    objCategory: ['readable', 'edible', 'place', 'object', 'wearable'],
  },
  {
    enBase: 'see', en3s: 'sees', enPast: 'saw',
    fr1s: 'vois', fr2s: 'vois', fr3s: 'voit', fr1p: 'voyons', fr2p: 'voyez', fr3p: 'voient',
    frInf: 'voir', frPastPart: 'vu',
    objCategory: ['place', 'object', 'animate', 'wearable'],
  },
  {
    enBase: 'buy', en3s: 'buys', enPast: 'bought',
    fr1s: 'achète', fr2s: 'achètes', fr3s: 'achète', fr1p: 'achetons', fr2p: 'achetez', fr3p: 'achètent',
    frInf: 'acheter', frPastPart: 'acheté', elide: true,
    objCategory: ['readable', 'edible', 'object', 'wearable'],
  },
  {
    enBase: 'build', en3s: 'builds', enPast: 'built',
    fr1s: 'construis', fr2s: 'construis', fr3s: 'construit', fr1p: 'construisons', fr2p: 'construisez', fr3p: 'construisent',
    frInf: 'construire', frPastPart: 'construit',
    objCategory: ['place', 'object'],
  },
  {
    enBase: 'analyze', en3s: 'analyzes', enPast: 'analyzed',
    fr1s: 'analyse', fr2s: 'analyses', fr3s: 'analyse', fr1p: 'analysons', fr2p: 'analysez', fr3p: 'analysent',
    frInf: 'analyser', frPastPart: 'analysé', elide: true,
    objCategory: ['readable', 'object'],
  },
  {
    enBase: 'find', en3s: 'finds', enPast: 'found',
    fr1s: 'trouve', fr2s: 'trouves', fr3s: 'trouve', fr1p: 'trouvons', fr2p: 'trouvez', fr3p: 'trouvent',
    frInf: 'trouver', frPastPart: 'trouvé',
    objCategory: ['object', 'place', 'readable', 'wearable'],
  },
  {
    enBase: 'wear', en3s: 'wears', enPast: 'wore',
    fr1s: 'porte', fr2s: 'portes', fr3s: 'porte', fr1p: 'portons', fr2p: 'portez', fr3p: 'portent',
    frInf: 'porter', frPastPart: 'porté',
    objCategory: ['wearable'],
  },
  {
    enBase: 'visit', en3s: 'visits', enPast: 'visited',
    fr1s: 'visite', fr2s: 'visites', fr3s: 'visite', fr1p: 'visitons', fr2p: 'visitez', fr3p: 'visitent',
    frInf: 'visiter', frPastPart: 'visité',
    objCategory: ['place'],
  },
];

const PLACES: PrepPlace[] = [
  { en: 'in the garden', fr: 'dans le jardin' },
  { en: 'in the library', fr: 'dans la bibliothèque' },
  { en: 'in the laboratory', fr: 'dans le laboratoire' },
  { en: 'in the kitchen', fr: 'dans la cuisine' },
  { en: 'in the city', fr: 'en ville' },
  { en: 'at the station', fr: 'à la gare' },
  { en: 'at school', fr: "à l'école" },
  { en: 'at home', fr: 'à la maison' },
  { en: 'near the river', fr: 'près de la rivière' },
  { en: 'on the table', fr: 'sur la table' },
  { en: 'under the tree', fr: "sous l'arbre" },
  { en: 'inside the museum', fr: 'dans le musée' },
];

const TIMES: TimeAdv[] = [
  { en: 'today', fr: "aujourd'hui" },
  { en: 'tomorrow', fr: 'demain' },
  { en: 'this morning', fr: 'ce matin' },
  { en: 'this evening', fr: 'ce soir' },
  { en: 'every day', fr: 'tous les jours' },
  { en: 'often', fr: 'souvent' },
  { en: 'always', fr: 'toujours' },
  { en: 'quietly', fr: 'calmement' },
  { en: 'quickly', fr: 'rapidement' },
  { en: 'carefully', fr: 'attentivement' },
];

const CURATED_PAIRS: [string, string][] = [
  ['hello how are you ?', 'bonjour comment allez-vous ?'],
  ['good morning my friend .', 'bonjour mon ami .'],
  ['thank you very much .', 'merci beaucoup .'],
  ['where is the train station ?', 'où est la gare ?'],
  ['do you speak french ?', 'parlez-vous français ?'],
  ['i speak a little french .', 'je parle un peu français .'],
  ['i do not understand this sentence .', 'je ne comprends pas cette phrase .'],
  ['the neural network translates the sentence .', 'le réseau neuronal traduit la phrase .'],
  ['attention connects words across the sentence .', "l'attention relie les mots dans la phrase ."],
  ['the model reads every word carefully .', 'le modèle lit chaque mot attentivement .'],
  ['she reads a red book in the garden .', 'elle lit un livre rouge dans le jardin .'],
  ['the big black cat sleeps on the mat .', 'le grand chat noir dort sur le tapis .'],
  ['we are going to the library tomorrow morning .', 'nous allons à la bibliothèque demain matin .'],
  ['it is very cold today .', "il fait très froid aujourd'hui ."],
  ['it is warm in the garden .', 'il fait chaud dans le jardin .'],
  ['the student who reads the book learns quickly .', "l'étudiant qui lit le livre apprend rapidement ."],
  ['he does not like cold coffee .', "il n'aime pas le café froid ."],
  ['why did she write this letter ?', 'pourquoi a-t-elle écrit cette lettre ?'],
  ['what time is the train arriving ?', 'à quelle heure arrive le train ?'],
  ['the scientist analyzes the new system .', 'le scientifique analyse le nouveau système .'],
  ['the engineers build a fast model .', 'les ingénieurs construisent un modèle rapide .'],
  ['this blue house is very old .', 'cette maison bleue est très vieille .'],
  ['my sister wears a white coat .', 'ma sœur porte un manteau blanc .'],
  ['they eat fresh bread every morning .', 'ils mangent du pain frais chaque matin .'],
  ['the bird sings in the green tree .', "l'oiseau chante dans l'arbre vert ."],
];

function formatFrenchArticleNoun(
  noun: NounEntry,
  definite: boolean,
  plural: boolean,
  adj?: AdjEntry
): { en: string; fr: string } {
  const enNoun = plural ? noun.enPl : noun.en;
  const frNoun = plural ? noun.frPl : noun.fr;

  let enDet = definite ? 'the' : plural ? 'some' : /^[aeiou]/i.test(adj ? adj.en : enNoun) ? 'an' : 'a';
  if (!definite && plural) enDet = 'some';

  let enPhrase = adj ? `${enDet} ${adj.en} ${enNoun}` : `${enDet} ${enNoun}`;

  let frAdj = '';
  if (adj) {
    if (plural) {
      frAdj = noun.gender === 'f' ? adj.frFp : adj.frMp;
    } else {
      frAdj = noun.gender === 'f' ? adj.frFs : adj.frMs;
    }
  }

  let frDet = '';
  if (definite) {
    if (plural) {
      frDet = 'les';
    } else if (!adj?.beforeNoun && noun.startsVowel) {
      frDet = "l'";
    } else if (adj?.beforeNoun && /^[aeiouh]/i.test(frAdj)) {
      frDet = "l'";
    } else {
      frDet = noun.gender === 'f' ? 'la' : 'le';
    }
  } else {
    if (plural) {
      frDet = adj?.beforeNoun ? 'de' : 'des';
    } else {
      frDet = noun.gender === 'f' ? 'une' : 'un';
    }
  }

  let frCore = '';
  if (adj) {
    if (adj.beforeNoun) {
      frCore = `${frAdj} ${frNoun}`;
    } else {
      frCore = `${frNoun} ${frAdj}`;
    }
  } else {
    frCore = frNoun;
  }

  const frPhrase = frDet === "l'" ? `l'${frCore}` : `${frDet} ${frCore}`;
  return { en: enPhrase, fr: frPhrase };
}

function conjugatePresent(verb: VerbEntry, person: SubjectEntry['person']): string {
  switch (person) {
    case '1s': return verb.fr1s;
    case '2s': return verb.fr2s;
    case '3s': return verb.fr3s;
    case '1p': return verb.fr1p;
    case '2p': return verb.fr2p;
    case '3p': return verb.fr3p;
  }
}

function conjugateAvoir(person: SubjectEntry['person']): string {
  switch (person) {
    case '1s': return 'ai';
    case '2s': return 'as';
    case '3s': return 'a';
    case '1p': return 'avons';
    case '2p': return 'avez';
    case '3p': return 'ont';
  }
}

function conjugateAller(person: SubjectEntry['person']): string {
  switch (person) {
    case '1s': return 'vais';
    case '2s': return 'vas';
    case '3s': return 'va';
    case '1p': return 'allons';
    case '2p': return 'allez';
    case '3p': return 'vont';
  }
}

function formatFrSubjectVerb(frSubj: string, frVerb: string): string {
  if (frSubj === 'je' && /^[aeiouéèêàh]/i.test(frVerb)) {
    return `j'${frVerb}`;
  }
  return `${frSubj} ${frVerb}`;
}

function formatFrNegVerb(frSubj: string, frVerb: string): string {
  const ne = /^[aeiouéèêàh]/i.test(frVerb) ? "n'" : 'ne ';
  return `${frSubj} ${ne}${frVerb} pas`;
}

// Deterministic PRNG so corpus generation is 100% reproducible
function createRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function pick<T>(arr: T[], rng: () => number): T {
  return arr[Math.floor(rng() * arr.length)];
}

function main() {
  const rng = createRng(421337);
  const pairs = new Map<string, string>();

  for (const [en, fr] of CURATED_PAIRS) {
    pairs.set(en.toLowerCase(), fr.toLowerCase());
  }

  const allSubjects: SubjectEntry[] = [
    ...PRONOUN_SUBJECTS,
    ...NOUN_SUBJECTS.map((n) => ({
      en: n.en,
      fr: n.fr,
      person: n.person,
      gender: n.gender,
      plural: n.plural,
    })),
  ];

  // Generate 12,500+ diverse parallel sentence pairs across multiple syntactic constructions
  let attempts = 0;
  while (pairs.size < 12500 && attempts < 200000) {
    attempts++;
    const template = rng();
    const subj = pick(allSubjects, rng);
    const verb = pick(VERBS, rng);
    const matchingNouns = OBJECT_NOUNS.filter((n) => verb.objCategory.includes(n.category));
    const noun = pick(matchingNouns, rng);
    const useAdj = rng() < 0.65;
    const adj = useAdj ? pick(ADJECTIVES, rng) : undefined;
    const definite = rng() < 0.55;
    const plural = rng() < 0.28;
    const obj = formatFrenchArticleNoun(noun, definite, plural, adj);

    const enSubjVerbPres = subj.person === '3s' ? `${subj.en} ${verb.en3s}` : `${subj.en} ${verb.enBase}`;
    const frVerbPres = conjugatePresent(verb, subj.person);

    let en = '';
    let fr = '';

    if (template < 0.25) {
      // Template 1: Simple Declarative + optional Place/Time
      const addPlace = rng() < 0.45;
      const addTime = rng() < 0.35;
      const place = addPlace ? pick(PLACES, rng) : null;
      const time = addTime ? pick(TIMES, rng) : null;
      en = `${enSubjVerbPres} ${obj.en}${place ? ' ' + place.en : ''}${time ? ' ' + time.en : ''} .`;
      fr = `${formatFrSubjectVerb(subj.fr, frVerbPres)} ${obj.fr}${place ? ' ' + place.fr : ''}${time ? ' ' + time.fr : ''} .`;
    } else if (template < 0.45) {
      // Template 2: Negation (tests split attention on "do not" -> "ne ... pas")
      const doAux = subj.person === '3s' ? 'does not' : 'do not';
      const addPlace = rng() < 0.35;
      const place = addPlace ? pick(PLACES, rng) : null;
      en = `${subj.en} ${doAux} ${verb.enBase} ${obj.en}${place ? ' ' + place.en : ''} .`;
      fr = `${formatFrNegVerb(subj.fr, frVerbPres)} ${obj.fr}${place ? ' ' + place.fr : ''} .`;
    } else if (template < 0.62) {
      // Template 3: Past tense (Passé Composé)
      const time = rng() < 0.5 ? pick(TIMES.filter((t) => t.en !== 'tomorrow'), rng) : null;
      en = `${subj.en} ${verb.enPast} ${obj.en}${time ? ' ' + time.en : ''} .`;
      const avoir = conjugateAvoir(subj.person);
      fr = `${formatFrSubjectVerb(subj.fr, avoir)} ${verb.frPastPart} ${obj.fr}${time ? ' ' + time.fr : ''} .`;
    } else if (template < 0.76) {
      // Template 4: Near Future ("is going to" -> "va + inf")
      const enBe =
        subj.person === '1s'
          ? 'am'
          : subj.person === '2s' || subj.plural
          ? 'are'
          : 'is';
      const time = rng() < 0.4 ? pick(TIMES, rng) : null;
      en = `${subj.en} ${enBe} going to ${verb.enBase} ${obj.en}${time ? ' ' + time.en : ''} .`;
      const aller = conjugateAller(subj.person);
      fr = `${subj.fr} ${aller} ${verb.frInf} ${obj.fr}${time ? ' ' + time.fr : ''} .`;
    } else if (template < 0.88) {
      // Template 5: Interrogatives (questions with "do/does", "where", "why", "when")
      const qType = rng();
      if (qType < 0.4) {
        const doAux = subj.person === '3s' ? 'does' : 'do';
        en = `${doAux} ${subj.en} ${verb.enBase} ${obj.en} ?`;
        fr = `est-ce que ${formatFrSubjectVerb(subj.fr, frVerbPres)} ${obj.fr} ?`;
      } else if (qType < 0.7) {
        const qWord = pick(
          [
            { en: 'where', fr: 'où' },
            { en: 'why', fr: 'pourquoi' },
            { en: 'when', fr: 'quand' },
          ],
          rng
        );
        const doAux = subj.person === '3s' ? 'does' : 'do';
        en = `${qWord.en} ${doAux} ${subj.en} ${verb.enBase} ${obj.en} ?`;
        fr = `${qWord.fr} est-ce que ${formatFrSubjectVerb(subj.fr, frVerbPres)} ${obj.fr} ?`;
      } else {
        const place = pick(PLACES, rng);
        en = `where is ${obj.en} ?`;
        fr = `où est ${obj.fr} ?`;
        if (rng() < 0.5) {
          en = `${obj.en} is ${place.en} .`;
          fr = `${obj.fr} est ${place.fr} .`;
        }
      }
    } else {
      // Template 6: Predicative adjective sentence ("the red car is fast" / "the old house is quiet")
      const predAdj = pick(ADJECTIVES, rng);
      const frPredAdj = plural
        ? noun.gender === 'f'
          ? predAdj.frFp
          : predAdj.frMp
        : noun.gender === 'f'
        ? predAdj.frFs
        : predAdj.frMs;
      const enVerbBe = plural ? 'are' : 'is';
      const frVerbBe = plural ? 'sont' : 'est';
      const neg = rng() < 0.25;
      if (neg) {
        en = `${obj.en} ${enVerbBe} not ${predAdj.en} .`;
        fr = `${obj.fr} ${plural ? 'ne sont' : "n'est"} pas ${frPredAdj} .`;
      } else {
        en = `${obj.en} ${enVerbBe} ${predAdj.en} .`;
        fr = `${obj.fr} ${frVerbBe} ${frPredAdj} .`;
      }
    }

    en = en.toLowerCase().replace(/\s+/g, ' ').trim();
    fr = fr.toLowerCase().replace(/\s+/g, ' ').trim();

    if (!pairs.has(en)) {
      pairs.set(en, fr);
    }
  }

  const outDir = path.resolve(process.cwd(), 'data');
  fs.mkdirSync(outDir, { recursive: true });
  const tsvLines: string[] = [];
  for (const [en, fr] of pairs.entries()) {
    tsvLines.push(`${en}\t${fr}`);
  }

  const outPath = path.join(outDir, 'corpus.tsv');
  fs.writeFileSync(outPath, tsvLines.join('\n') + '\n', 'utf8');
  console.log(`Generated ${pairs.size} unique English-French sentence pairs -> ${outPath}`);
}

main();
