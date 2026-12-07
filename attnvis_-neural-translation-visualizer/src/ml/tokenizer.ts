export const PAD_TOKEN = '<pad>';
export const SOS_TOKEN = '<sos>';
export const EOS_TOKEN = '<eos>';
export const UNK_TOKEN = '<unk>';

export const PAD_ID = 0;
export const SOS_ID = 1;
export const EOS_ID = 2;
export const UNK_ID = 3;

export interface Vocabulary {
  tokenToId: Record<string, number>;
  idToToken: string[];
  size: number;
}

/**
 * Cleanly tokenizes English or French text into lowercase word & punctuation tokens.
 * Splits French apostrophe contractions (e.g. l'homme -> l', homme; n'aime -> n', aime)
 * so alignment between English and French morphemes is crisp and interpretable.
 */
export function tokenize(text: string): string[] {
  const normalized = text
    .toLowerCase()
    .trim()
    .replace(/([.,!?;:()"])/g, ' $1 ')
    .replace(/([a-zàâäéèêëïîôöùûüÿçœæ]+['’])/gi, '$1 ')
    .replace(/’/g, "'")
    .replace(/\s+/g, ' ')
    .trim();

  if (!normalized) return [];
  return normalized.split(' ').filter(Boolean);
}

export function detokenize(tokens: string[]): string {
  const filtered = tokens.filter(
    (t) => t !== PAD_TOKEN && t !== SOS_TOKEN && t !== EOS_TOKEN
  );
  let out = '';
  for (let i = 0; i < filtered.length; i++) {
    const tok = filtered[i];
    const isPunct = /^[.,!?;:)]$/.test(tok);
    if (i === 0) {
      out += tok;
    } else if (isPunct) {
      out += tok;
    } else if (filtered[i - 1].endsWith("'") || filtered[i - 1] === '(') {
      out += tok;
    } else {
      out += ' ' + tok;
    }
  }
  return out;
}

export function buildVocabulary(sentences: string[][], minFreq = 1): Vocabulary {
  const counts = new Map<string, number>();
  for (const tokens of sentences) {
    for (const tok of tokens) {
      counts.set(tok, (counts.get(tok) ?? 0) + 1);
    }
  }

  const idToToken: string[] = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN];
  const tokenToId: Record<string, number> = {
    [PAD_TOKEN]: PAD_ID,
    [SOS_TOKEN]: SOS_ID,
    [EOS_TOKEN]: EOS_ID,
    [UNK_TOKEN]: UNK_ID,
  };

  const sorted = Array.from(counts.entries())
    .filter(([, c]) => c >= minFreq)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));

  for (const [tok] of sorted) {
    if (!(tok in tokenToId)) {
      tokenToId[tok] = idToToken.length;
      idToToken.push(tok);
    }
  }

  return {
    tokenToId,
    idToToken,
    size: idToToken.length,
  };
}

export function encodeTokens(tokens: string[], vocab: Vocabulary, addSos = false, addEos = true): number[] {
  const ids: number[] = [];
  if (addSos) ids.push(SOS_ID);
  for (const t of tokens) {
    ids.push(t in vocab.tokenToId ? vocab.tokenToId[t] : UNK_ID);
  }
  if (addEos) ids.push(EOS_ID);
  return ids;
}
