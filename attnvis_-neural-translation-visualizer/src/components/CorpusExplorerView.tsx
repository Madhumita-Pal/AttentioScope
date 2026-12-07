import React, { useEffect, useState } from 'react';
import { Search, ChevronLeft, ChevronRight } from 'lucide-react';
import type { CorpusPageResponse } from '../types';

interface CorpusExplorerViewProps {
  onSelectSentence: (englishText: string) => void;
}

export const CorpusExplorerView: React.FC<CorpusExplorerViewProps> = ({
  onSelectSentence,
}) => {
  const [query, setQuery] = useState('');
  const [debouncedQuery, setDebouncedQuery] = useState('');
  const [page, setPage] = useState(1);
  const [data, setData] = useState<CorpusPageResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [vocab, setVocab] = useState<{ source: string[]; target: string[] } | null>(null);
  const [showVocab, setShowVocab] = useState(false);

  useEffect(() => {
    const id = setTimeout(() => {
      setDebouncedQuery(query);
      setPage(1);
    }, 200);
    return () => clearTimeout(id);
  }, [query]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetch(`/api/corpus?q=${encodeURIComponent(debouncedQuery)}&page=${page}&limit=18`)
      .then((r) => r.json())
      .then((json: CorpusPageResponse) => {
        if (active) {
          setData(json);
          setLoading(false);
        }
      })
      .catch(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [debouncedQuery, page]);

  useEffect(() => {
    fetch('/api/vocab')
      .then((r) => r.json())
      .then((json) => setVocab(json))
      .catch(() => {});
  }, []);

  return (
    <div className="space-y-4">
      <div className="bg-[#1a1a1c] border border-white/10 rounded p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="font-display text-lg font-extrabold uppercase tracking-[-0.04em] text-zinc-100">
              Parallel Training Corpus
            </h1>
            <p className="font-mono text-xs text-zinc-400 mt-1 tabular-nums">
              {data
                ? `${data.totalCorpusSize.toLocaleString()} English–French pairs · ${data.totalMatches.toLocaleString()} matching filter`
                : 'Loading parallel corpus index…'}
            </p>
          </div>

          <div className="flex items-center gap-3">
            <div className="relative">
              <Search className="w-4 h-4 text-zinc-500 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter English or French…"
                className="pl-9 pr-3 py-2 text-xs font-mono border border-white/10 rounded-[2px] w-64 focus:outline-none focus:border-[#3b82f6] bg-black text-zinc-100 placeholder:text-zinc-500"
              />
            </div>
            <button
              type="button"
              onClick={() => setShowVocab((v) => !v)}
              className="px-3.5 py-2 text-xs font-mono uppercase border border-white/10 rounded-[2px] text-zinc-300 hover:bg-white/5 transition-colors whitespace-nowrap cursor-pointer"
            >
              {showVocab ? 'Hide Vocab' : 'Show Vocab'}
            </button>
          </div>
        </div>

        {showVocab && vocab && (
          <div className="mt-5 pt-5 border-t border-white/10 grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div>
              <h3 className="font-mono text-[10px] uppercase tracking-[0.15em] text-zinc-400 mb-2 tabular-nums">
                Source Vocabulary ({vocab.source.length} English tokens)
              </h3>
              <div className="max-h-40 overflow-y-auto p-3 bg-black border border-white/10 rounded-[2px] font-mono text-[11px] text-zinc-300 leading-relaxed">
                {vocab.source.join(' · ')}
              </div>
            </div>
            <div>
              <h3 className="font-mono text-[10px] uppercase tracking-[0.15em] text-zinc-400 mb-2 tabular-nums">
                Target Vocabulary ({vocab.target.length} French tokens)
              </h3>
              <div className="max-h-40 overflow-y-auto p-3 bg-black border border-white/10 rounded-[2px] font-mono text-[11px] text-zinc-300 leading-relaxed">
                {vocab.target.join(' · ')}
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="bg-[#1a1a1c] border border-white/10 rounded overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-black/60 border-b border-white/10 font-mono text-[10px] uppercase tracking-[0.14em] text-zinc-400">
              <tr>
                <th className="py-3 px-4 font-medium w-20">#</th>
                <th className="py-3 px-4 font-medium">English Source</th>
                <th className="py-3 px-4 font-medium">French Target</th>
                <th className="py-3 px-4 font-medium text-right w-32">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {loading && !data ? (
                <tr>
                  <td colSpan={4} className="py-8 text-center font-mono text-zinc-500">
                    Loading corpus rows…
                  </td>
                </tr>
              ) : data && data.items.length === 0 ? (
                <tr>
                  <td colSpan={4} className="py-8 text-center font-mono text-zinc-500">
                    No sentence pairs matched &ldquo;{debouncedQuery}&rdquo;.
                  </td>
                </tr>
              ) : (
                data?.items.map((row) => (
                  <tr key={row.id} className="hover:bg-white/[0.03]">
                    <td className="py-2.5 px-4 font-mono tabular-nums text-zinc-500">
                      {row.id}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-zinc-200">{row.en}</td>
                    <td className="py-2.5 px-4 font-mono text-zinc-400">{row.fr}</td>
                    <td className="py-2.5 px-4 text-right">
                      <button
                        type="button"
                        onClick={() => onSelectSentence(row.en)}
                        className="px-2.5 py-1 text-[11px] font-mono uppercase text-blue-400 hover:text-white hover:bg-[#3b82f6] rounded-[2px] transition-colors whitespace-nowrap cursor-pointer"
                      >
                        Visualize
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {data && (
          <div className="px-4 py-3 border-t border-white/10 bg-black/40 flex items-center justify-between text-xs font-mono text-zinc-400">
            <span className="tabular-nums">
              Page {data.page} of {data.totalPages}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={data.page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="px-2.5 py-1.5 border border-white/10 rounded-[2px] bg-[#1a1a1c] text-zinc-200 disabled:opacity-40 hover:bg-white/10 inline-flex items-center gap-1 cursor-pointer disabled:cursor-not-allowed"
              >
                <ChevronLeft className="w-3.5 h-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={data.page >= data.totalPages}
                onClick={() => setPage((p) => Math.min(data.totalPages, p + 1))}
                className="px-2.5 py-1.5 border border-white/10 rounded-[2px] bg-[#1a1a1c] text-zinc-200 disabled:opacity-40 hover:bg-white/10 inline-flex items-center gap-1 cursor-pointer disabled:cursor-not-allowed"
              >
                Next <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
