// SPDX-License-Identifier: AGPL-3.0-only
import { Button } from "@/components/ui/button";
import { getStoredChatThread } from "@/features/chat/utils/chat-history-storage";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import type { ResearchRun } from "@/features/chat/types/research";
import { useEffect, useMemo, useRef, useState } from "react";
import { announceProjectSourcesUpdated, importResearchSource, invalidateProjectSources } from "../api/rag-api";
import { watchIngestion } from "../api/save-markdown-source";
import { sourceQualityNotes } from "../types/rag";

export function ResearchSourceImport({ run, onDiscard }: { run: ResearchRun; onDiscard?: () => void }) {
  const [projectId, setProjectId] = useState<string | null>(run.projectId ?? null);
  const [expanded, setExpanded] = useState(Boolean(run.projectId));
  const sources = useMemo(() => Array.from(new Map(run.sources.map(s => [s.url, s])).values()), [run.sources]);
  const [selected, setSelected] = useState<Set<string>>(() => new Set(sources.filter(s => s.verification !== "inaccessible" && !s.qualityReview).map(s => s.url)));
  const [queued, setQueued] = useState<Set<string>>(new Set());
  const [indexed, setIndexed] = useState<Set<string>>(new Set());
  const [existing, setExisting] = useState<Set<string>>(new Set());
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const active = useRef(false);
  const running = useRef(false);

  useEffect(() => {
    active.current = true;
    let cancelled = false;
    if (run.projectId) setProjectId(run.projectId);
    else void getStoredChatThread(run.threadId).then(thread => {
      if (!cancelled) setProjectId(thread?.projectId ?? null);
    }).catch(() => {});
    return () => { cancelled = true; active.current = false; };
  }, [run.threadId, run.projectId]);

  const remaining = sources.filter(s => !queued.has(s.url));
  const count = remaining.filter(s => selected.has(s.url)).length;
  const accessible = remaining.filter(s => s.verification !== "inaccessible");
  const allAccessibleSelected = accessible.length > 0 && accessible.every(s => selected.has(s.url));
  async function importSelected() {
    if (!projectId || running.current || !count) return;
    running.current = true;
    setBusy(true);
    const target = projectId;
    const policy = useChatRuntimeStore.getState().researchWebsitePolicy;
    try {
      // Sequential network imports; native ingestion batches and bounds its own work.
      for (const source of remaining) {
        if (!active.current) break;
        if (!selected.has(source.url)) continue;
        invalidateProjectSources(target);
        try {
          const result = await importResearchSource(target, run.id, source.url, policy);
          if (active.current) {
            setQueued(prev => new Set(prev).add(source.url));
            setErrors(prev => { const next = { ...prev }; delete next[source.url]; return next; });
          }
          if (result.existing || !result.jobId) {
            if (active.current) {
              setExisting(prev => new Set(prev).add(source.url));
              if (result.status === "failed") setErrors(prev => ({...prev, [source.url]: "Original already retained but not indexed. Retry from the project Sources list."}));
            }
            continue;
          }
          void watchIngestion(target, result.jobId, result.filename || source.title).then(job => {
            if (!active.current || !job) return;
            if (job.status === "completed") {
              setIndexed(prev => new Set(prev).add(source.url));
            } else {
              setQueued(prev => { const next = new Set(prev); next.delete(source.url); return next; });
              setErrors(prev => ({ ...prev, [source.url]: job.error || "Indexing did not complete. Retry this source." }));
            }
          }).catch(error => {
            if (!active.current) return;
            setQueued(prev => { const next = new Set(prev); next.delete(source.url); return next; });
            setErrors(prev => ({ ...prev, [source.url]: error instanceof Error ? error.message : String(error) }));
          });
        } catch (error) {
          if (active.current) setErrors(prev => ({ ...prev, [source.url]: error instanceof Error ? error.message : String(error) }));
        } finally {
          announceProjectSourcesUpdated(target);
        }
      }
    } finally {
      running.current = false;
      if (active.current) setBusy(false);
    }
  }
  if (!projectId || !sources.length) return null;
  return (
    <div className="my-3 rounded-xl border border-border p-3">
      {run.projectId ? <p className="font-medium">Which sources would you like to keep?</p> :
        <Button type="button" variant="outline" size="sm" onClick={() => setExpanded(v => !v)}>
          {expanded ? "Hide source selection" : "Add research sources to project"}
        </Button>}
      {expanded && <div className="mt-3 space-y-3">
        <p className="text-xs text-muted-foreground">
          Keep original accessible source content, not the AI report. Recently acquired originals are reused when still cached. Supported PDF, Office, OpenDocument, EPUB and text downloads retain their original bytes. HTML originals are retained where available; some web pages remain text snapshots. Images use loaded vision or local OCR when available and otherwise remain downloadable, not indexed. Added sources use the project's normal embedding and retrieval settings.
        </p>
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={allAccessibleSelected} disabled={busy || !accessible.length}
            onChange={e => setSelected(e.target.checked ? new Set(accessible.map(s => s.url)) : new Set())} />
          Select all accessible sources
        </label>
        <div className="max-h-80 space-y-2 overflow-y-auto">
          {sources.map(source => <label key={source.url} className="flex items-start gap-2 rounded-lg bg-muted/30 p-2">
            <input type="checkbox" className="mt-1" checked={queued.has(source.url) || selected.has(source.url)}
              disabled={busy || queued.has(source.url) || source.verification === "inaccessible"} onChange={e => {
                const checked = e.target.checked;
                setSelected(prev => { const next = new Set(prev); if (checked) next.add(source.url); else next.delete(source.url); return next; });
              }} />
            <span className="min-w-0 flex-1 text-sm">
              <span className="block break-words">{source.title || source.url}</span>
              <span className="block break-all text-xs text-muted-foreground">{source.url}</span>
              {source.verification && <span className="block text-xs text-muted-foreground">
                {source.format ? source.format + " · " : ""}{source.verification === "verified" ? "Text extracted; not yet indexed" : source.verification === "downloaded" || source.verification === "unreadable" ? "Original acquired; extraction pending" : "Inaccessible"}
              </span>}
              {source.qualityReview && <span className="block text-xs text-muted-foreground">
                Review before keeping · {sourceQualityNotes(source).join(" · ")}
              </span>}
              {source.snippet && <span className="block text-xs text-muted-foreground line-clamp-3">{source.snippet}</span>}
              {source.error && <span className="block text-xs text-destructive">{source.error}</span>}
              {queued.has(source.url) && <span className="block text-xs text-muted-foreground">
                {existing.has(source.url) ? "Already retained in this project" : indexed.has(source.url) ? "Indexed in project" : "Submitted to project indexing"}
              </span>}
              {errors[source.url] && <span role="alert" className="block text-xs text-destructive">{errors[source.url]}</span>}
            </span>
          </label>)}
        </div>
        <Button type="button" size="sm" disabled={busy || count === 0} onClick={() => void importSelected()}>
          {busy ? "Importing sources…" : `Keep selected (${count})`}
        </Button>
        {onDiscard && <Button type="button" size="sm" variant="outline" disabled={busy} onClick={onDiscard}>
          Discard remaining candidates
        </Button>}
      </div>}
    </div>
  );
}
