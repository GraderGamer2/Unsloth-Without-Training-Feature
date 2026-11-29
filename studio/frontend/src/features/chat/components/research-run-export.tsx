// SPDX-License-Identifier: AGPL-3.0-only

import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { isTauri } from "@/lib/api-base";
import { browserDownload } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { fetchResearchExport } from "../api/research-api";

export function ResearchRunExport({ runId }: { runId: string }) {
  const [expanded, setExpanded] = useState(false);
  const [evidence, setEvidence] = useState(true);
  const [activity, setActivity] = useState(true);
  const [busy, setBusy] = useState(false);
  const saving = useRef(false);

  async function save() {
    if (saving.current) return;
    saving.current = true;
    setBusy(true);
    try {
      if (isTauri) {
        const { invoke } = await import("@tauri-apps/api/core");
        const token = await invoke<string | null>("pick_native_download_directory");
        if (!token) return;
        try {
          const bundle = await fetchResearchExport(runId, evidence, activity);
          const filename = await invoke<string>("save_native_source_manifest", {
            token, manifest: JSON.stringify(bundle, null, 2), research: true,
          });
          toast.success(`Saved ${filename}`);
        } finally {
          await invoke("release_native_download_directory", { token }).catch(() => {});
        }
      } else {
        const bundle = await fetchResearchExport(runId, evidence, activity);
        const json = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" });
        browserDownload(json, "unsloth-research.json");
      }
    } catch (error) {
      toast.error("Could not export research", { description: error instanceof Error ? error.message : String(error) });
    } finally {
      saving.current = false;
      setBusy(false);
    }
  }

  return (
    <div className="my-2">
      <Button type="button" size="sm" variant="outline" aria-expanded={expanded}
        onClick={() => setExpanded(value => !value)} disabled={busy}>Export research</Button>
      {expanded && <div className="mt-2 flex flex-wrap items-center gap-3 text-xs">
        <label className="flex items-center gap-1.5"><input type="checkbox" checked={evidence}
          disabled={busy} onChange={event => setEvidence(event.target.checked)} /> Include evidence excerpts</label>
        <label className="flex items-center gap-1.5"><input type="checkbox" checked={activity}
          disabled={busy} onChange={event => setActivity(event.target.checked)} /> Include activity</label>
        <Button type="button" size="sm" variant="secondary" disabled={busy}
          onClick={() => void save()}>{busy ? "Exporting…" : isTauri ? "Choose folder" : "Download JSON"}</Button>
      </div>}
    </div>
  );
}
