// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { isValidElement } from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { projectSourceResearchQuestion } from "../src/features/chat/utils/project-source-research.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("source search is explicit, project scoped, and only the latest user message", () => {
  const user = (text: string) => ({ role: "user", content: [{ type: "text", text }] });
  const prompt = user("/find-sources research about Vulkan");
  assert.match(projectSourceResearchQuestion([prompt], "p", false) ?? "", /research about Vulkan/);
  assert.equal(projectSourceResearchQuestion([prompt], null, false), null);
  assert.equal(projectSourceResearchQuestion([prompt], "p", true), null);
  assert.equal(projectSourceResearchQuestion([prompt, user("normal chat")], "p", false), null);
  assert.equal(projectSourceResearchQuestion([{ ...prompt, role: "assistant" }], "p", false), null);
  assert.equal(projectSourceResearchQuestion([{ ...prompt, attachments: [{}] }], "p", false), null);
  assert.equal(projectSourceResearchQuestion([user("/find-sources   ")], "p", false), null);
});
import { fileImportSource, readAllText } from "../src/features/chat/utils/json-record-stream.ts";
import { startVisibilityPoll } from "../src/features/hub/download-manager/visibility-poll.ts";

test("early file import termination cancels the stream and releases its reader", async () => {
  let cancelled = 0;
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      controller.enqueue(new Uint8Array([97, 98, 99]));
    },
    cancel() {
      cancelled++;
    },
  });
  const file = { name: "test.json", size: 10, stream: () => stream } as unknown as File;
  await assert.rejects(readAllText(fileImportSource(file), 2, "JSON"), /too large/);
  assert.equal(cancelled, 1);
  assert.equal(stream.locked, false);
});

test("failed download polling re-arms once and stop removes the timer", async () => {
  const document = Object.assign(new EventTarget(), { hidden: false });
  const timers = new Map<number, () => void>();
  let id = 0;
  let calls = 0;
  const poll = startVisibilityPoll(async () => {
    if (++calls === 1) throw new Error("temporary network failure");
    return false;
  }, () => 100, {
    targets: {
      document,
      setTimeout(callback) {
        timers.set(++id, callback);
        return id;
      },
      clearTimeout(handle) {
        timers.delete(handle as number);
      },
    },
  });
  poll.refresh();
  await Promise.resolve();
  assert.equal(timers.size, 1);
  assert.equal(calls, 1);
  poll.refresh();
  await Promise.resolve();
  assert.equal(calls, 2);
  assert.equal(timers.size, 0);
  poll.stop();
  document.dispatchEvent(new Event("visibilitychange"));
  assert.equal(calls, 2);
});

import { readFile } from "node:fs/promises";
test("new project chat mounts its own thread-scoped research activity host", async () => {
  const page = await readFile(new URL("../src/features/chat/chat-page.tsx", import.meta.url), "utf8");
  const landing = page.slice(page.indexOf("function ProjectLanding("), page.indexOf("<ProjectComposer", page.indexOf("function ProjectLanding(")));
  assert.match(landing, /state\.sessions\[id\]\?\.run\.threadId === pendingNewThreadId/);
  assert.match(landing, /<ResearchActivityPanel[\s\S]*?runId=\{projectResearchRunId\}/);
  assert.match(landing, /<ResearchActivitySheet[\s\S]*?runId=\{projectResearchRunId\}/);
});
test("web opt-in travels with the queued analysis settings", async () => {
  const queue = await readFile(new URL("../src/features/chat/utils/queued-chat-run-settings.ts", import.meta.url), "utf8");
  const adapter = await readFile(new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url), "utf8");
  assert.match(queue, /"researchProjectWebEnabled"/);
  assert.match(adapter, /projectIdForResearch && projectWebEnabledAtSend \? \{ projectWebEnabled: true \}/);
});

function verifySourceControls(node: unknown, exportType: string): number {
  if (Array.isArray(node)) {
    const keys = node.flatMap((child: unknown) =>
      isValidElement(child) && child.key !== null ? [child.key] : [],
    );
    assert.equal(new Set(keys).size, keys.length, "source controls share a sibling key");
    return node.reduce<number>((count, child) => count + verifySourceControls(child, exportType), 0);
  }
  if (!isValidElement<{ children?: unknown }>(node)) return 0;
  return Number(node.type === exportType) + verifySourceControls(node.props.children, exportType);
}

test("each source export control has its own identity alongside the search and import controls", () => {
  const run = { id: "completed-search", status: "completed", steps: [], sources: [{}] };
  const hooks = {
    useState: (initial: unknown) => [initial ?? run, () => {}],
    useRef: (initial: unknown) => ({ current: initial }),
    useEffect: () => {},
    useCallback: (callback: unknown) => callback,
    useMemo: (getValue: () => unknown) => getValue(),
  };
  const common = { react: hooks, "react/jsx-runtime": jsxRuntime, "@/components/ui/button": { Button: "button" } };
  const dir = "../src/features/rag/components/";
  const { ProjectSourceResearch } = loadWithStubs<{ ProjectSourceResearch: (props: { projectId: string }) => unknown }>(
    new URL(dir + "project-source-research.tsx", import.meta.url), {
      ...common,
      "@/features/chat/api/research-api": {},
      "@/features/chat/external-providers": {},
      "@/features/chat/stores/chat-runtime-store": {},
      "@/features/chat/components/research-run-export": { ResearchRunExport: "research-export" },
      "@/features/hub/lib/model-identity": {},
      "./research-source-import": { ResearchSourceImport: "source-import" },
    },
  );
  const { ProjectSourcesPanel } = loadWithStubs<{ ProjectSourcesPanel: (props: { projectId: string }) => unknown }>(
    new URL(dir + "project-sources-panel.tsx", import.meta.url), {
      ...common,
      "@/features/native-intents": { useNativeFileDrop: () => ({}) },
      "@/lib/api-base": { isTauri: true },
      "@/lib/dropped-folders": {},
      "@/lib/toast": {},
      "@/lib/utils": { cn: () => "" },
      "@hugeicons/core-free-icons": {},
      "@/lib/folder-icons": {},
      "@hugeicons/react": { HugeiconsIcon: "icon" },
      "../api/rag-api": {},
      "../types/rag": { isLinkedFolderManaged: () => false },
      "./document-status-chip": {},
      "./linked-folder-groups": {
        groupByLinkedFolder: (documents: unknown[]) => ({ folders: [], loose: documents }),
        useLinkedFolderNames: () => new Map(),
      },
      "./linked-folders-manager": { LinkedFoldersManager: "folder-manager" },
      "./project-source-chip": { ProjectSourceChip: "source-chip" },
      "./project-source-export": { ProjectSourceExport: "sources-export" },
      "./project-source-research": { ProjectSourceResearch: "source-search" },
      "./source-drop-policy": {},
      "./use-rag-documents": { useRagDocuments: () => ({ documents: [{ id: "doc" }], canRetry: () => false }) },
      "./use-upload-queue": { useUploadQueue: () => ({}) },
      "./source-folder-copy": {},
    },
  );
  const props = { projectId: "test-project" };
  assert.equal(verifySourceControls(ProjectSourceResearch(props), "research-export"), 1);
  assert.equal(verifySourceControls(ProjectSourcesPanel(props), "sources-export"), 1);
});
