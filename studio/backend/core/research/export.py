# SPDX-License-Identifier: AGPL-3.0-only
"""Build a user-requested research snapshot from the existing durable run."""

from core.rag.source_quality import PROVENANCE_FIELDS
from core.research.redaction import redact_export_text


def _only(values, fields):
    return {field: values[field] for field in fields if field in values}


def _redact(value):
    if isinstance(value, str):
        return redact_export_text(value)
    if isinstance(value, dict):
        return {key: _redact(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_redact(child) for child in value]
    return value


def research_export(run, question, events, *, include_evidence):
    config = run.get("config") or {}
    snapshot = _only(run, (
        "id", "threadId", "projectId", "status", "planRevision", "planHash", "retryCount",
        "createdAt", "startedAt", "completedAt", "lastEventSeq", "report", "error",
    ))
    plan = run.get("plan") or {}
    snapshot["plan"] = {"title": plan.get("title"), "steps": [
        _only(step, ("title", "query")) for step in plan.get("steps") or ()
    ]} if plan else None
    inference = config.get("inferenceRequest") or {}
    snapshot["settings"] = {
        **_only(config, ("depth", "projectGrounded", "projectWebEnabled")),
        "model": _only(inference, ("model", "providerType", "externalModel", "temperature",
                                   "topP", "maxTokens", "enableThinking", "reasoningEffort")),
        "budgets": _only(config.get("budgets") or {}, (
            "maxSteps", "maxSources", "maxAutoScrape", "modelTimeoutSeconds", "toolTimeoutSeconds",
            "firstOutputTimeoutSeconds",
        )),
    }
    source_fields = (*PROVENANCE_FIELDS, "url", "chunkId", "documentId", "filename", "page", "section",
                     "kind", "score", "snippet", "stepPosition", "verification", "qualityReview", "format",
                     "sha256", "contentSha256", "error")
    steps = []
    for step in run.get("steps") or ():
        result = step.get("result") or {}
        public_step = _only(step, ("position", "title", "query", "status", "startedAt", "completedAt"))
        public_step["result"] = _only(result, (
            "action", "input", "sourceCount", "sourceUrls", "error", "coverage", "projectCoverage", "localSearch",
        ))
        if include_evidence:
            public_step["result"].update(_only(result, ("excerpt", "searchResults", "sourceValidation")))
            public_step["result"]["evidenceSources"] = [
                _only(source, source_fields) for source in result.get("evidenceSources") or ()
            ]
        steps.append(public_step)
    bundle = {"schemaVersion": 1, "question": question, "run": snapshot, "steps": steps}
    if include_evidence:
        bundle["sources"] = [_only(source, source_fields) for source in run.get("sources") or ()]
        bundle["documentSources"] = [_only(source, source_fields) for source in run.get("documentSources") or ()]
    if events is not None:
        bundle["activity"] = [{
            **_only(event, ("seq", "type", "createdAt")),
            "data": _only(event.get("data") or {}, (
                "attempt", "status", "resumed", "phase", "label", "position", "stepPosition", "title",
                "action", "input", "url", "fetchedAt", "sourceCount", "error", "planRevision", "planHash",
                "numericEvidenceGaps",
            )),
        } for event in events]
    return _redact(bundle)
