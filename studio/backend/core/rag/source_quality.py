# SPDX-License-Identifier: AGPL-3.0-only
"""Observable provenance and evidence selection for acquired and retained sources."""

from __future__ import annotations

import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import PurePath
from urllib.parse import urljoin, urlsplit

PROVENANCE_FIELDS = (
    "sourceUrl", "canonicalUrl", "finalUrl", "title", "origin", "publicationType",
    "authors", "publishedAt", "publisher", "publicationVenue", "doi", "qualitySignals",
)
CHAT_ORIGINS = frozenset({"assistant_reply", "research_report", "chat_transcript"})
_WEB_FILENAME = re.compile(r"\s+\[web-[0-9a-f]{10}\]\.[^.]+$", re.I)
_LEGACY_REPLY = re.compile(r"(?: - reply|^reply)(?: \(\d+\))?\.md$", re.I)
_AI_BYLINE = re.compile(
    r"\b(?:ai[- ]generated\s+(?:llama|gpt|claude|gemini|mistral|qwen|deepseek|grok)\b|"
    r"(?:this (?:article|post|content|page) (?:was|is) (?:entirely )?(?:written|generated) "
    r"(?:by|using) (?:an? )?(?:ai|artificial intelligence)))", re.I,
)
_DOI = re.compile(r"10\.\d{4,9}/[^\s<>\[\]\"]+", re.I)
_LISTING_PATH = re.compile(r"/(?:categories|topics|tags|archives?|index|directory|search|trends)/?$", re.I)
_WORD = re.compile(r"[^\W_]+")
_LINK = re.compile(r"\[([^\[\]\n]*)\]\([^\s)]+\)")
_WEB_HTML_EXTENSIONS = frozenset({".html", ".htm", ".xhtml", ".xht"})


def web_url(value):
    """Return a display-safe HTTP(S) URL. Network callers still apply their access policy."""
    if not isinstance(value, str) or not value or len(value) > 4096 or any(
        character.isspace() or ord(character) < 32 or character == "\\" for character in value
    ):
        return None
    try:
        parts = urlsplit(value)
        if parts.scheme in {"http", "https"} and parts.hostname and not (
            parts.username is not None or parts.password is not None
        ):
            return value
    except ValueError:
        pass
    return None


def read_metadata(raw):
    try:
        metadata = json.loads(raw or "{}")
    except (ValueError, TypeError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


def _clean(value, limit=500):
    return " ".join(str(value or "").split())[:limit]


class _PageMetadata(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.values = {}
        self.canonical = None
        self.title = ""
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title" and not self.title:
            self.in_title = True
        if tag not in {"meta", "link"}:
            return
        attrs = dict(attrs)
        if tag == "link" and "canonical" in (attrs.get("rel") or "").lower().split():
            self.canonical = self.canonical or attrs.get("href")
        key = (attrs.get("name") or attrs.get("property") or "").lower()
        if tag == "meta" and key in {
            "citation_title", "og:title", "dc.title", "citation_author", "dc.creator", "author",
            "article:published_time", "citation_publication_date", "citation_date", "dc.date",
            "citation_doi", "dc.identifier", "og:site_name", "dc.publisher", "citation_publisher",
            "citation_journal_title", "citation_conference_title", "og:type", "dc.type",
        }:
            value = _clean(attrs.get("content"))
            if value and len(self.values.get(key, ())) < 30:
                self.values.setdefault(key, []).append(value)

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title and len(self.title) < 500:
            self.title += data[:500 - len(self.title)]

    def first(self, *keys):
        return next((self.values[key][0] for key in keys if key in self.values), None)


def assess_web_page(html, text, url, title):
    """Describe the page using declared metadata and its extracted main content."""
    parser = _PageMetadata()
    parser.feed(html[:512 * 1024])
    parser.close()
    doi = _DOI.search(parser.first("citation_doi", "dc.identifier") or "")
    venue = parser.first("citation_journal_title", "citation_conference_title")
    declared_type = parser.first("dc.type", "og:type") or ""
    publication_type = (
        "journal_article" if parser.first("citation_journal_title") else
        "conference_paper" if parser.first("citation_conference_title") else
        "scholarly_publication" if doi and parser.first("citation_title") else
        "article" if declared_type.casefold() in {"article", "newsarticle", "blogposting"} else None
    )
    try:
        canonical = web_url(urljoin(url, parser.canonical)) if parser.canonical else None
    except ValueError:
        canonical = None
    reference = {
        "sourceUrl": url,
        "canonicalUrl": canonical,
        "title": parser.first("citation_title", "dc.title", "og:title") or _clean(parser.title) or title,
        "authors": list(dict.fromkeys(next((parser.values[k] for k in
                       ("citation_author", "dc.creator", "author") if k in parser.values), []))),
        "publishedAt": parser.first("citation_publication_date", "citation_date", "article:published_time", "dc.date"),
        "publisher": parser.first("citation_publisher", "dc.publisher", "og:site_name"),
        "publicationVenue": venue,
        "doi": doi.group(0).rstrip(".,;") if doi else None,
        "publicationType": publication_type,
        "origin": "external",
    }
    return source_reference(reference, "", text)


def source_reference(metadata, filename, opening=""):
    """Supply display provenance for new sources and infer limited signals for old indexes."""
    result = {key: metadata[key] for key in PROVENANCE_FIELDS if metadata.get(key)}
    for key in ("sourceUrl", "finalUrl", "canonicalUrl"):
        if key in result and not web_url(result[key]):
            del result[key]
    url = result.get("sourceUrl") or result.get("finalUrl")
    title = _clean(result.get("title")) or _WEB_FILENAME.sub("", filename) or "Document"
    result["title"] = title
    raw_signals = result.get("qualitySignals")
    if isinstance(raw_signals, list):
        # A recorded assessment describes the full acquisition, not just this passage.
        return result
    signals = []
    if not url and _LEGACY_REPLY.search(filename) and (
        "<summary>thinking</summary>" in opening[:400] or
        re.match(r"\*\*tool call:\*\*\s*`", opening.lstrip())
    ):
        result.setdefault("origin", "assistant_reply")
    if url:
        result.setdefault("origin", "external")
        parts = urlsplit(result.get("finalUrl") or url)
        if parts.hostname == "arxiv.org" and re.match(r"/(?:abs|html|pdf)/", parts.path):
            result["publicationType"] = "preprint"
        if not result.get("doi"):
            doi = re.search(r"\bdoi:\s*(?:\[|https?://doi\.org/)?(10\.\d{4,9}/[^\s\]<>]+)", opening[:1800], re.I)
            if doi:
                result["doi"] = doi.group(1).rstrip(".,;")
        if result.get("doi") or result.get("publicationVenue") or result.get("publicationType") == "preprint":
            signals.append("publication_metadata")
        if _AI_BYLINE.search(opening[:2400]):
            signals.append("explicit_ai_disclosure")
        if (not parts.path.strip("/") and not parts.query) or _LISTING_PATH.search(parts.path):
            if not result.get("publicationType") and "publication_metadata" not in signals:
                signals.append("listing_or_homepage")
        if re.search(r"\b(?:practice exercises|reading comprehension)\b", opening[:12000], re.I):
            if re.search(r"\b(?:vocabulary|reading (?:text|level)|definition|language learning)\b", opening[:12000], re.I):
                signals.append("learning_exercise")
        if opening and len(_WORD.findall(_LINK.sub("", opening[:12000]))) < 35:
            signals.append("little_extracted_text")
    result["qualitySignals"] = signals
    return result


def is_html(filename):
    return PurePath(filename).suffix.lower() in _WEB_HTML_EXTENSIONS


def generated_evidence(source):
    return (source.get("origin") in CHAT_ORIGINS or
            "explicit_ai_disclosure" in (source.get("qualitySignals") or ()))


def evidence_priority(source, question):
    """Adjustment within a relevance ranking. A source can be an explicit subject of analysis."""
    title = str(source.get("title") or source.get("filename") or "").lower()
    normalized_question = question.lower()
    explicit = (len(title) >= 8 and title in normalized_question) or any(
        source.get(key) and source[key].lower() in normalized_question
        for key in ("url", "sourceUrl", "finalUrl", "canonicalUrl")
    )
    explicit_generated = generated_evidence(source) and bool(re.search(
        r"\b(?:ai[- ]generated (?:articles?|sources?|responses?|reports?)|(?:saved|assistant) (?:replies|responses?|reports?))\b",
        normalized_question,
    ))
    if explicit or explicit_generated:
        return 0
    signals = source.get("qualitySignals") or ()
    if generated_evidence(source):
        return 2
    if set(signals) & {"listing_or_homepage", "learning_exercise", "little_extracted_text"}:
        return 1
    return 0


def _passage_signature(text):
    normalized = " ".join(text.casefold().split())
    tokens = _WORD.findall(normalized)
    shingles = set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:])) if len(tokens) >= 40 else set()
    return normalized, shingles


def _evidence_host(source) -> str:
    url = source.get("finalUrl") or source.get("sourceUrl") or source.get("canonicalUrl")
    if not isinstance(url, str):
        return ""
    try:
        return (urlsplit(url).hostname or "").removeprefix("www.")
    except ValueError:
        return ""


def select_evidence(candidates, previous, limit, question="", *, exclude_generated=False, stats=None):
    """Keep ranked evidence, favour comparable independent passages and skip near copies."""
    used = {item.get("chunkId") for item in previous}
    signatures = [_passage_signature(str(item.get("snippet") or item.get("text") or "")) for item in previous]
    counts = Counter(item.get("documentId") or item.get("filename") for item in previous)
    hosts = Counter(host for item in previous if (host := _evidence_host(item)))
    ranked = []
    generated = set()
    for index, item in enumerate(candidates):
        priority = evidence_priority(item, question)
        if exclude_generated and priority == 2:
            generated.add(item.get("documentId") or item.get("filename"))
        else:
            document = item.get("documentId") or item.get("filename")
            ranked.append((index + 8 * priority, index, document, _evidence_host(item), item))
    ranked.sort(key=lambda entry: entry[:2])
    out = []
    duplicates = 0
    while ranked and len(out) < limit:
        index = min(range(len(ranked)), key=lambda i: (
            ranked[i][0] + 4 * counts[ranked[i][2]] + 3 * hosts[ranked[i][3]], i,
        ))
        _, _, document, host, item = ranked.pop(index)
        key = item.get("chunkId")
        body, shingles = _passage_signature(str(item.get("text") or item.get("snippet") or ""))
        if not key or not body:
            continue
        if key in used or any(body == old_body or (
            shingles and old and len(shingles & old) >= 0.85 * min(len(shingles), len(old))
        ) for old_body, old in signatures):
            duplicates += 1
            continue
        used.add(key)
        signatures.append((body, shingles))
        counts[document] += 1
        if host:
            hosts[host] += 1
        out.append(item)
    if stats is not None:
        stats["duplicatesSkipped"] = duplicates
        stats["generatedExcluded"] = sorted(doc for doc in generated if doc)
    return out
