# SPDX-License-Identifier: AGPL-3.0-only
"""No model/network required: temporary-source integrity and coverage scheduling."""
from hashlib import sha256
from pathlib import Path
import importlib.util
import runpy
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
from urllib.parse import urldefrag

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
spec = importlib.util.spec_from_file_location("temporary_sources", BACKEND / "core/research/temporary_sources.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CandidateCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cache = module.CandidateCache(max_bytes=8, max_entries=2)
        self.addCleanup(self.cache.discard, ())
        self.scope = ("account", "project", "run")
        self.policy = {"allowedDomains": ["example.org"], "blockedDomains": []}
        self.url = "https://example.org/document"
        self.payload = b"PDF!"
        self.digest = sha256(self.payload).hexdigest()

    def put(self, url=None, payload=None):
        return self.cache.put(self.scope, url or self.url, "file.pdf", payload or self.payload,
                              {"sourceUrl": self.url, "text": "not cached as metadata"}, self.policy, self.temp.name)

    def test_original_bytes_and_scope(self):
        self.assertTrue(self.put())
        self.assertEqual(self.cache.read(self.scope, self.url, self.policy, self.digest),
                         ("file.pdf", self.payload, {"sourceUrl": self.url}))
        for scope in (("another", "project", "run"), ("account", "other", "run"), ("account", "project", "other")):
            self.assertIsNone(self.cache.read(scope, self.url, self.policy, self.digest))
        self.assertIsNone(self.cache.read(self.scope, self.url, {"allowedDomains": ["other.org"]}, self.digest))
        self.assertIsNone(self.cache.read(self.scope, self.url, self.policy, "bad"))

    def test_eviction_and_discard(self):
        for suffix in ("", "/2", "/3"):
            self.assertTrue(self.put(self.url + suffix))
        self.assertIsNone(self.cache.read(self.scope, self.url, self.policy, self.digest))
        self.assertEqual(self.cache.size, 8)
        self.cache.discard(self.scope)
        self.assertEqual(self.cache.size, 0)

    def test_expiry(self):
        self.cache.ttl = 0
        self.assertTrue(self.put())
        self.cache.prune()
        self.assertEqual(self.cache.size, 0)

    def test_oversized(self):
        self.assertFalse(self.put(payload=b"123456789"))
        self.assertEqual(self.cache.size, 0)


class DiscoveryCoverageTests(unittest.TestCase):
    def setUp(self):
        policy = ModuleType("core.inference.web_access_policy")
        policy.check_url_access = lambda url, _: (url.startswith("https://example.org/"), "", "")
        redaction = ModuleType("core.research.redaction")
        redaction._sanitize_public_query = lambda q: q.strip()[:500]
        importer = ModuleType("core.rag.research_source_import")
        importer.canonical_source_url = lambda url: urldefrag(url)[0]
        importer.fetch_source_payload = None
        importer.retained_source = lambda docs, url: None
        self.patches = patch.dict(sys.modules, {policy.__name__: policy, redaction.__name__: redaction, importer.__name__: importer})
        self.patches.start()
        self.addCleanup(self.patches.stop)
        self.discovery = runpy.run_path(str(BACKEND / "core/research/discovery.py"))

    def test_link_and_coverage_followup(self):
        frontier = self.discovery["DiscoveryFrontier"]("academic research forest water", None, True, 100)
        first = {"action": "search", "query": "forest water", "title": "Initial"}
        self.assertEqual(frontier.next_action(first, [], set(), set()), first)
        frontier.observe([{"url": "https://example.org/paper.pdf", "title": "Forest paper", "snippet": "forest"},
                          {"url": "https://example.org/paper.pdf#page=1", "title": "Duplicate", "snippet": ""}])
        self.assertEqual(len(frontier.pending), 1)
        next_action = frontier.next_action(first, [], set(), {"query1", "query2"})
        self.assertEqual(next_action["url"], "https://example.org/paper.pdf")
        frontier.record_batch("search", [{"url": "https://example.org/paper.pdf", "title": "Forest", "snippet": "forest", "verification": "verified"}])
        self.assertEqual(frontier.summary()["downloaded"], 1)
        self.assertIn("water", frontier.summary()["uncoveredTerms"])
        self.assertTrue(frontier.followups)

    def test_decorative_images_are_not_recursive_evidence(self):
        html = '<img src="/hug.jpg" alt="forest water people"><img src="/chart.png" alt="forest water chart"><a href="/paper.pdf">forest water research</a>'
        results = self.discovery["relevant_links"](html, "https://example.org/article", "forest water people research", {})
        self.assertEqual({item["url"] for item in results}, {"https://example.org/chart.png", "https://example.org/paper.pdf"})
        images = self.discovery["relevant_links"](html, "https://example.org/article", "forest water images", {})
        self.assertIn("https://example.org/hug.jpg", {item["url"] for item in images})

    def test_evidence_diversity_and_deduplication(self):
        from core.rag.source_quality import select_evidence

        def hit(chunk, doc, text):
            return {"chunkId": chunk, "documentId": doc, "text": text}
        old = [{"chunkId": "1", "documentId": "a", "snippet": "Repeated passage"}]
        candidates = [hit("1", "a", "Repeated passage"), hit("2", "a", "Another passage"),
                      hit("3", "b", "New document"), hit("4", "c", "Repeated passage"),
                      hit("5", "d", "Independent evidence")]
        chosen = select_evidence(candidates, old, 3)
        self.assertEqual([item["chunkId"] for item in chosen], ["3", "5", "2"])

    def test_project_web_queries_require_opt_in_and_approved_plan(self):
        choose = self.discovery["approved_project_web_query"]
        plan = {"steps": [{"query": "public evidence"}, {"query": "other topic"}]}
        self.assertIsNone(choose("public evidence", plan, False, True, 0, 0))
        self.assertIsNone(choose("private raw question", plan, True, True, 0, 0))
        self.assertEqual(choose("public evidence", plan, True, False, 3, 0), "public evidence")
        self.assertIsNone(choose("public evidence", plan, True, False, 3, 1))
        self.assertEqual(choose("other topic", plan, True, False, 0, 1), "other topic")
        self.assertEqual(choose("public evidence", plan, True, True, 3, 1), "public evidence")

    def test_evidence_prefers_comparable_passages_from_independent_hosts(self):
        from core.rag.source_quality import select_evidence

        candidates = [
            {"chunkId": "a", "documentId": "1", "text": "Evidence about airflow",
             "sourceUrl": "https://www.example.org/first"},
            {"chunkId": "b", "documentId": "2", "text": "Another article about airflow",
             "sourceUrl": "https://example.org/second"},
            {"chunkId": "c", "documentId": "3", "text": "Independent measurements",
             "sourceUrl": "https://other.example/testing"},
        ]
        selected = select_evidence(candidates, [], 2, "How is airflow measured?")
        self.assertEqual([item["chunkId"] for item in selected], ["a", "c"])

    def test_openalex_rejects_disallowed_locations(self):
        providers = runpy.run_path(str(BACKEND / "core/research/academic_providers.py"))
        found = providers["_locations"]({"display_name": "Paper", "doi": "https://blocked.org/paper",
            "best_oa_location": {"is_oa": True, "pdf_url": "https://example.org/paper.pdf",
                                 "landing_page_url": "https://blocked.org/landing"}}, {})
        self.assertEqual([item["url"] for item in found], ["https://example.org/paper.pdf"])


class EvidenceQualityTests(unittest.TestCase):
    def test_meta_provenance_and_observable_quality(self):
        from core.rag.source_quality import assess_web_page, evidence_priority

        published = assess_web_page(
            '<title>Publisher</title><meta name="citation_title" content="Learning across cultures">'
            '<meta name="citation_author" content="First Author">'
            '<meta name="citation_author" content="Second Author">'
            '<meta name="citation_journal_title" content="Journal">'
            '<meta name="citation_publication_date" content="2025-07-16">'
            '<meta name="citation_doi" content="10.98765/1234">'
            '<link rel="canonical" href="/actual">',
            "A substantial article on cultures. " * 12,
            "https://example.org/article", "Search title",
        )
        self.assertEqual(published["title"], "Learning across cultures")
        self.assertEqual(published["authors"], ["First Author", "Second Author"])
        self.assertEqual(published["canonicalUrl"], "https://example.org/actual")
        self.assertEqual(published["doi"], "10.98765/1234")
        self.assertNotIn("peerReviewed", published)
        disclosed = assess_web_page("<title>Generated page</title>", "AI generated Llama-4\nAn article",
                                    "https://example.org/blog/article", "Article")
        self.assertIn("explicit_ai_disclosure", disclosed["qualitySignals"])
        self.assertEqual(evidence_priority(disclosed, "culture"), 2)
        self.assertEqual(evidence_priority(disclosed, "compare this AI-generated article"), 0)
        legitimate = assess_web_page("<title>A policy on AI</title>",
                                     "This report evaluates AI-generated content in the classroom. " * 10,
                                     "https://example.org/policy", "Policy")
        self.assertNotIn("explicit_ai_disclosure", legitimate["qualitySignals"])

    def test_near_copies_and_generated_material(self):
        from core.rag.source_quality import select_evidence

        original = " ".join(f"word{index}" for index in range(80))
        previous = [{"chunkId": "first", "documentId": "study", "snippet": original}]
        candidates = [
            {"chunkId": "copy", "documentId": "mirror", "text": "Introduction " + original + " conclusion"},
            {"chunkId": "reply", "documentId": "reply", "text": "An AI report says another thing.", "origin": "assistant_reply"},
            {"chunkId": "data", "documentId": "study2", "text": "An independent dataset adds context."},
        ]
        stats = {}
        found = select_evidence(candidates, previous, 3, "study findings", exclude_generated=True, stats=stats)
        self.assertEqual([row["chunkId"] for row in found], ["data"])
        self.assertEqual(stats, {"duplicatesSkipped": 1, "generatedExcluded": ["reply"]})

    def test_research_export_uses_allowlists_and_redacts(self):
        from core.research.export import research_export

        run = {
            "id": "run", "status": "completed",
            "config": {"depth": "exhaustive", "projectWebEnabled": False,
                       "inferenceRequest": {"model": "local", "apiKey": "unlistedsecret"}},
            "report": "Authorization: Bearer credential1234\n\nPassage found.",
            "sources": [{"url": "https://example.org/paper?q=methods&X-Amz-Signature=signature1234"}],
            "documentSources": [{"documentId": "doc", "sourceUrl": "https://example.org/paper", "snippet": "Private evidence."}],
        }
        events = [{"seq": 1, "type": "step.failed", "data": {"error": '"apiKey": "api-key-in-error"'}}]
        exported = research_export(run, "Source verification", events, include_evidence=True)
        text = str(exported)
        for secret in ("unlistedsecret", "credential1234", "signature1234", "api-key-in-error"):
            self.assertNotIn(secret, text)
        self.assertIn("Passage found.", text)
        self.assertIn("q=methods", text)
        lightweight = research_export(run, "Source verification", None, include_evidence=False)
        self.assertNotIn("documentSources", lightweight)
        self.assertNotIn("activity", lightweight)


class ChallengePageTests(unittest.TestCase):
    def test_structural_challenge_signatures(self):
        policy = ModuleType("core.inference.web_access_policy")
        policy.check_url_access = lambda *args: (True, "", "")
        policy.normalize_website_policy = lambda value: value
        with patch.dict(sys.modules, {policy.__name__: policy}):
            importer = runpy.run_path(str(BACKEND / "core/rag/research_source_import.py"))
        check = importer["_raw_html_challenge_reason"]
        self.assertTrue(check('<title>A quick browser check</title><script id="anubis_challenge">{}</script><script src="/cmd/anubis/main.js"></script>'))
        self.assertTrue(check('<title>Client Challenge</title><script src="/_fs-ch-123abc/script.js"></script>'))
        self.assertIsNone(check('<title>Client challenge in business</title><p>Research about Anubis and browser verification.</p>'))
        self.assertIsNone(check('<title>Research on Anubis</title><p>anubis_challenge</p>'))
        form = (
            '<form method="get" action="/errors_page/validateCaptcha">'
            '<input type="hidden" name="amzn"><input type="hidden" name="amzn-r">'
            '<button>Continue shopping</button></form>'
        )
        self.assertTrue(check('<title>Amazon.com</title>' + form))
        self.assertIsNone(check('<article>Click Continue shopping to visit the store.</article>'))


if __name__ == "__main__":
    unittest.main()
