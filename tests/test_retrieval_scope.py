import unittest

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from main import (
    build_retriever,
    get_filtered_vector_ids,
    metadata_matches_filter,
    retrieve_sources,
)

QUERY = "what is this document all about"
# The query vector is close to every "constitution.pdf" chunk and far from every
# "1_intro.md" chunk, reproducing the real index where the Markdown file only ranks
# #35+ in a global search.
QUERY_VECTOR = [1.0, 0.0, 0.0, 0.0]
FAR_VECTOR = [0.0, 1.0, 0.0, 0.0]


class MappingEmbeddings(Embeddings):
    """Deterministic embeddings so tests never call a real model."""

    def __init__(self, vectors):
        self.vectors = vectors

    def embed_documents(self, texts):
        return [self.vectors[text] for text in texts]

    def embed_query(self, text):
        return self.vectors[text]


def build_store(normalize_l2=False):
    """
    Builds a tiny FAISS index mirroring the production situation:
    - 22 constitution.pdf chunks dominate the global top-20 for QUERY
    - 3 chunks of 1_intro.md (one with explicit "General", one missing category,
      one with legacy category=None) plus 1 legacy chunk without a filename field
    """
    pairs = []
    metadatas = []
    vectors = {QUERY: QUERY_VECTOR}

    for i in range(22):
        text = f"constitution chunk {i}"
        pairs.append((text, [1.0, 0.01 * (i + 1), 0.0, 0.0]))
        metadatas.append(
            {
                "filename": "constitution.pdf",
                "category": "legal",
                "source": "/docs/constitution.pdf",
            }
        )

    md_chunks = [
        ({"filename": "1_intro.md", "category": "General", "source": "/docs/1_intro.md"}),
        ({"filename": "1_intro.md", "source": "/docs/1_intro.md"}),
        ({"filename": "1_intro.md", "category": None, "source": "/docs/1_intro.md"}),
        ({"category": "general", "source": "/docs/legacy.md"}),
    ]
    for index, metadata in enumerate(md_chunks):
        text = f"markdown chunk {index}"
        pairs.append((text, FAR_VECTOR))
        metadatas.append(metadata)

    return FAISS.from_embeddings(
        pairs,
        MappingEmbeddings(vectors),
        metadatas=metadatas,
        normalize_L2=normalize_l2,
    )


class MetadataMatchesFilterTests(unittest.TestCase):
    def test_category_is_case_insensitive(self):
        metadata = {"category": "Legal"}
        self.assertTrue(metadata_matches_filter(metadata, {"type": "category", "value": "legal"}))

    def test_missing_or_null_category_is_treated_as_general(self):
        for metadata in ({"category": None}, {}, {"filename": "a.md"}):
            self.assertTrue(
                metadata_matches_filter(metadata, {"type": "category", "value": "general"})
            )
            self.assertFalse(
                metadata_matches_filter(metadata, {"type": "category", "value": "legal"})
            )

    def test_filename_falls_back_to_source_basename(self):
        metadata = {"source": "/docs/nested/notes.md"}
        self.assertTrue(
            metadata_matches_filter(metadata, {"type": "filename", "value": "notes.md"})
        )

    def test_filename_filter_ignores_category(self):
        metadata = {"filename": "1_intro.md", "category": "general"}
        self.assertFalse(
            metadata_matches_filter(metadata, {"type": "filename", "value": "constitution.pdf"})
        )


class ScopedRetrievalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = build_store()

    async def test_global_search_is_dominated_by_constitution(self):
        docs = await retrieve_sources(self.store, QUERY)
        self.assertEqual(len(docs), 4)
        self.assertEqual({d.metadata["filename"] for d in docs}, {"constitution.pdf"})

    async def test_document_scope_searches_only_that_document(self):
        docs = await retrieve_sources(
            self.store, QUERY, {"type": "filename", "value": "1_intro.md"}
        )
        self.assertEqual(len(docs), 3)
        self.assertEqual({d.metadata["filename"] for d in docs}, {"1_intro.md"})

    async def test_document_scope_legacy_source_basename(self):
        docs = await retrieve_sources(
            self.store, QUERY, {"type": "filename", "value": "legacy.md"}
        )
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata["source"], "/docs/legacy.md")

    async def test_category_scope_matches_legacy_metadata_variants(self):
        docs = await retrieve_sources(
            self.store, QUERY, {"type": "category", "value": "general"}
        )
        self.assertEqual(len(docs), 4)
        self.assertNotIn("constitution.pdf", {d.metadata.get("filename") for d in docs})

    async def test_unknown_scope_returns_no_documents(self):
        docs = await retrieve_sources(
            self.store, QUERY, {"type": "filename", "value": "missing.md"}
        )
        self.assertEqual(docs, [])

    async def test_scoped_search_respects_fewer_than_k_results(self):
        docs = await retrieve_sources(
            self.store, QUERY, {"type": "category", "value": "legal"}
        )
        self.assertEqual(len(docs), 4)
        self.assertEqual({d.metadata["filename"] for d in docs}, {"constitution.pdf"})

    async def test_sync_retriever_matches_async_path(self):
        active_filter = {"type": "filename", "value": "1_intro.md"}
        docs = build_retriever(self.store, active_filter).invoke(QUERY)
        self.assertEqual(len(docs), 3)
        self.assertEqual({d.metadata["filename"] for d in docs}, {"1_intro.md"})

    async def test_normalized_embeddings_scoped_search(self):
        store = build_store(normalize_l2=True)
        docs = await retrieve_sources(
            store, QUERY, {"type": "filename", "value": "1_intro.md"}
        )
        self.assertEqual(len(docs), 3)
        self.assertEqual({d.metadata["filename"] for d in docs}, {"1_intro.md"})


class VectorIdMappingTests(unittest.TestCase):
    def test_filtered_ids_only_include_matching_chunks(self):
        store = build_store()
        md_ids = get_filtered_vector_ids(store, {"type": "filename", "value": "1_intro.md"})
        general_ids = get_filtered_vector_ids(store, {"type": "category", "value": "general"})

        md_docs = [store.docstore.search(store.index_to_docstore_id[i]) for i in md_ids]
        general_docs = [
            store.docstore.search(store.index_to_docstore_id[i]) for i in general_ids
        ]

        self.assertEqual(len(md_ids), 3)
        self.assertTrue(all(d.metadata["filename"] == "1_intro.md" for d in md_docs))
        self.assertEqual(len(general_ids), 4)
        self.assertTrue(all(d.metadata.get("category") != "legal" for d in general_docs))


if __name__ == "__main__":
    unittest.main()
