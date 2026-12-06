"""Persistent local FAISS index management."""

import hashlib
import json
import shutil
import uuid
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import VECTORSTORE_DIR

INDEX_NAME = "study_materials"
MANIFEST_NAME = "documents.json"
EMBEDDING_CACHE_LIMIT = 512


class VectorStoreManager:
    def __init__(
        self, embeddings: GoogleGenerativeAIEmbeddings, directory: Path = VECTORSTORE_DIR
    ) -> None:
        self.embeddings = embeddings
        self.directory = directory
        self.index_path = directory / INDEX_NAME
        self.data_path = directory / f"{INDEX_NAME}.json"
        self.manifest_path = directory / MANIFEST_NAME
        self.store: FAISS | None = None
        self._document_embedding_cache: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self._query_embedding_cache: OrderedDict[bytes, np.ndarray] = OrderedDict()

    @staticmethod
    def _embedding_key(text: str) -> bytes:
        return hashlib.sha256(text.encode("utf-8")).digest()

    @staticmethod
    def _cache_embedding(
        cache: OrderedDict[bytes, np.ndarray],
        key: bytes,
        vector: np.ndarray,
    ) -> None:
        cache[key] = vector.copy()
        cache.move_to_end(key)
        while len(cache) > EMBEDDING_CACHE_LIMIT:
            cache.popitem(last=False)

    def load(self) -> bool:
        faiss_path = self.index_path.with_suffix(".faiss")
        has_index = faiss_path.exists()
        has_data = self.data_path.exists()
        if not has_index and not has_data:
            return False
        if has_index != has_data:
            raise RuntimeError("The local FAISS index is incomplete; restore or clear it before use.")
        try:
            data = json.loads(self.data_path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError("The FAISS document data has an invalid format.")
            index = faiss.read_index(str(faiss_path))
            if index.ntotal != len(data):
                raise ValueError("The FAISS index and document data do not match.")
            docstore_data: dict[str, Document] = {}
            index_to_docstore_id: dict[int, str] = {}
            for index_number, item in enumerate(data):
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("id"), str)
                    or not isinstance(item.get("page_content"), str)
                    or not isinstance(item.get("metadata"), dict)
                ):
                    raise ValueError("The FAISS document data contains an invalid entry.")
                doc_id = item["id"]
                docstore_data[doc_id] = Document(
                    page_content=item["page_content"], metadata=item["metadata"]
                )
                index_to_docstore_id[index_number] = doc_id
            self.store = FAISS(
                embedding_function=self.embeddings,
                index=index,
                docstore=InMemoryDocstore(docstore_data),
                index_to_docstore_id=index_to_docstore_id,
                normalize_L2=False,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            )
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            raise RuntimeError(f"Could not safely load the local FAISS index: {exc}") from exc
        return True

    def add_documents(self, documents: Sequence[Document]) -> None:
        if not documents:
            raise ValueError("There are no document chunks to index.")
        if self.store is None and self.index_path.with_suffix(".faiss").exists():
            self.load()
        texts = [document.page_content for document in documents]
        keys = [self._embedding_key(text) for text in texts]
        vectors_by_key: dict[bytes, np.ndarray] = {}
        missing: OrderedDict[bytes, str] = OrderedDict()
        for key, text in zip(keys, texts):
            cached = self._document_embedding_cache.get(key)
            if cached is not None:
                self._document_embedding_cache.move_to_end(key)
                vectors_by_key[key] = cached
            else:
                missing.setdefault(key, text)
        if missing:
            new_vectors = np.asarray(
                self.embeddings.embed_documents(list(missing.values())),
                dtype=np.float32,
            )
            if new_vectors.ndim != 2 or new_vectors.shape[0] != len(missing):
                raise RuntimeError("The embedding service returned an invalid vector set.")
            for (key, _), vector in zip(missing.items(), new_vectors):
                self._cache_embedding(self._document_embedding_cache, key, vector)
                vectors_by_key[key] = vector
        vectors = np.asarray([vectors_by_key[key] for key in keys], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(documents):
            raise RuntimeError("The embedding service returned an invalid vector set.")
        if self.store is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
            self.store = FAISS(
                embedding_function=self.embeddings,
                index=index,
                docstore=InMemoryDocstore({}),
                index_to_docstore_id={},
                normalize_L2=False,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            )
        if vectors.shape[1] != self.store.index.d:
            raise ValueError("The embedding dimensions do not match the existing index.")
        faiss.normalize_L2(vectors)
        identifiers = [str(uuid.uuid4()) for _ in documents]
        self.store.index.add(vectors)
        self.store.docstore.add(dict(zip(identifiers, documents)))
        start = len(self.store.index_to_docstore_id)
        self.store.index_to_docstore_id.update(
            {start + offset: identifier for offset, identifier in enumerate(identifiers)}
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.store.index, str(self.index_path.with_suffix(".faiss")))
        records = []
        for index_number in range(self.store.index.ntotal):
            doc_id = self.store.index_to_docstore_id[index_number]
            document = self.store.docstore.search(doc_id)
            if not isinstance(document, Document):
                raise RuntimeError("The local FAISS document index is inconsistent.")
            records.append(
                {
                    "id": doc_id,
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                }
            )
        self.data_path.write_text(json.dumps(records), encoding="utf-8")

    def search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        if self.store is None and not self.load():
            return []
        if self.store is None or self.store.index.ntotal == 0:
            return []
        query_key = self._embedding_key(query)
        query_embedding = self._query_embedding_cache.get(query_key)
        if query_embedding is None:
            query_embedding = np.asarray(
                self.embeddings.embed_query(query), dtype=np.float32
            )
            if query_embedding.ndim != 1 or not query_embedding.size:
                raise RuntimeError("The embedding service returned an invalid query vector.")
            self._cache_embedding(
                self._query_embedding_cache, query_key, query_embedding
            )
        else:
            self._query_embedding_cache.move_to_end(query_key)
        query_vector = np.asarray([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vector)
        scores, indices = self.store.index.search(
            query_vector, min(max(k, 1), self.store.index.ntotal)
        )
        results = []
        for score, index_number in zip(scores[0], indices[0]):
            if index_number < 0:
                continue
            doc_id = self.store.index_to_docstore_id[int(index_number)]
            document = self.store.docstore.search(doc_id)
            if isinstance(document, Document):
                results.append((document, float(score)))
        return results

    def documents_for_source(self, document_id: str) -> list[Document]:
        if self.store is None and not self.load():
            return []
        if self.store is None or self.store.index.ntotal == 0:
            return []
        matches = self.search("key concepts and important details", k=self.store.index.ntotal)
        relevant = [
            document
            for document, _ in matches
            if document.metadata.get("document_id") == document_id
        ]
        if len(relevant) <= 32:
            return relevant
        stride = (len(relevant) - 1) / 31
        return [relevant[round(index * stride)] for index in range(32)]

    def stored_documents_for_source(
        self, document_id: str, limit: int = 32
    ) -> list[Document]:
        """Return locally indexed chunks without making a query-embedding request."""
        if limit < 1:
            raise ValueError("The document chunk limit must be positive.")
        if self.store is None and not self.load():
            return []
        if self.store is None or self.store.index.ntotal == 0:
            return []
        relevant = []
        for index_number in range(self.store.index.ntotal):
            doc_id = self.store.index_to_docstore_id.get(index_number)
            if doc_id is None:
                raise RuntimeError("The local FAISS document index is inconsistent.")
            document = self.store.docstore.search(doc_id)
            if not isinstance(document, Document):
                raise RuntimeError("The local FAISS document index is inconsistent.")
            if document.metadata.get("document_id") == document_id:
                relevant.append(document)
        if len(relevant) <= limit:
            return relevant
        if limit == 1:
            return relevant[:1]
        stride = (len(relevant) - 1) / (limit - 1)
        return [relevant[round(index * stride)] for index in range(limit)]

    def get_manifest(self) -> list[dict]:
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(f"Could not read the document manifest: {exc}") from exc
        if not isinstance(data, list):
            raise RuntimeError("The document manifest has an invalid format.")
        return data

    def record_document(self, document: dict) -> None:
        records = self.get_manifest()
        if not any(item.get("sha256") == document["sha256"] for item in records):
            records.append(document)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )

    def delete_document(self, document_id: str) -> int:
        """Remove one document's chunks and manifest record without rebuilding embeddings."""
        if not document_id or not isinstance(document_id, str):
            raise ValueError("A document ID is required.")
        if self.store is None and (
            self.index_path.with_suffix(".faiss").exists()
            or self.data_path.exists()
        ):
            self.load()

        manifest = self.get_manifest()
        if any(not isinstance(item, dict) for item in manifest):
            raise RuntimeError("The document manifest contains an invalid entry.")
        remaining_manifest = [
            item for item in manifest if item.get("sha256") != document_id
        ]
        manifest_changed = len(remaining_manifest) != len(manifest)

        if self.store is None:
            if not manifest_changed:
                return 0
            self._persist_document_deletion(None, remaining_manifest, False)
            return 0

        removed_content: set[bytes] = set()
        retained_content: set[bytes] = set()
        retained_documents: dict[str, Document] = {}
        retained_mapping: dict[int, str] = {}
        removed_count = 0
        new_index = faiss.IndexFlatIP(self.store.index.d)

        for index_number in range(self.store.index.ntotal):
            docstore_id = self.store.index_to_docstore_id.get(index_number)
            if docstore_id is None:
                raise RuntimeError("The local FAISS document index is inconsistent.")
            document = self.store.docstore.search(docstore_id)
            if not isinstance(document, Document):
                raise RuntimeError("The local FAISS document index is inconsistent.")
            if document.metadata.get("document_id") == document_id:
                removed_count += 1
                removed_content.add(self._embedding_key(document.page_content))
                continue

            vector = np.asarray(
                [self.store.index.reconstruct(index_number)], dtype=np.float32
            )
            new_index.add(vector)
            new_index_number = len(retained_mapping)
            retained_mapping[new_index_number] = docstore_id
            retained_documents[docstore_id] = document
            retained_content.add(self._embedding_key(document.page_content))

        if not removed_count and not manifest_changed:
            return 0
        if not removed_count:
            self._persist_document_deletion(None, remaining_manifest, False)
            return 0

        new_store = FAISS(
            embedding_function=self.embeddings,
            index=new_index,
            docstore=InMemoryDocstore(retained_documents),
            index_to_docstore_id=retained_mapping,
            normalize_L2=False,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        )
        self._persist_document_deletion(new_store, remaining_manifest, True)
        self.store = new_store
        for key in removed_content - retained_content:
            self._document_embedding_cache.pop(key, None)
        return removed_count

    def _persist_document_deletion(
        self,
        store: FAISS | None,
        manifest: list[dict],
        update_index: bool,
    ) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        staged_files: list[tuple[Path, Path]] = []
        targets = [self.manifest_path]
        if update_index:
            targets.extend((self.index_path.with_suffix(".faiss"), self.data_path))

        backups: dict[Path, Path | None] = {}
        replaced: list[Path] = []
        preserve_backups = False
        try:
            for target in targets:
                if target.exists():
                    backup = target.with_name(f".{target.name}.{token}.bak")
                    shutil.copy2(target, backup)
                    backups[target] = backup
                else:
                    backups[target] = None

            manifest_stage = self.manifest_path.with_name(
                f".{self.manifest_path.name}.{token}.tmp"
            )
            staged_files.append((manifest_stage, self.manifest_path))
            manifest_stage.write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

            if update_index:
                if store is None:
                    raise RuntimeError("The replacement FAISS index is unavailable.")
                index_path = self.index_path.with_suffix(".faiss")
                index_stage = index_path.with_name(f".{index_path.name}.{token}.tmp")
                staged_files.append((index_stage, index_path))
                faiss.write_index(store.index, str(index_stage))

                data_stage = self.data_path.with_name(
                    f".{self.data_path.name}.{token}.tmp"
                )
                staged_files.append((data_stage, self.data_path))
                records = []
                for index_number in range(store.index.ntotal):
                    docstore_id = store.index_to_docstore_id.get(index_number)
                    document = (
                        store.docstore.search(docstore_id)
                        if docstore_id is not None
                        else None
                    )
                    if not isinstance(document, Document):
                        raise RuntimeError(
                            "The replacement FAISS document index is inconsistent."
                        )
                    records.append(
                        {
                            "id": docstore_id,
                            "page_content": document.page_content,
                            "metadata": document.metadata,
                        }
                    )
                data_stage.write_text(json.dumps(records), encoding="utf-8")

            for staged, target in staged_files:
                staged.replace(target)
                replaced.append(target)
        except Exception as exc:
            rollback_errors = []
            for target in reversed(replaced):
                backup = backups.get(target)
                try:
                    if backup is None:
                        target.unlink()
                    else:
                        backup.replace(target)
                        backups[target] = None
                except FileNotFoundError:
                    pass
                except OSError as rollback_error:
                    rollback_errors.append(rollback_error)
            if rollback_errors:
                preserve_backups = True
                raise RuntimeError(
                    "Could not safely update the document index, and rollback "
                    f"was incomplete: {rollback_errors[0]}"
                ) from exc
            raise RuntimeError(
                f"Could not safely update the document index: {exc}"
            ) from exc
        finally:
            for staged, _ in staged_files:
                try:
                    staged.unlink()
                except FileNotFoundError:
                    pass
                except OSError as cleanup_error:
                    warnings.warn(
                        f"Could not remove temporary document-index file "
                        f"{staged}: {cleanup_error}",
                        RuntimeWarning,
                    )
            for backup in backups.values():
                if backup is not None and not preserve_backups:
                    try:
                        backup.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError as cleanup_error:
                        warnings.warn(
                            f"Could not remove temporary document-index backup "
                            f"{backup}: {cleanup_error}",
                            RuntimeWarning,
                        )

    def clear(self) -> None:
        self.store = None
        self._document_embedding_cache.clear()
        self._query_embedding_cache.clear()
        for path in (
            self.index_path.with_suffix(".faiss"),
            self.data_path,
            self.manifest_path,
        ):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
