"""SQLite persistence for documents, chunks and cached embeddings."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from .chunking import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY, title TEXT, path TEXT, n_pages INTEGER, n_chunks INTEGER, added_at REAL);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY, doc_id TEXT, ord INTEGER, text TEXT, section TEXT,
  page_start INTEGER, page_end INTEGER, kind TEXT, meta TEXT);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS embeddings (
  chunk_id TEXT, encoder TEXT, dim INTEGER, vec BLOB, PRIMARY KEY (chunk_id, encoder));
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(path), check_same_thread=False)
        self.con.executescript(SCHEMA)

    def add_document(self, doc, chunks: list[Chunk]):
        with self.con:
            self.con.execute("DELETE FROM chunks WHERE doc_id=?", (doc.doc_id,))
            self.con.execute(
                "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?)",
                (doc.doc_id, doc.title, doc.path, doc.n_pages, len(chunks), time.time()))
            self.con.executemany(
                "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                [(c.chunk_id, c.doc_id, c.ord, c.text, c.section, c.page_start, c.page_end, c.kind,
                  json.dumps(c.meta)) for c in chunks])

    def remove_document(self, doc_id: str):
        with self.con:
            ids = [r[0] for r in self.con.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,))]
            self.con.executemany("DELETE FROM embeddings WHERE chunk_id=?", [(i,) for i in ids])
            self.con.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self.con.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    def documents(self) -> list[dict]:
        cur = self.con.execute("SELECT doc_id, title, path, n_pages, n_chunks, added_at FROM documents ORDER BY added_at")
        return [dict(zip(["doc_id", "title", "path", "n_pages", "n_chunks", "added_at"], r)) for r in cur]

    def chunks(self) -> list[Chunk]:
        titles = {d["doc_id"]: d["title"] for d in self.documents()}
        cur = self.con.execute(
            "SELECT chunk_id, doc_id, text, section, page_start, page_end, kind, ord, meta FROM chunks ORDER BY doc_id, ord")
        return [Chunk(cid, did, titles.get(did, did), t, sec, ps, pe, kind, o, json.loads(m or "{}"))
                for cid, did, t, sec, ps, pe, kind, o, m in cur]

    def get_embeddings(self, chunk_ids: list[str], encoder: str) -> dict[str, np.ndarray]:
        out = {}
        cur = self.con.execute("SELECT chunk_id, vec FROM embeddings WHERE encoder=?", (encoder,))
        wanted = set(chunk_ids)
        for cid, blob in cur:
            if cid in wanted:
                out[cid] = np.frombuffer(blob, dtype=np.float32)
        return out

    def put_embeddings(self, chunk_ids: list[str], encoder: str, vecs: np.ndarray):
        with self.con:
            self.con.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?)",
                [(cid, encoder, int(v.shape[0]), np.asarray(v, np.float32).tobytes()) for cid, v in zip(chunk_ids, vecs)])

    def get_kv(self, key: str, default=None):
        r = self.con.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    def put_kv(self, key: str, value):
        with self.con:
            self.con.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, json.dumps(value)))
