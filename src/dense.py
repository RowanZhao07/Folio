# -*- coding: utf-8 -*-
"""稠密检索 + 向量库（v2，课程任务一/二升级）。

对应《深入理解 AI Agent》3.2.2 节（稠密嵌入）：
    - 用 bge-small-zh-v1.5 把文本映射为向量，语义相近的向量余弦相似度更高；
    - 向量库使用 Chroma（持久化 + 元数据管理），并提供 numpy 回退（无 chromadb 时）。

查询时与文档使用同一嵌入模型编码（课程指导书要求），并对查询加 BGE 查询指令前缀。
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .chunker import Chunk

logger = logging.getLogger(__name__)

# BGE 中文模型的查询指令前缀（模型卡推荐）
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
ONNX_BGE_PATH = Path(__file__).resolve().parents[1] / 'models/bge-small-zh-v1.5-onnx/onnx/model.onnx'


class OnnxBgeEncoder:
    """Run the FP32 export with the original BGE tokenizer, CLS pooling and L2 norm."""

    def __init__(self, path):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from tokenizers.normalizers import BertNormalizer

        tokenizer_path = hf_hub_download('BAAI/bge-small-zh-v1.5', 'tokenizer.json',
                                         local_files_only=True)
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        # sentence_bert_config.json overrides the raw tokenizer's lowercase=False.
        self.tokenizer.normalizer = BertNormalizer(lowercase=True)
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id('[PAD]'), pad_token='[PAD]')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])

    def embed(self, texts, is_query):
        batches = []
        for start in range(0, len(texts), 16):
            encodings = self.tokenizer.encode_batch(texts[start:start+16])
            if not is_query and any(item.overflowing for item in encodings):
                raise ValueError('文档片段超过嵌入上限，请先按token切分')
            inputs = {name: np.asarray([getattr(item, field) for item in encodings], dtype=np.int64)
                      for name, field in [('input_ids', 'ids'), ('attention_mask', 'attention_mask'),
                                          ('token_type_ids', 'type_ids')]}
            cls = self.session.run(['last_hidden_state'], inputs)[0][:, 0, :]
            batches.append(cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12))
        return np.concatenate(batches) if batches else np.empty((0, 512), dtype=np.float32)


class DenseRetriever:
    """稠密检索器：sentence-transformers 嵌入 + Chroma/numpy 向量库。"""

    def __init__(
        self,
        model_name: str,
        store: str = "chroma",
        persist_dir: Optional[Path] = None,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
    ):
        self.model_name = model_name
        self.store = store
        self.persist_dir = persist_dir
        self.query_instruction = query_instruction
        self._model = None
        self._onnx = None
        self._try_onnx = False
        self._chunks_by_id: Dict[str, Chunk] = {}
        self._chunks: List[Chunk] = []
        self._collection = None
        self._lock = threading.RLock()
        self._embeddings = None
        self._ids = None

    # ---------------- 嵌入模型 ----------------
    @property
    def model_ready(self) -> bool:
        """Whether an embedding encoder has been loaded in this process."""
        return self._model is not None or self._onnx is not None

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "缺少依赖 sentence-transformers（含 torch），请执行："
                "pip install torch --index-url https://download.pytorch.org/whl/cpu && "
                "pip install sentence-transformers"
            ) from e
        logger.info("加载嵌入模型：%s", self.model_name)
        self._model = SentenceTransformer(self.model_name, local_files_only=True)
        return self._model

    def embed(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        with self._lock:
            if is_query:
                texts = [self.query_instruction + t for t in texts]
            if self._try_onnx:
                self._try_onnx = False
                try:
                    self._onnx = OnnxBgeEncoder(ONNX_BGE_PATH)
                except Exception as exc:
                    logger.warning('ONNX 编码器加载失败，使用原 BGE 编码器：%s', exc)
            if self._onnx is not None:
                return self._onnx.embed(texts, is_query)
            model = self._load_model()
            # Queries may be abbreviated; indexed knowledge must never be
            # silently truncated by SentenceTransformer.
            if not is_query:
                too_long=[i for i,text in enumerate(texts) if len(model.tokenizer.encode(text,add_special_tokens=True))>model.max_seq_length]
                if too_long:raise ValueError(f'文档片段超过嵌入上限，请先按token切分：{too_long[:5]}')
            return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    # ---------------- 建库 ----------------
    def build(self, chunks: List[Chunk]) -> None:
        self._chunks = chunks
        self._chunks_by_id = {c.chunk_id: c for c in chunks}
        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        logger.info("生成 %d 个块向量（%s）…", len(chunks), self.model_name)
        embeddings = self.embed(texts, is_query=False)

        if self.store == "chroma":
            try:
                self._build_chroma(ids, embeddings)
                return
            except Exception as e:  # chromadb 不可用/失败 → numpy 回退
                logger.warning("Chroma 不可用，回退到 numpy 向量库：%s", e)
                self.store = "numpy"
        self._build_numpy(ids, embeddings)

    def _build_chroma(self, ids: List[str], embeddings: np.ndarray) -> None:
        import chromadb

        client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = client.get_or_create_collection(
            name="manuals",
            metadata={"hnsw:space": "cosine"},
        )
        metadatas = [
            {
                "source": c.source,
                "page_no": int(c.page_no),
                "section": (c.section or "")[:200],
                "char_len": int(c.char_len),
            }
            for c in self._chunks
        ]
        # 幂等：先按 id 清空旧数据再写入（chromadb 不允许 where={} 全删）
        existing = self._collection.get()["ids"]
        if existing:
            self._collection.delete(ids=existing)
        # Chroma has a per-request batch limit; larger manual sets must not
        # silently switch backends because one add() exceeded that limit.
        for start in range(0,len(ids),512):
            end=start+512
            self._collection.add(ids=ids[start:end],embeddings=embeddings[start:end].tolist(),
                metadatas=metadatas[start:end],documents=[c.text for c in self._chunks[start:end]])
        logger.info("Chroma 向量库已写入 %d 条向量 → %s", len(ids), self.persist_dir)

    def _build_numpy(self, ids: List[str], embeddings: np.ndarray) -> None:
        if self.persist_dir is None:
            raise ValueError("numpy 向量库需要 persist_dir")
        self.persist_dir = Path(self.persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.persist_dir / "dense_emb.npy", embeddings)
        np.save(self.persist_dir / "dense_ids.npy", np.array(ids, dtype=object))
        logger.info("numpy 向量库已写入 %d 条向量 → %s", len(ids), self.persist_dir)

    # ---------------- 检索 ----------------
    def search(self, query: str, top_k: int = 5, sources=None) -> List[Tuple[Chunk, float]]:
        qvec = self.embed([query], is_query=True)[0]
        if self.store == "chroma" and self._collection is not None:
            return self._search_chroma(qvec, top_k, sources)
        return self._search_numpy(qvec, top_k, sources)

    def _search_chroma(self, qvec: np.ndarray, top_k: int, sources=None) -> List[Tuple[Chunk, float]]:
        if sources is not None and not sources:
            return []
        kwargs = {"where": {"source": {"$in": list(sources)}}} if sources is not None else {}
        res = self._collection.query(
            query_embeddings=[qvec.tolist()], n_results=top_k,
            include=["distances", "metadatas"], **kwargs,
        )
        out: List[Tuple[Chunk, float]] = []
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for cid, d in zip(ids, dists):
            chunk = self._chunks_by_id.get(cid)
            if chunk is not None:
                # cosine 空间下 distance=1-similarity → similarity=1-distance
                out.append((chunk, float(1.0 - d)))
        return out

    def _search_numpy(self, qvec: np.ndarray, top_k: int, sources=None) -> List[Tuple[Chunk, float]]:
        if self._embeddings is None:
            self._embeddings = np.load(self.persist_dir / "dense_emb.npy", mmap_mode="r")
            self._ids = list(np.load(self.persist_dir / "dense_ids.npy", allow_pickle=True))
        emb, ids = self._embeddings, self._ids
        sims = emb @ qvec  # 已归一化，点积即余弦
        if sources is not None:
            allowed = set(sources)
            sims = np.array([s if self._chunks_by_id[cid].source in allowed else -np.inf for cid, s in zip(ids, sims)])
        order = np.argsort(-sims)[:top_k]
        return [(self._chunks_by_id[ids[i]], float(sims[i])) for i in order if ids[i] in self._chunks_by_id and np.isfinite(sims[i])]

    # ---------------- 加载（跨进程复用已建向量库） ----------------
    def load(self) -> None:
        """从 persist_dir 加载已有向量库（模型仍按需加载）。"""
        self._try_onnx = self.model_name == 'BAAI/bge-small-zh-v1.5' and ONNX_BGE_PATH.is_file()
        if self.store == "chroma":
            import chromadb
            client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = client.get_collection("manuals")
        # numpy 版无需预加载，检索时直接读 .npy

    def set_chunks(self, chunks: List[Chunk]) -> None:
        """注入 chunk 对象，用于把向量 id 映射回 Chunk。"""
        self._chunks = chunks
        self._chunks_by_id = {c.chunk_id: c for c in chunks}
