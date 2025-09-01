import os
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

class ST_Embeddings(Embeddings):
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",              # "cpu", "cuda:0", "mps" …
        normalize_embeddings: bool = True,
        trust_remote_code: bool = True,
    ):
        self.model = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=trust_remote_code,
        )
        self.normalize = normalize_embeddings

    # internal helper -------------------------------------------------
    def _encode(self, texts):
        vecs = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return vecs.tolist()              # LangChain expects python lists

    # official Embeddings interface -----------------------------------
    def embed_documents(self, texts):     # list[str] -> list[list[float]]
        return self._encode(texts)

    def embed_query(self, text):          # str -> list[float]
        return self._encode([text])[0]

    # backwards-compat: make the object itself callable ---------------
    def __call__(self, text):            # <- used by today’s FAISS code
        return self.embed_query(text)

model_kwargs = {
    "device": "gpu",
    "trust_remote_code": True,
}

encode_kwargs = {                # how the model is called
    "normalize_embeddings": True # cosine search → unit-length vectors
}

def create_embedder(embedder: str):
    try:
        return HuggingFaceEmbeddings(
            model_name     = embedder,
            model_kwargs   = model_kwargs,
            encode_kwargs  = encode_kwargs
        )
    except:
        return ST_Embeddings(
            model_name           = embedder,
            device               = "cuda",          # or "cpu"
            normalize_embeddings = True,
            trust_remote_code    = True,
        )

def create_faiss_cpu(embedder = "Alibaba-NLP/gte-multilingual-base"):
    embeddings = create_embedder(embedder)

    embedding_vec = embeddings.embed_query("test")
    dim = len(embedding_vec)
    index = faiss.IndexFlatIP(dim)

    return FAISS(
        embedding_function   = embeddings,
        index                = index,
        docstore             = InMemoryDocstore(),
        index_to_docstore_id = {},       # filled automatically
        normalize_L2         = True      # tells FAISS vectors are unit-length
    )

def create_faiss(embedder = "Alibaba-NLP/gte-multilingual-base"):
    embeddings = create_embedder(embedder)

    embedding_vec = embeddings.embed_query("test")
    dim = len(embedding_vec)
    
    # Create CPU index first
    cpu_index = faiss.IndexFlatIP(dim)
    
    # Set up multiple GPU resources
    ngpus = faiss.get_num_gpus()
    resources = [faiss.StandardGpuResources() for _ in range(ngpus)]
    
    # Create vectors for GPU resources and devices
    vres = faiss.GpuResourcesVector()
    vdev = faiss.Int32Vector()
    
    for i, res in enumerate(resources):
        vdev.push_back(i)
        vres.push_back(res)
    
    # Convert to multi-GPU index
    gpu_index = faiss.index_cpu_to_gpu_multiple(vres, vdev, cpu_index)

    return FAISS(
        embedding_function   = embeddings,
        index                = gpu_index,
        docstore             = InMemoryDocstore(),
        index_to_docstore_id = {},
        normalize_L2         = True
    )

def load(embedder: str = "Alibaba-NLP/gte-multilingual-base"):
    embeddings = create_embedder(embedder)
    faiss_dir = "dataset/processed/faissdb/" + embedder.rsplit('/', 1)[-1]
    if os.path.exists(faiss_dir):
        return FAISS.load_local(faiss_dir, embeddings, allow_dangerous_deserialization=True)
    else:
        return -1
    
def vlsp_faiss(embedder: str = "Alibaba-NLP/gte-multilingual-base", 
               df_dir: str = "dataset/processed/legal_corpus.pkl", 
               text_splitter = RecursiveCharacterTextSplitter(chunk_size=8000, chunk_overlap=1600),
               splitting: bool = True,
               save: bool = True):
    faissdb = load(embedder)
    if faissdb != -1:
        return faissdb
    df = pd.read_pickle(df_dir)

    vector_store = create_faiss(embedder=embedder)

    batch = []
    if splitting:
        for i, row in tqdm(df.iterrows(), desc="Vectorizing... ", unit="doc", total=len(df)):
            doc = Document(page_content=row['law'], metadata={"law_id": row['law_id'], "aid": row['aid']})
            chunks = text_splitter.split_documents([doc])
            batch.extend(chunks)
            if len(batch) >= 2048:          # tune batch size
                vector_store.add_documents(batch)
                batch = []
    else:
        for i, row in tqdm(df.iterrows(), desc="Vectorizing... ", unit="doc", total=len(df)):
            doc = Document(page_content=row['law'], metadata={"law_id": row['law_id'], "aid": row['aid']})
            batch.extend([doc])
            if len(batch) >= 2048:          # tune batch size
                vector_store.add_documents(batch)
                batch = []
    if batch:
        vector_store.add_documents(batch)

    if save == True:
        vector_store.index = faiss.index_gpu_to_cpu(vector_store.index)
        faiss_dir = "dataset/processed/faissdb/" + embedder.rsplit('/', 1)[-1] + ("-splitted" if splitting else "")
        os.makedirs(os.path.dirname(faiss_dir), exist_ok=True)
        vector_store.save_local(faiss_dir)
    return vector_store

