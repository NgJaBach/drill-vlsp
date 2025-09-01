import pandas as pd
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from ...utils.faissdb import vlsp_faiss
from tqdm import tqdm
from openai import OpenAI
from ...utils.logging import reset_file, log_to_file

class Evaluator:
    def __init__(self, vector_store, k_docs: int, log_dir: str = "src/models/phase1/logs/backlog.txt"):
        self.vector_store = vector_store
        self.k_docs = k_docs
        self.faiss_retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": self.k_docs})
        self.log_dir = log_dir

    def RAGging(self, item):
        question = item['question']
        qid = item['id']
        reference = self.faiss_retriever.invoke(question)
        # print(reference)
        predicted = []
        for content in reference:
            metadata = content.metadata
            predicted.append(metadata['aid'])
        return {"qid": qid, "relevant_laws": predicted}

    def execution(self, data):
        reset_file(self.log_dir)
        message = "[\n"  
        with ThreadPoolExecutor(max_workers=40) as executor:
            future_to_row_processor = {executor.submit(self.RAGging, item): item for item in data}
            for future in tqdm(as_completed(future_to_row_processor), total=len(data), desc="Processing: "):
                eval = future.result()
                message += json.dumps(eval) + ",\n"
        message = message[:-2] + "\n]"
        log_to_file(log_dir=self.log_dir, message=message)

with open('dataset/raw/public_test.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

bi_list = [
    "src/training/models/gte-multilingual-base-E2"
    ]

for embedder in bi_list:
    vector_store=vlsp_faiss(embedder = embedder,
                            splitting=False,
                            save=True,
                            # df_dir=,
                            # text_splitter=,
                            )
    log_dir = "src/models/phase1/logs/" + embedder.rsplit('/', 1)[-1] + "/results.json"
    reset_file(log_dir)
    Evaluator(k_docs=200, log_dir=log_dir, vector_store=vector_store).execution(data)

# python -m src.training.finetune_bi && python -m src.models.phase1.faiss_test