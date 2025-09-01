import json
import os
from ...utils.faissdb import vlsp_faiss
from ...utils.logging import log_to_file, reset_file
from tqdm import tqdm
from openai import OpenAI
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain.globals import set_debug
from langchain.schema import Document
set_debug(False)    # turn it off
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

thumb = []
bucket = {}

def load_reranker(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path, 
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_name_or_path}")
    print(f"Total parameters: {total_params:,}")  
    return tokenizer, model

class Evaluator:
    def __init__(self, 
                 reranker: str, 
                 k: int,
                 save_dir: str):
        self.k = k
        self.reranker_name = reranker
        self.tokenizer, self.reranker = load_reranker(self.reranker_name)
        self.save_dir = save_dir

    def Reranking_Batch(self, query: str, candidates: list[Document], batch_size: int = 50):
        all_scores = []
        for i in range(0, len(candidates), batch_size):
            batch_candidates = candidates[i:i + batch_size]
            pairs = [[query, doc.page_content] for doc in batch_candidates]
            with torch.no_grad():
                inputs = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                ).to("cuda")

                first_device = next(self.reranker.parameters()).device
                inputs = {k: v.to(first_device) for k, v in inputs.items()}

                batch_scores = self.reranker(**inputs).logits.squeeze(-1)
                
            all_scores.extend(batch_scores.detach().cpu().tolist())
            
            torch.cuda.empty_cache()
        
        # Convert to tensors for ranking
        scores_tensor = torch.tensor(all_scores)
        
        pick = min(self.k, len(scores_tensor))
        ranked_idx = scores_tensor.argsort(descending=True)[:pick].tolist()
        top_ids = [candidates[i].metadata["qid"] for i in ranked_idx]
        
        return top_ids
    
    def RAGging(self, item):
        qid = item['qid']
        question = bucket[qid]
        relevant_laws = item['relevant_laws']
        candidates = [
            Document(
                page_content=thumb[law_id],
                metadata={"qid": law_id}
            )
            for law_id in relevant_laws
        ]
        reranked = self.Reranking_Batch(query=question, candidates=candidates)
        return json.dumps({"qid": qid, "relevant_laws": reranked}) + ",\n"
    
    def execution(self, data):
        reset_file(self.save_dir)
        message = "[\n"
        # for item in tqdm(data, desc="Processing"):
        #     eval = self.RAGging(item)
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_row_processor = {executor.submit(self.RAGging, item): item for item in data}
            for future in tqdm(as_completed(future_to_row_processor), total=len(data), desc="Processing: "):
                eval = future.result()
                message += eval
        message = message[:-2] + "\n]"
        log_to_file(log_dir=self.save_dir, message=message)

def init():
    with open("dataset/raw/legal_corpus.json", 'r', encoding='utf-8') as file:
        data = json.load(file)

    for item in tqdm(data, desc="Processing Init 1"):
        content = item['content']
        for entity in content:
            law = entity['content_Article'].replace('\r', ' ').replace('\n', ' ').replace('\t', ' ')
            thumb.append(law)

    with open('dataset/raw/private_test.json', 'r', encoding='utf-8') as file:
        data = json.load(file)

    for item in tqdm(data, desc="Processing Init 2"):
        id = item['qid']
        question = item['question']
        bucket[id] = question

def phase2():
    print("In the name of those buried in destiny, I shall make this oath to the light.")
    
    init()
    with open("src/models/full-pipeline/process_data/faiss/results.json", 'r', encoding='utf-8') as file:
        data = json.load(file) 
    Evaluator(reranker="src/training/models/viranker-attempt4/checkpoint-21900",
              k=10,
              save_dir="src/models/full-pipeline/process_data/rerank/results.json",
              ).execution(data)
        
if __name__ == "__main__":
    phase2()

# CUDA_VISIBLE_DEVICES=0,1 python -m accelerate.commands.launch --module --num_processes=2 src.models.phase2.rerank_test
# python -m accelerate.commands.launch --module --num_processes=1 src.models.phase2.rerank
