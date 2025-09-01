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
set_debug(False)    # turn it off
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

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
                 vector_store,
                 reranker: str, 
                 k1: int):
        self.vector_store = vector_store
        self.client = OpenAI(base_url='http://localhost:11434/v1/', api_key='ollama')
        self.k1 = k1
        self.faiss_retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": self.k1})
        self.k2 = 10 # Default k2 value
        self.reranker_name = reranker
        self.tokenizer, self.reranker = load_reranker(self.reranker_name)
        self.mes20 = ""
        self.mes15 = ""
        self.mes10 = ""

    # def Reranking(self, query: str, candidates: list[str]):
    #     pairs = [[query, doc.page_content] for doc in candidates]
    #     with torch.no_grad():
    #         inputs  = self.tokenizer(
    #             pairs,
    #             padding=True,
    #             truncation=True,
    #             max_length=4096,
    #             return_tensors="pt"
    #         ).to("cuda")

    #         first_device = next(self.reranker.parameters()).device
    #         inputs = {k: v.to(first_device) for k, v in inputs.items()}

    #         # model outputs a single relevance logit for each pair
    #         scores = self.reranker(**inputs).logits.squeeze(-1)

    #     k = min(self.k2, len(scores))
    #     scores_cpu = scores.detach().cpu()
    #     ranked_idx  = scores_cpu.argsort(descending=True)[:k].tolist()
    #     top_scores  = scores_cpu[ranked_idx].tolist()
    #     top_ids    = [candidates[i].metadata["aid"] for i in ranked_idx]
    #     torch.cuda.empty_cache()
    #     return top_ids

    def Reranking_Batch(self, query: str, candidates: list[str], batch_size: int = 50):
        all_scores = []
        all_indices = []
        for i in range(0, len(candidates), batch_size):
            batch_candidates = candidates[i:i + batch_size]
            batch_indices = list(range(i, min(i + batch_size, len(candidates))))
            pairs = [[query, doc.page_content] for doc in batch_candidates]
            with torch.no_grad():
                inputs = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    # max_length=4096,
                    max_length=512,
                    return_tensors="pt"
                ).to("cuda")

                first_device = next(self.reranker.parameters()).device
                inputs = {k: v.to(first_device) for k, v in inputs.items()}

                batch_scores = self.reranker(**inputs).logits.squeeze(-1)
                
            all_scores.extend(batch_scores.detach().cpu().tolist())
            all_indices.extend(batch_indices)
            
            torch.cuda.empty_cache()
        
        # Convert to tensors for ranking
        scores_tensor = torch.tensor(all_scores)
        
        k = min(self.k2, len(scores_tensor))
        ranked_idx = scores_tensor.argsort(descending=True)[:k].tolist()
        top_scores = scores_tensor[ranked_idx].tolist()
        top_ids = [candidates[i].metadata["aid"] for i in ranked_idx]
        
        return top_ids


    def RAGging(self, item):
        question = item['question']
        qid = item['id']
        relevant_laws = item['relevant_laws']
        reference = self.faiss_retriever.invoke(question)
        reranked = self.Reranking_Batch(query=question, candidates=reference)
        # self.mes20 += json.dumps({"qid": qid, "relevant_laws": reranked}) + ",\n"
        # self.mes15 += json.dumps({"qid": qid, "relevant_laws": reranked[:15]}) + ",\n"
        self.mes10 += json.dumps({"qid": qid, "relevant_laws": reranked[:10]}) + ",\n"
        return 
    
    def execution(self, data, path):
        # reset_file(path + f"_{self.k1}_20" + "/results.json")
        # reset_file(path + f"_{self.k1}_15" + "/results.json")
        reset_file(path + f"_{self.k1}_10" + "/results.json")

        # self.mes15 = "[\n"
        # self.mes20 = "[\n"
        self.mes10 = "[\n"
        # for item in tqdm(data, desc="Processing"):
        #     eval = self.RAGging(item)
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_row_processor = {executor.submit(self.RAGging, item): item for item in data}
            for future in tqdm(as_completed(future_to_row_processor), total=len(data), desc="Processing: "):
                eval = future.result()
        # self.mes20 = self.mes20[:-2] + "\n]"
        # self.mes15 = self.mes15[:-2] + "\n]"
        self.mes10 = self.mes10[:-2] + "\n]"

        # log_to_file(log_dir=path + f"_{self.k1}_20" + "/results.json", message=self.mes20)
        # log_to_file(log_dir=path + f"_{self.k1}_15" + "/results.json", message=self.mes15)
        log_to_file(log_dir=path + f"_{self.k1}_10" + "/results.json", message=self.mes10)

def main():
    with open('dataset/raw/public_test.json', 'r', encoding='utf-8') as file:
        data = json.load(file)
    
    reranker_list = [
        # "namdp-ptit/ViRanker",
        "src/training/models/viranker-attempt5/checkpoint-21900",
        "src/training/models/viranker-attempt5/checkpoint-43800",
    ]

    for reranker in reranker_list:
        path = "src/models/phase2/logs/attempt5/" + reranker.rsplit('/', 1)[-1] + "/"
        for k1 in [100, 150, 200]:
            vector_store=vlsp_faiss(embedder = "src/training/models/gte-multilingual-base-E2")
            Evaluator(reranker=reranker, 
                    k1=k1,
                    vector_store=vector_store).execution(data, path) # 100 docs
        
if __name__ == "__main__":
    main()

# CUDA_VISIBLE_DEVICES=0,1 python -m accelerate.commands.launch --module --num_processes=2 src.models.phase2.rerank_test
# python -m accelerate.commands.launch --module --num_processes=1 src.models.phase2.rerank_test
