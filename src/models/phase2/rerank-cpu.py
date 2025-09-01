import json
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from ...utils.logging import log_to_file, reset_file
from langchain.globals import set_debug
set_debug(False)    # turn it off

thumb = []
bucket = {}

class Evaluator:
    def __init__(self, log_dir: str):
        self.log_dir = log_dir

    def RAGging(self, item):
        qid = item['qid']
        question = bucket[qid]
        relevant_laws = item['relevant_laws']
        return {"qid": qid, "relevant_laws": relevant_laws[:2]}     #

    def execution(self, data):
        message = "[\n"
        with ThreadPoolExecutor(max_workers=5) as executor:
            future_to_row_processor = {executor.submit(self.RAGging, item): item for item in data}
            for future in tqdm(as_completed(future_to_row_processor), total=len(data), desc="Processing: "):
                eval = future.result()
                message += json.dumps(eval) + ",\n"

        message = message[:-2] + "\n]"
        log_to_file(log_dir=self.log_dir, message=message)

def init():
    with open("dataset/raw/legal_corpus.json", 'r', encoding='utf-8') as file:
        data = json.load(file)

    for item in tqdm(data, desc="Processing Init 1"):
        content = item['content']
        for entity in content:
            law = entity['content_Article'].replace('\r', ' ').replace('\n', ' ').replace('\t', ' ')
            thumb.append(law)

    with open('dataset/raw/public_test.json', 'r', encoding='utf-8') as file:
        data = json.load(file)

    for item in tqdm(data, desc="Processing Init 2"):
        id = item['id']
        question = item['question']
        bucket[id] = question

def main():
    init()

    with open('src/models/phase2/logs/Attempt4/checkpoint-21900/_150_10/results.json', 'r') as file:
        data = json.load(file)
    log_dir = "src/models/phase2/logs/single/results.json" 
    reset_file(log_dir)
    Evaluator(log_dir=log_dir).execution(data)
        
if __name__ == "__main__":
    main()

# python -m src.models.phase2.rerank-cpu