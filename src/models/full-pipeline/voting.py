import json
import os
from tqdm import tqdm
import random
from openai import OpenAI
import openai
import backoff
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from ...utils.logging import log_to_file, reset_file
from langchain.globals import set_debug
set_debug(False)    # turn it off
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

client = OpenAI(base_url='http://localhost:11434/v1/', api_key='ollama')
backlog = "src/models/full-pipeline/backlog.txt"
thumb = []
bucket = {}

@backoff.on_exception(
    backoff.expo,
    (openai.RateLimitError, openai.BadRequestError, openai.InternalServerError),
    max_time=999, max_tries=9999
)
def completions_with_backoff(**kwargs):
    return client.chat.completions.create(**kwargs)

def remove_reasoning(response_content: str) -> str:
    match = re.search(r"</think>\s*(.*)", response_content, re.DOTALL)
    if match:
        final_answer = match.group(1).strip()
        return final_answer
    else:
        return response_content.strip()

def ask(user: str, llm_name: str, max_token=128000) -> str:
    response = completions_with_backoff(
        model=llm_name,
        messages=[
            {"role": "user", "content": user},
        ],
        max_tokens=max_token,
        n=1,
        stop=None,
        temperature=0.7,
    ).choices[0].message.content
    # log_to_file(backlog, user + "\n\n" + "Answer: " + response + "\n=========\n")
    return remove_reasoning(response)

def qna_related(query: str, law: str, llm_name: str):
    prompt = f"""
[LEGAL QUERY]
{query}

[LAW ARTICLE]
{law}

[INSTRUCTION]
You are a legal expert. Decide if the Vietnamese [LAW ARTICLE] is relevant to the [LEGAL QUERY] based on this rule:
> "Relevant" means the query can be answered YES or NO solely based on the content and meaning of the [LAW ARTICLE], without requiring any external facts, assumptions, or interpretations beyond the text.

Output exactly one of these answers:
YES - The [LAW ARTICLE] alone is sufficient to give a definite YES or NO to the [LEGAL QUERY].
NO - The [LAW ARTICLE] does not address the subject of the [LEGAL QUERY] at all, or is clearly unrelated.
MAYBE - The [LAW ARTICLE] touches on the subject but is too vague, incomplete, or ambiguous to determine a definite YES or NO.

[OUTPUT RULES]:
- Output ONE word only: YES, NO, or MAYBE.
- No explanation.  
- No additional text.
- If you output anything else, it will be considered incorrect.
"""
    for attempt in range(3):
        respone = ask(user=prompt, llm_name=llm_name, max_token=3).upper()
        if "YES" in respone:
            return 1
        if "NO" in respone:
            return 0
        if "MAYBE" in respone:
            return 0.25
    return False

class Evaluator:
    def __init__(self,
                 n_votes: int,
                 log_dir: str,
                 llm: str):
        self.client = OpenAI(base_url='http://localhost:11434/v1/', api_key='ollama')
        self.n_votes = n_votes
        self.log_dir = log_dir
        self.llm = llm


    def Grading(self, query: str, id: int):
        law = thumb[id]
        scores = 0
        for attempt in range(self.n_votes):
            scores += qna_related(query=query, law=law, llm_name=self.llm)
        return scores
    
    def Voting(self, query: str, laws: list[int]):
        records = []
        for id in laws:
            score = self.Grading(query=query, id=id)
            records.append((id, score))
        records = sorted(records, key=lambda t: t[1], reverse=True)
        threshold = self.n_votes / 3 * 2
        voted = []
        for law, score in records:
            if score >= threshold or len(voted) < 4:
                voted.append(law)
        log_to_file(backlog, f"===\n{records}\Select: {len(voted)}\n===\n")
        return voted

    def RAGging(self, item):
        qid = item['qid']
        question = bucket[qid]
        relevant_laws = item['relevant_laws']
        voted = self.Voting(query=question, laws=relevant_laws)
        return {"qid": qid, "relevant_laws": voted}

    def execution(self, data):
        message = "[\n"
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_row_processor = {executor.submit(self.RAGging, item): item for item in data}
            for future in tqdm(as_completed(future_to_row_processor), total=len(data), desc="Processing: "):
                eval = future.result()
                message += json.dumps(eval) + ",\n"

        # for item in tqdm(data, desc="Processing"):
        #     eval = self.RAGging(item)
        #     message += json.dumps(eval) + ",\n"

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

    with open('dataset/raw/private_test.json', 'r', encoding='utf-8') as file:
        data = json.load(file)

    for item in tqdm(data, desc="Processing Init 2"):
        id = item['qid']
        question = item['question']
        bucket[id] = question

def phase3():
    print("Mark the hateful beings who stand before us; let your strength merge with mine, so that we may deliver the power of love to all!")

    init()

    with open("src/models/full-pipeline/process_data/rerank/results.json", 'r') as file:
        data = json.load(file)

    log_dir = "src/models/full-pipeline/process_data/voting/results.json"
    reset_file(log_dir)
    reset_file(backlog)
    Evaluator(log_dir=log_dir, 
            n_votes=5,
            llm="qwen2.5:14b"
            ).execution(data)
        
if __name__ == "__main__":
    phase3()

# python -m src.models.full-pipeline.faiss && python -m src.models.full-pipeline.rerank && python -m src.models.full-pipeline.voting 