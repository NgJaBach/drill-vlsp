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

def debating(query: str, law: str, llm_name: str):
    common = f"""
[LEGAL QUERY]
{query}

[LAW ARTICLE]
{law}

[DEFINITION OF "RELEVANT"]
The [LAW ARTICLE] is "relevant" to the [LEGAL QUERY] **only if** the query can be answered YES or NO **solely** from the text and meaning of the [LAW ARTICLE], without any external facts, unstated assumptions, or interpretations beyond the text.

[GLOBAL RULES FOR ALL ROLES]
1) Use only the [LAW ARTICLE]. Do not use outside sources or facts.
2) Ground every claim in exact text spans.
3) Do not make-up facts. If the query requires facts not in the [LAW ARTICLE], say so.
4) Avoid paraphrasing that changes meaning. Prefer direct quotes or near-quotes.
5) If no strong arguments exist for your side, say so explicitly (do not fabricate).
6) Keep outputs clean and concise, get straigth to the point.
"""
    
    support = f"""
{common}

[INSTRUCTION]
ROLE: Support Team
GOAL: Present every plausible **pro-relevance** argument grounded exclusively in the [LAW ARTICLE]. If there are no strong pro arguments, say so.
"""
    support_response = ask(llm_name=llm_name, user=support)

    refute = f"""
{common}

<<<< SUPPORT START
{support_response}
SUPPORT END >>>>

[INSTRUCTION]
ROLE: Refutation Team
GOAL: Fairly but rigorously challenge the Support side's relevance arguments using only the [LAW ARTICLE]. Concede any Support points that are truly strong.
"""
    refute_response = ask(llm_name=llm_name, user=refute)

    judge = f"""
{common}

<<<< SUPPORT START
{support_response}
SUPPORT END >>>>

<<<< REFUTE START
{refute_response}
REFUTE END >>>>

[INSTRUCTION]
ROLE: Judge (Neutral Arbiter)

DECISION RULE:
Read the arguments from both side.
Answer YES only if the [LAW ARTICLE], taken literally (including its own definitions), **by itself** allows a determinate YES or NO to the [LEGAL QUERY] with no external facts or assumptions. Otherwise answer NO.

[OUTPUT RULES]
- Output ONE word only: YES or NO.
- No punctuation, no explanations, no extra text.
"""
    
    log_to_file(log_dir=backlog, message="===\n@Support: " + support_response + "\n@Refute: " + refute_response + "\n")
    for attempt in range(3):
        judge_response = ask(llm_name=llm_name, user=judge, max_token=3).upper()
        if "YES" in judge_response:
            return 1
        if "NO" in judge_response:
            return 0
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
            scores += debating(query=query, law=law, llm_name=self.llm)
        return scores
    
    def Voting(self, query: str, laws: list[int]):
        records = []
        for id in laws:
            score = self.Grading(query=query, id=id)
            records.append((id, score))
        records = sorted(records, key=lambda t: t[1], reverse=True)
        threshold = self.n_votes / 2
        voted = []
        for law, score in records:
            if score >= threshold:
                voted.append(law)
        if len(voted) == 0:
            voted = [law for law, score in records[:2]]
        log_to_file(backlog, f"===\n{records}\nSelect: {len(voted)}\n===\n")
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

def phase4():
    print("ARCANA SLAVE!")

    init()

    with open("src/models/full-pipeline/process_data/voting/results.json", 'r') as file:
        data = json.load(file)

    log_dir = "src/models/full-pipeline/process_data/voting-debate/results.json"
    reset_file(log_dir)
    reset_file(backlog)
    Evaluator(log_dir=log_dir, 
            n_votes=3,
            llm="qwen2.5:14b"
            ).execution(data)
        
if __name__ == "__main__":
    phase4()

# python -m src.models.full-pipeline.voting-debate