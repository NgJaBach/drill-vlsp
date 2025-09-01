import json
import os
from tqdm import tqdm
from openai import OpenAI
import openai
import backoff
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from ...utils.logging import log_to_file, reset_file
from langchain.globals import set_debug
set_debug(False)    # turn it off
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

client = OpenAI(
    api_key="sk-d7eb684486f041f6a70bf8c145a73716", 
    base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
)

backlog = "src/models/phase3/logs/backlog.txt"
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

def ask(user: str, llm_name: str, max_token=100) -> str:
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

def qna_related(query: str, law: str, criteria: str, llm_name: str):
    prompt = f"""
[LEGAL QUERY]
{query}

[LAW ARTICLE]
{law}

[INSTRUCTION]
You're a legal expert, you task is to determine whether the Vietnamese [LAW ARTICLE] is related to the [LEGAL QUERY], according to the following criteria:
"{criteria}"

Answer with YES or NO, without any explanation.
"""
    for attempt in range(3):
        respone = ask(user=prompt, llm_name=llm_name)
        yes = ("YES" in respone)
        no  = ("NO" in respone)
        if yes == no:
            continue
        if yes:
            return True
        else:
            return False
    return False

class Evaluator:
    def __init__(self,
                 n_votes: int,
                 log_dir: str,
                 llm: str):
        # self.client = OpenAI(base_url='http://localhost:11434/v1/', api_key='ollama')
        self.n_votes = n_votes
        self.log_dir = log_dir
        self.llm = llm


    def Grading(self, query: str, id: int):
        law = thumb[id]
        criteria = "We call an article “Relevant” to a query if the query sentence can be answered Yes/No, entailed from the meaning of the article. "
        scores = 0
        for attempt in range(self.n_votes):
            if qna_related(query=query, law=law, criteria=criteria, llm_name=self.llm):
                scores += 1
        # return scores
        return (id, scores)
    
    def Voting_Stage1(self, query: str, laws: list[int]):
        records = []
        # for id in laws:
        #     score = self.Grading(query=query, id=id)
        #     records.append((id, score))
        
        with ThreadPoolExecutor(max_workers=len(laws)) as executor:
            future_to_row_processor = {executor.submit(self.Grading, query, id): id for id in laws}
            for future in as_completed(future_to_row_processor):
                eval = future.result()
                if eval[1] == 1:
                    records.append(eval[0])

        if len(records) == 0:
            return [laws[0]]
        return records

        records = sorted(records, key=lambda t: t[1], reverse=True)
        threshold = self.n_votes / 2
        voted = []
        for law, score in records:
            if score >= threshold:
                voted.append(law)
        if len(voted) == 0:
            voted = [law for law, score in records[:5]]
        log_to_file(backlog, f"===\n{records}\nVoting Stage 1: {voted}\nTotal: {len(voted)}\n===\n")
        return voted

    # def Voting_Stage2(self, query: str, laws: list[int]):
    #     threshold = self.n_votes / 2
    #     records = []
    #     for id in laws:
    #         score = self.Grading(query=query, id=id)
    #         records.append((id, score))
    #     records = sorted(records, key=lambda t: t[1], reverse=True)[:top_k]

        
    #     voted = [records[0][0]]
    #     for law, score in records[1:]:
    #         if score >= threshold:
    #             voted.append(law)
    #             if len(voted) == top_k:
    #                 break
    #     log_to_file(backlog, f"===\n{records}\nVoted: {len(voted)}\n===\n")
    #     return voted

    def RAGging(self, item):
        qid = item['qid']
        question = bucket[qid]
        relevant_laws = item['relevant_laws']
        voted = self.Voting_Stage1(query=question, laws=relevant_laws)
        return {"qid": qid, "relevant_laws": voted}

    def execution(self, data):
        message = "[\n"
        with ThreadPoolExecutor(max_workers=5) as executor:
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

    with open('dataset/raw/public_test.json', 'r', encoding='utf-8') as file:
        data = json.load(file)

    for item in tqdm(data, desc="Processing Init 2"):
        id = item['id']
        question = item['question']
        bucket[id] = question

def main():
    init()

    # with open('src/models/phase2/logs/Attempt4/checkpoint-21900/_150_10/results.json', 'r') as file:
    #     data = json.load(file)

    with open("src/models/phase2/logs/single/results.json", 'r') as file:
        data = json.load(file)
        
    llm = "qwen2.5-7b-instruct"
    log_dir = f"src/models/phase3/logs/" + f"{llm.replace('/', '-')}_ver6" + "/results.json"
    reset_file(log_dir)
    reset_file(backlog)
    Evaluator(log_dir=log_dir, 
            n_votes=1,
            llm=llm
            ).execution(data)
        
if __name__ == "__main__":
    main()

# python -m src.models.phase3.voting-api