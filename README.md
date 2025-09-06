My attempt at "VLSP 2025 Challenge on DRiLL: The challenge of Deep Retrieval in the expansive Legal Landscape", of which I placed rank 8th. I will continuously work on Post Private Test Phase to improve my result for the sake of curiousity!

## Task description
With the rapid advancement of artificial intelligence, particularly generative models in natural language processing (NLP) such as ChatGPT, DeepSeek, and Qwen, the demand for intelligent tools to process legal texts is growing significantly. While Legal NLP research has seen substantial progress in languages like English, Japanese, and Chinese, foundational research for Vietnamese legal text processing remains relatively underdeveloped. In this shared task, we introduce one of the first initiatives aimed at advancing Vietnamese Legal NLP. 

Information Retrieval (IR) is a core task in NLP, concerned with identifying which pieces of information are most relevant to a given query. In the legal domain, the Legal Document Retrieval task focuses on determining which legal articles are relevant to a specific legal question. The task can be formalized as follows: Given a set of questions Q = {q1, q2, ..., qn} and a corpus of articles A = {a1, a2, ..., an) the task is required to identify a a subset A′ ⊂ A where each article ai ∈ A' is considered “relevant” to the corresponding question q.

We call an article “Relevant” to a query if the query sentence can be answered Yes/No, entailed from the meaning of the article. 

## Result (Private Test Phase)

| #  | Participant   | Date              | ID     | F2-MACRO | PRECISION | RECALL |
|----|---------------|-------------------|--------|----------|-----------|--------|
| 🥇 | edmmm         | 2025-08-13 06:09 | 352904 | **0.7261** | 0.6773    | 0.7394 |
| 🥈 | unknow_123    | 2025-08-12 15:03 | 352595 | **0.6966** | 0.6222    | 0.7181 |
| 🥉 | ducanger      | 2025-08-12 18:21 | 352643 | **0.6955** | 0.5097    | 0.7653 |
| 4  | dinhanhx      | 2025-08-11 17:32 | 352240 | **0.6710** | 0.5509    | 0.7097 |
| 5  | fasterunited  | 2025-08-11 23:02 | 352352 | **0.6521** | 0.4153    | 0.7605 |
| 6  | truong13012004| 2025-08-11 09:46 | 352102 | **0.6495** | 0.4714    | 0.7172 |
| 7  | Almba         | 2025-08-09 20:06 | 351474 | **0.6425** | 0.4086    | 0.7498 |
| 8  | ngjabach      | 2025-08-13 06:18 | 352906 | **0.6280** | 0.4329    | 0.7077 |

## Result (Post Private Test Phase)


## 📦 Datasets & Checkpoints

Last updated: Sep 6, 2025

👉 [Google Drive Folder](https://drive.google.com/drive/folders/16h9aaZdN_e72JsGae0fGWXEpOI30Ytz7?usp=drive_link)
