from openai import OpenAI
import openai
import backoff

@backoff.on_exception(
    backoff.expo,
    (openai.RateLimitError, openai.BadRequestError, openai.InternalServerError),
    max_time=999, max_tries=9999
)
def completions_with_backoff(client, **kwargs):
    return client.chat.completions.create(**kwargs)

def ask(client,
        model_name: str, 
        sys_prompt: str = "", 
        user_prompt: str = "Hello!", 
        max_token=2000) -> str:
    response = completions_with_backoff(
        client=client,
        model=model_name,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_token,
        n=1,
        stop=None,
        temperature=0.3,
    )
    return response.choices[0].message.content


# client = OpenAI(base_url='http://localhost:11434/v1/', api_key='ollama')
# print(ask(client=client, model_name="llama3.1:70b", user_prompt="wassup"))


sys_prompt = """
Bạn sẽ được cho một câu hỏi và một đoạn văn bản pháp luật. Nhiệm vụ của bạn là xác định xem đoạn văn bản pháp luật có liên quan đến câu hỏi hay không.
Nếu có, hãy trả lời "1", nếu không, hãy trả lời "0". Bạn được phép suy nghĩ kĩ trước khi trả lời.
Hãy trả lời bằng một ký tự duy nhất: "1" hoặc "0". Không cần giải thích hay bình luận gì thêm.
"""

user_prompt = """
Câu hỏi: {question}
Đoạn văn bản pháp luật: {law}
Câu trả lời của bạn là gì? (1 hoặc 0)
"""

extract_prompt = """
Bạn được cho một câu hỏi liên quan đến pháp luật.
Nhiệm vụ của bạn là hãy trích xuất các từ khóa, cụm từ quan trọng nhất từ câu hỏi đó.
Tôi sẽ sử dụng các từ khóa này để tìm kiếm trong cơ sở dữ liệu pháp luật (FAISS), do đó hãy đảm bảo rằng các từ khóa này là những từ khóa quan trọng nhất, có thể giúp tôi tìm kiếm chính xác nhất.
Hãy trả lời bằng một danh sách tối đa 7 từ khóa, mỗi từ hoặc cụm từ cách nhau bằng dấu phẩy.
Không cần giải thích hay bình luận gì thêm, và đặc biệt: không thay đổi nội dung của từ khóa (viết theo nghĩa tương tự hoặc có thể thay thế được) vì tôi sẽ sử dụng chính xác các từ khóa này để tìm kiếm.
Ví dụ: nếu câu hỏi là "Tôi có thể ly hôn không?", bạn có thể trả lời "ly hôn". Chỉ cần chính xác, đúng và đủ như vậy.
"""