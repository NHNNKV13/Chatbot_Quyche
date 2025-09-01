# app.py
import os
import faiss
import pickle
import numpy as np
from flask import Flask, request, render_template_string
from sentence_transformers import SentenceTransformer
import time
from openai import OpenAI
from dotenv import load_dotenv   # ✅ thêm vào để dùng .env

# ========== Cấu hình ==========
BASE_DIR = r"D:\1. SBV\6. Research\Chatbot_QuyChe\Script"
FAISS_PATH = os.path.join(BASE_DIR, "faiss_index.bin")
META_PATH = os.path.join(BASE_DIR, "meta.pkl")

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
OPENAI_MODEL = "gpt-4o-mini"   # bạn có thể đổi sang gpt-4o hoặc gpt-4
TOP_K = 5

# ========== Load biến môi trường ==========
load_dotenv()  # đọc file .env nếu có (chỉ local)
API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError("❌ Thiếu OPENAI_API_KEY, hãy đặt biến môi trường hoặc file .env")

# ========== Khởi tạo client ==========
client = OpenAI(api_key=API_KEY)

# ========== Load tài nguyên ==========
print("Loading FAISS index from:", FAISS_PATH)
index = faiss.read_index(FAISS_PATH)

print("Loading metadata from:", META_PATH)
with open(META_PATH, "rb") as f:
    metadata = pickle.load(f)

print("Loading embedding model:", EMBED_MODEL_NAME)
embed_model = SentenceTransformer(EMBED_MODEL_NAME)


# ========== Helper functions ==========
def embed_text(text):
    vec = embed_model.encode([text], convert_to_numpy=True)
    return np.asarray(vec, dtype=np.float32)


def retrieve(question, k=TOP_K):
    q_vec = embed_text(question)
    distances, indices = index.search(q_vec, k)
    results = []
    for rank, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        md = metadata[idx]
        if isinstance(md, dict):
            text = md.get("text", "") or md.get("content", "")
            source = md.get("source", "") or md.get("doc_id", "") or md.get("filename", "")
            extra = {k: md.get(k) for k in ("article", "section", "clause") if md.get(k)}
        else:
            text = str(md)
            source = ""
            extra = {}
        results.append({
            "rank": rank+1,
            "index": int(idx),
            "distance": float(distances[0][rank]),
            "text": text,
            "source": source,
            "extra": extra
        })
    return results


def build_prompt(question, chunks):
    header = (
        "Bạn là trợ lý pháp chế / hướng dẫn nội dung, trả lời bằng TIẾNG VIỆT.\n"
        f"Người dùng hỏi: {question}\n\n"
    )
    instruction = (
        "Hướng dẫn cho mô hình:\n"
        "1) Dựa vào 'CHUNKS' trả lời ngắn, chính xác, dễ hiểu.\n"
        "2) Nếu có quy chế/điều/khoản, hãy trích dẫn rõ: tên tài liệu, điều, mục.\n"
        "3) Ở cuối, liệt kê 'Nguồn đã dùng'.\n"
        "4) Nếu không tìm thấy thông tin chắc chắn, trả lời 'Không tìm thấy trong dữ liệu cung cấp'.\n\n"
    )
    chunks_text = "=== CHUNKS ===\n"
    for i, c in enumerate(chunks, start=1):
        chunks_text += f"--- CHUNK {i} (meta_idx={c['index']}, distance={c['distance']:.4f}) ---\n"
        if c.get("source"):
            chunks_text += f"[SOURCE] {c['source']}\n"
        if c.get("extra"):
            chunks_text += f"[META] {c['extra']}\n"
        chunks_text += c['text'] + "\n\n"
    footer = (
        "\n\nYêu cầu trả lời:\n"
        "- (1-4 câu) tóm tắt dựa trên CHUNKS.\n"
        "- 'Trích dẫn chi tiết' nếu có.\n"
        "- 'Nguồn' (liệt kê CHUNK).\n"
        "Bắt đầu trả lời."
    )
    return header + instruction + chunks_text + footer


def call_openai_chat(prompt):
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "Bạn là trợ lý thông minh, trả lời ngắn gọn và trích dẫn nguồn từ dữ liệu cung cấp."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=800,
            temperature=0.0,
        )
        text = response.choices[0].message.content
        return {"text": text, "usage": response.usage}
    except Exception as e:
        return {"error": str(e)}


# ========== Flask app ==========
app = Flask(__name__)

HTML_TEMPLATE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Chatbot Q&A</title>
</head>
<body>
  <h2>Chatbot Q&A</h2>
  <form method="post" action="/ask">
    <label>Question:</label><br>
    <textarea name="question" style="width:90%;height:80px;">{{ question }}</textarea><br><br>
    <button type="submit">Ask</button>
  </form>

  {% if answer %}
  <hr>
  <h3>Chatbot Answer</h3>
  <pre style="white-space:pre-wrap;background:#eef;padding:12px;">{{answer}}</pre>
  {% endif %}

  {% if error %}
  <hr>
  <p style="color:red">{{error}}</p>
  {% endif %}
</body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_TEMPLATE, question="", answer=None, error=None)


@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question", "").strip()
    k = int(request.form.get("k", TOP_K))

    if not question:
        return render_template_string(
            HTML_TEMPLATE,
            question=question,
            answer=None,
            error="Vui lòng nhập câu hỏi."
        )

    start = time.time()
    chunks = retrieve(question, k)
    prompt = build_prompt(question, chunks)
    resp = call_openai_chat(prompt)

    answer_text = resp.get("text") if isinstance(resp, dict) else str(resp)
    error_text = resp.get("error") if isinstance(resp, dict) and "error" in resp else None

    return render_template_string(
        HTML_TEMPLATE,
        question=question,
        answer=answer_text,
        error=error_text
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
