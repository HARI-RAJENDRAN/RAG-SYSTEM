
# 1) Import libraries
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM, pipeline

# 2) Load PDF and extract text
file_path = "Principles of Statistics.pdf"   # <-- Upload your PDF to Colab files
text = extract_text(file_path)
text = " ".join(text.split())  # Clean text spaces

# 3) Chunking function
def chunk_text(text, chunk_size=150, overlap=20):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap
    return chunks

chunks = chunk_text(text)
print("Loaded", len(chunks), "chunks.")

# 4) Load Embedding Model
emb_model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 5) Convert chunks into embeddings
embeddings = emb_model.encode(chunks, normalize_embeddings=True)
embeddings = np.array(embeddings).astype("float32")

# 6) Build FAISS index
d = embeddings.shape[1]
index = faiss.IndexFlatIP(d)
index.add(embeddings)

# Optional: Save index
faiss.write_index(index, "faiss_index.bin")

# 7) Load Chat Model (Hugging Face)
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",     # puts model on GPU
    torch_dtype="auto"     # chooses correct precision
)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    temperature=0.4,       # clear answers
    max_new_tokens=200
)



# 8) Ask function (retrieval + answer)
def ask(question, top_k=2):
    q_emb = emb_model.encode([question], normalize_embeddings=True).astype("float32")
    distances, indices = index.search(q_emb, top_k)

    selected = [chunks[i] for i in indices[0]]

    context = ""
    for i, chunk in enumerate(selected, start=1):
        context += f"[S{i}] {chunk}\n\n"

    # Limit context so model does not break
    context = context[:1800]

    prompt = f"""
You are a helpful assistant for answering questions based only on provided context.
If the answer is not found in the context, say: "Not in my knowledge base."

Context:
{context}

Question: {question}
Answer in clear and simple sentences:
"""

    output = generator(
        prompt,
        max_new_tokens=180,
        do_sample=False,      # <--- VERY IMPORTANT (no randomness)
        temperature=0.0       # <--- VERY IMPORTANT (forces correct answer)
    )[0]["generated_text"]

    # Extract only the answer (everything after "Answer:")
    if "Answer" in output:
        output = output.split("Answer")[-1]

    return output.strip()



# 9) Chat Loop
while True:
    q = input("\nAsk something: ")
    if q.lower() in ["exit", "quit"]:
        break
    print("\nAnswer:\n", ask(q))

# pip install huggingface_hub[hf_xet]` or `pip install hf_xet`