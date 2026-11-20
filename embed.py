from chunking import load_chunks
import ollama
import numpy as np

# setting the model name to be able to change it easily later
MODEL = "bge-m3"

# fetching our chunked text
texts, chunks = load_chunks()

# we are creating a dict to store our embedding values 
embeddings = {}

for lang, chunk_list in chunks.items():
    result = ollama.embed(model=MODEL, input=chunk_list)
    embeddings[lang] = np.array(result.embeddings)
    print(embeddings[lang].shape)