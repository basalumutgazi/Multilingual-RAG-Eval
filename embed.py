from chunking import load_chunks
import ollama
import numpy as np

# setting the model name to be able to change it easily later
MODEL = "bge-m3"

# embeds a list of texts with the given model and returns a matrix
def embed_texts(text_list: list[str], model:str) -> np.ndarray: 
    result = ollama.embed(model=model, input=text_list)
    # saving these embeddings in array
    return np.array(result.embeddings)

# embeds every chunk of every language in the data imported by load_chunks()
def build_embeddings(chunks: dict, model:str) -> dict:
    # we are creating a dict to store our embedding values 
    embeddings = {}
    # creating a loop to embed every chunk with our embedding model. 
    for lang, chunk_list in chunks.items():
        # then saving the embeddings in a variable
        embeddings[lang] = embed_texts(chunk_list, model)
    return embeddings

# we are writing a code block to be run only when run directly, not when imported
if __name__ == "__main__":
    # fetching our chunked text
    texts, chunks = load_chunks()
    # saving embeddings with our function
    embeddings = build_embeddings(chunks, MODEL)
    for lang, matrix in embeddings.items():
        print(lang, matrix.shape)