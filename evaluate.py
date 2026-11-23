import json
import numpy as np
from embed import embed_texts, build_embeddings, MODEL
from chunking import load_chunks

# retrieval function
def retrieval(q_vec:np.ndarray, matrix: np.ndarray, k: int) -> np.ndarray:
    # we are using @ to dot product a matrix with a vector and storing our scores
    scores = matrix @ q_vec
    # we are sorting the dot products and getting the top K values' indexes. 
    top_k_list = np.argsort(scores, descending=True)[:k]
    return top_k_list

# after seeing the first hit@1 results, i wondered if the chunks not hit was close or far away
# from the actual spans. so i wanted to implement that to see better
# we already have top_k_results[0], so basically the chunk with highest score
# now we need to find the correct chunks' index. 
def find_gold_index(chunk_list:list, span:str) -> int: # must be called with a lang. eg: chunks["tr"]
    for index, chunk in enumerate(chunk_list): # getting the chunk and its index
        if span in chunk: # searching
            return index # returning the index
    raise ValueError(f"span not found in any of chunks: {span}") # in case a span is not found in any of the chunks

if __name__ == "__main__":

    # we start with reading our questions from json file
    questions = []
    with open("data/questions.json", encoding="utf-8") as f:
        all_questions = json.load(f) # creating a temp list to store dicts. 

    # storing questions with an answer_span on a list to use
    for question in all_questions:
        if question["answer_span"] is not None:
            questions.append(question)

    # counting how many questions we have per langugage
    counts = {}
    for question in questions:
        lang = question["lang"] # storing the language in a variable
        counts[lang] = counts.get(lang, 0) + 1 # counting that language and saving its count to our dict, if not 0

    # we are getting questions from our dictionary to add them into a list
    # because our embed_texts() function receives a list as an argument.
    question_list = []
    for question in questions:
        q = question["question"]
        question_list.append(q)

    # we create embeddings for questions
    question_vectors = embed_texts(question_list, MODEL)

    # getting chunks and embeddings
    texts, chunks = load_chunks()
    chunk_embeddings = build_embeddings(chunks, MODEL)

    # a dict to store how many hits we have
    hit_count = {}

    # now we are using our top-k retrieval function
    # we use our dictionary to get the question and its language
    # then for each question, we are calculation top 5 chunks 
    # in that language
    for i, question in enumerate(questions):
        # getting the data from our dict to check them
        lang = questions[i]["lang"]
        question_id = questions[i]["id"]
        answer_span = questions[i]["answer_span"]
        full_q = questions[i]["question"]
        # using our retrieval function to get scores for each question-chunk pair
        top_k_results = retrieval(question_vectors[i],chunk_embeddings[lang], 5)
        # checking if top 1 chunk has the answer span in it
        if answer_span in chunks[lang][top_k_results[0]]:
            hit_count[lang] = hit_count.get(lang, 0) + 1
        else:
            distance = abs(top_k_results[0] - find_gold_index(chunks[lang], answer_span))
            print(f"for {lang} the question (id:{question_id}) {full_q} was not a hit")
            print(f"the chunk hit's first 100 chars was {chunks[lang][top_k_results[0]]}")
            print(f"distance to real chunk is: {distance} ")

    print(hit_count)

