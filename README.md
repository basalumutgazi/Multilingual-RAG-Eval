# Multilingual RAG Evaluation
Retrieval benchmark for a multilingual (French/English/Turkish) RAG system about air passenger rights regulations, using two open-source models.

The current version is v1. It covers the basics of retrieval stage only. Answer generation using an LLM and LLM-as-a-judge evaluation (even distilling a model to create a student model better at that job) are planned for v2. 

## Corpus
As corpus, I've used EU Regulation (EC) No 261/2004, EUR-Lex in English and French and Türkiye's SHY-YOLCU regulation (consolidated version, including 2020 and 2024 amendments). I am aware of these texts are not enough to create a fully functional and factful system but I'm trying to learn how to build RAG systems from ground up. More documents and complete legislations to follow. 

| Language | Source | Characters | Chunks |
|---|---|---|---|
| EN | Regulation (EC) No 261/2004, EUR-Lex | ~28k | 63 |
| FR | Règlement (CE) n° 261/2004, EUR-Lex | ~31k | 70 |
| TR | SHY-YOLCU (consolidated version, including the 2020 and 2024 amendments), mevzuat.gov.tr | ~22k | 50 |


## Pipeline
 
```
data/*.txt ──► chunking.py   ──► embed.py   ──► evaluate.py
               clean + chunk     embeddings     retrieval + hit@k
```

- **`chunking.py`**: whitespace normalization, fixed-size character chunking (i'm considering adding alternative chunking methods to compare the effects on the results, but for now i only used 500 char chunks with 50 char overlaps). A loseless reconstruction test to verify chunks.
- **`embed.py`**: embedding of the texts with a local model served by Ollama. Ollama returns L2-normalized vectors (norm = 1), so cosine similarity reduces to a dot product.
- **`evaluate.py`**: where the magic happens. embeds each question, ranks the chunks of the question's language using cosine similarity, and finds hit@1, hit@3 and hit@5.

## Evaluation set
`data/questions.json`: 10 questions per language, parallel across languages, plus one Turkish-only question.

| Type | Per language | Used in hit@k |
|---|---|---|
| direct | 3 | yes |
| paraphrase (everyday wording, not copied from the text) | 5 | yes |
| reasoning (needs several rules combined) | 1 | no, kept for v2 |
| unanswerable (answer not in the sources) | 1 | no, kept for v2 |

Each answerable question has an `answer_span`, a part of copied from the source text. A retrieved chunk counts as a hit if it contains the span. (I'am aware this is really primitive in 2026.) I kindly asked my assistant Claude to check every span occures exactly once in its text, and it is shorter than the chunk overlap. So, it always fits entirely inside at least one chunk.

### How questions were written:
The reasoning and unanswerable questions (which are not in the scope of v1) are written by me. The other questions, as I was not willing to read pages of text to find questions that can be answered with spans, were drafted by Claude. Then, I checked them and approved for translation. Therefore, we wrote the question while looking at the source files to have a working system (i wanted to wrap my head around these systems), but I am aware this makes retrieval easier. 

## Results

hit@k is the share of questions whose correct chunk was among the top k retrieved chunks. I've tested on `bge-m3` and `embeddinggemma-2 (270M)`. 
| Model | Lang | n | hit@1 | hit@3 | hit@5 |
|---|---|---|---|---|---|
| **bge-m3** | TR | 9 | 6 (67%) | 9 (100%) | 9 (100%) |
| | FR | 8 | 5 (62.5%) | 7 (87.5%) | 8 (100%) |
| | EN | 8 | 4 (50%) | 6 (75%) | 6 (75%) |
| | **all** | **25** | **15 (60%)** | **22 (88%)** | **23 (92%)** |
| **embeddinggemma-2 (270M)** | TR | 9 | 3 (33%) | 6 (67%) | 7 (78%) |
| | FR | 8 | 4 (50%) | 6 (75%) | 6 (75%) |
| | EN | 8 | 3 (37.5%) | 5 (62.5%) | 5 (62.5%) |
| | **all** | **25** | **10 (40%)** | **17 (68%)** | **18 (72%)** |

## What I've Learnt
- `bge-m3` was clearly stronger in my tests. It managed to find the correct chunks at hit@5 for French and at hit@3 for Turkish. 
- **We see a jump from hit@1 to hit@3 for bge-m3** At first, I was only checking hit@1, and then I decided to check how far we were from the correct answer. For Turkish, I saw that the misses were near misses. Then, I decided to add hit@3 and hit@5 to see what happens. A big jump happens. If this was a complete RAG where the top 3 matching chunks are passed to the LLM, the correct chunk would be in the context for 88% of questions. (kind of sad considering i wrote the questions specifically to be answerable.)

## Error analysis for bge-m3, hit@1
For each miss, we located the gold chunk (the correct one containing the span) and measured the distance between its index and the index of the top-ranked chunk (as mentioned before).

| Pattern | Misses | Distance | Example |
|---|---|---|---|
| Neighbouring chunk | 6 / 10 | ≤ 2 | `en_03`: the top chunk is the right passage on check-in, but it ends with "- not l": the answer ("not later than 45 minutes") is cut in half at the chunk boundary. |
| Refund-related articles confused | 4 / 10 | 6–10 | "Can I get my money back?" retrieves the cancellation article instead of the refund article; downgrade questions retrieve the refund article. The three articles share vocabulary, and the cancellation article refers to the refund article. Same pattern in all three languages. |

### Other observations:
- **Lexical pull:** `fr_08` asks whether the airline "prend ça en charge",
> *J'attends à l'aéroport et je dois appeler ma famille, est-ce que la compagnie prend ça en charge ?* 

and retrieves a chunk containing *"prend à sa charge les frais de transfert"*: a match on wording but not on the meaning. 

- I was fearful that EU recitals would effect the ranking by replacing articles themselves but that did not happen.

 ## Limitations:
- Small evaluation set: 8-9 answerable questions per language. One question has too many weights so differences in languages are not statistically meaningful at this stage.
- Question authorship: as mentioned before, the questions were prepared to be answerable and this sure effects the score of retrieval compared to real life scenarios. However, this is v1 and not the final project.
- Model size compound: I've used two models locally but they are not similar in size. `bge-m3`, which is the more successful model here, has 2x the parameters of `embeddinggemma-2 text model (270m)`. This work cannot separate the effect of size from the effect of training data (which is too small).
- Different number of chunks per language: As I did chunking based on fixed chars, the amount of chunks per language varies from 50 to 70 which may make retrieval more difficult for the languages with more chunks (actually not happend up to now, but we do not have so many data).

## Next steps
 
**v2: generation and evaluation**
- Generate answers with a local LLM from the top-k chunks.
- Replace the evaluation questions with natural questions written without looking at the source, and add an article reference to each question.


**not v2, but later**
- Evaluate answers with an LLM-as-a-judge, compared against human ratings, using the reasoning and unanswerable questions (including a delay-compensation question that the EU text itself does not answer: a hallucination trap).
 
**Retrieval improvements**
- Structure-aware chunking (by article / sentence), aimed at the neighbouring-chunk misses.
- A reranker for the refund-related confusions.
- Fine-tuning an embedding model on domain question–article pairs. 
 
**Engineering**
- I want to automize the evaluation of several models in one run and export results to CSV / Markdown automatically.
- Cache embeddings to disk.
 
## Data sources
 
- Regulation (EC) No 261/2004, EUR-Lex: [EN](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32004R0261) · [FR](https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:32004R0261)
- Havayolu ile Seyahat Eden Yolcuların Haklarına Dair Yönetmelik (SHY-YOLCU), consolidated text: [mevzuat.gov.tr](https://www.mevzuat.gov.tr)
