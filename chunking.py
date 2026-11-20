import re

data = {"en":"data/eu_en.txt",
        "fr":"data/eu_fr.txt",
        "tr":"data/shy_yolcu_tr.txt"}

def read_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()

# current chunking function chunks with set sizes, the effect of word limits will be tested later on.
def chunk_text(text:str, size:int, overlap:int) -> list:
    step = 0
    chunked = []
    while step < len(text):
        chunked.append(text[step:step+size])
        if step + size >= len(text):
            break
        step += size - overlap
    return chunked

# cleaning function removes non-breaking spaces as we used a .doc file as the source file for turkish. 
# it also cleans tabs, newlines, whitespaces as commonly done. 

def clean_text(text:str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = text.strip()

    return text

# reconstruction test

def reconstruct(chunk_list: list, overlap: int) -> str:
    result = chunk_list[0]
    for piece in chunk_list[1:]:
        result = result + piece[overlap:]
    return result

def load_chunks():
    # we start applying our two functions to our data. 
    texts = {}
    chunks = {}

    for lang, path in data.items():
        texts[lang] = clean_text(read_text(path))
        chunks[lang] = chunk_text(texts[lang], 500, 50)

    return texts, chunks


if __name__ == "__main__":
    texts, chunks = load_chunks()

    print("en:", len(chunks["en"]))
    print("fr:", len(chunks["fr"]))
    print("tr:", len(chunks["tr"]))

    # after my initial tests, i see that i have following chunk numbers:
    # en: 63
    # fr: 70
    # tr: 50
    # the more chunks there are, the more it is harder to find the correct chunk. 
    # we must note for future that, if any inconsistencies to be found, this might be related to chunk amount
    # and not to language itself. 

    for lang, chunk_list in chunks.items():
        assert reconstruct(chunk_list, 50) == texts[lang], f"{lang}: reconstruction mismatch!"
        print(f"{lang}: OK!")

