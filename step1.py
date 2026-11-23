import ollama
import numpy as np

MODEL = "bge-m3"

docs = [
    "Exemple Air : en classe économique, chaque passager peut enregistrer un bagage de 23 kg maximum.",
    "Exemple Air: kabin bagajı en fazla 8 kg olabilir.",
    "Exemple Air: uçuşunuz 3 saatten fazla gecikirse ücretsiz yemek kuponu verilir.",
    "Exemple Air: pets under 8 kg may travel in the cabin for a fee of 70 euros.",
    "Exemple Air: tickets can be cancelled free of charge up to 24 hours after purchase.",
]
question = "Kedimi uçağa yanımda alabilir miyim?"

result = ollama.embed(model=MODEL, input=docs)
result_question = ollama.embed(model=MODEL, input=question)

embeddings = result.embeddings
question_embedding = result_question.embeddings

questionVec = question_embedding[0]
scores = []

for i in range(len(embeddings)):
    scores.append(np.dot(embeddings[i],questionVec))

print(scores)

best = np.argmax(scores)
print(best)
print(docs[best])

# embedding gemma 2 270 milyon parametreli yalnızca metin embdeding yapan bir model kullandım.
# 5 cümle verdim. bu 5 cümle genel olarak uçuş kurallarıyla ilgiliydi ve 3 farklı dildeydi.
# soruyu türkçe yaptığımda retrieval sistemi doğru kaynağı bulamadı. soru türkçe kaynak ingilizceydi.
# Exemple Air: uçuşunuz 3 saatten fazla gecikirse ücretsiz yemek kuponu verilir. cümlesini getirdi.
# soru, kedimi yanıma alabilir miyim idi.
# daha sonra soruyu ingilizce yazınca bu sefer doğru cevabı getirdi. 
# farklı dillerde embedding sorunu gözlemledim. alakasız cümleler bile 0,65 benzerlik verdi.
# bunun adı anizotropi imiş. bu sebeple eşik değil top-k kullanılıyormuş. bu bilinen bir sorunmuş. 

# sonra aynı testi bir de daha büyük bir embedding modeli olan bge-m3 ile denedim. yaklaşık 600 milyon parametreli. 
# ingilizce soru testinde, yani gemma'nın da başarılı olduğu testte, bu model de başarıı oldu. 
# genel sıralama değişmese de, daha düşük puan vermesi gerekenlere gerçekten daha düşük puan verdi. 
# türkçe ile test ettiğimde ise, bge-m3 doğru kaynak cümleyi bulabildi. 