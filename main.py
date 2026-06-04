from openai import OpenAI
from dotenv import load_dotenv
import os 
import numpy as np

# load variables from .env

load_dotenv()

# connect to OpenAI 

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


#loads text file 

def load_text_file(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    return text



# splits document texts into chunks 

#def chunk_text (text, chunk_size=60):

 #   words = text.split()                                 #splits the doc text into words

 #   chunks= []

  #  for i in range (0, len(words), chunk_size):           #starts looping the words (text) from 0, with the distance of 60

  #      chunk_words = words[i: i + chunk_size]             #each chunk contains 0-59 words.  

  #      chunk = " ".join(chunk_words)                      #puts spaces b/w words. comma comes after each chunk in list

  #      chunks.append(chunk)                              #adds each chunk in list of varaible chunks

   # return chunks                            


# Splits document text into chunks by paragraphs/topics

def chunk_text(text):

    chunks = text.split("\n\n")

    cleaned_chunks = []

    for chunk in chunks:

        chunk = chunk.strip()

        if chunk != "":
            cleaned_chunks.append(chunk)

    return cleaned_chunks


# knowledge base (document chunks from text file)

document_text = load_text_file(
        
    "data/research_notes.txt")                          #calls load_text_file func

sentences = chunk_text(document_text)                   #calls chunk_text func



# User query

question = "What is Machine Learning?"


# Text -> embedding

def get_embedding(text):
    response = client.embeddings.create(
        model = "text-embedding-3-small",
        input = text
    )

    embedding = response.data[0].embedding
    return embedding


# Cosine Similarity forumla 

def cosine_similarity(vector_a, vector_b):
    vector_a = np.array(vector_a)     #uses numpy for (mathematical) arrays
    vector_b = np.array(vector_b)

    dot_product = np.dot(vector_a, vector_b)   #finds total size of vector

    magnitude_a = np.linalg.norm(vector_a)    #finds length of vector
    magnitude_b = np.linalg.norm(vector_b)

    similarity= dot_product / (magnitude_a * magnitude_b)    #removes extremes, focus on vector direction

    return similarity


# user query -> embeddings (vector a)
question_embedding = get_embedding(question)



# to store similarity score
# compare query (vector a) with chunks (sentences/vector b)

def retrieve_chunks(question_embedding, sentences):
    
    scores = []
    
    for sentence in sentences:
        
        sentence_embedding = get_embedding(sentence)      # sentence -> embeddings (vector b)
        
        similarity_score = cosine_similarity(
            
            question_embedding, 
            sentence_embedding
            )
            
        scores.append((sentence, similarity_score))
            
    return scores

scores= retrieve_chunks(
    question_embedding, 
    sentences                                      # save the result in variable scores 
)


def generate_answer(question, top_chunks):

    context = ""

    for chunk, score in top_chunks:               #sentence -> chunk       similarity score -> score

        context += chunk + "\n"                   # add the chunk into context

        response = client.chat.completions.create(
            model = "gpt-4o-mini",
            messages=[
                {
                    "role" : "system",
                    "content": "Answer using only the provided context. Summarize and rephrase the context, but do not introduce concepts not mentioned in it."
                },

                {
                    "role": "user",
                    "content": f"Context: \n{context}\n\n Question: \n{question}"
                }

            ]
        )
        return response.choices[0].message.content



def run_rag(question):                   #calls all the funcs directly without rewriting the pipeline again, connects the brain to frontend UI

    document_text = load_text_file("data/research_notes.txt")
    sentences = chunk_text(document_text)

    question_embedding = get_embedding(question)
    scores = retrieve_chunks(question_embedding, sentences)


    scores.sort(key=lambda item: item[1], reverse=True)          # sort from highest to lowest similarity 


    top_k = 3                                                    # take top 3 chunks 
    top_chunks = scores[:top_k]

    answer = generate_answer(question, top_chunks)

    return answer, top_chunks


# print results 

answer, top_chunks = run_rag(question)

print ("User question:", question)

print ("\n Top retrieved chunks:\n")

for sentence, score in top_chunks:
    print(f"Score: {score:.4f} | Chunk: {sentence}")
    

print ("\nFinal RAG answer:\n")
print(answer)                            #Generates the gpt answer for the chunks given to it, according to the question

