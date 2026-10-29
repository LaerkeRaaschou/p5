
EMBEDDING_MODEL = ""
LANGUAGE_MODEL = ""


#Vector database, each element is a tuple (chunk, embedding)

VECTOR_DB = []


#Naive RAG: først index relevant data, hent information baseret på user-queries,
# og generer svar baseret på den indhentede information.


def add_chunk_to_db(chunk):
    embedding = get_embedding(chunk) 
    VECTOR_DB.append((chunk, embedding))

    for i, chunk in enumerate(dataset):
        add_chunk_to_database(chunk)
        print(f"Added chunk {i+1}/{len(dataset)} to the vector database.")


def cosine_similarity(a, b):
    dot_product = sum([x * y for x, y in zip(a, b)])
    norm_a = sum([x ** 2 for x in a]) ** 0.5
    norm_b = sum([x ** 2 for x in b]) ** 0.5
    return dot_product / (norm_a * norm_b)

def retrieve(query, top_k=3):
    query_embedding = get_embedding(query)

    similarities = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]


#Advanved RAG: laver mere strukturerede og semantisk meningsfulde datarepræsentationer,
# fremfor at bruge chunk metoden. Sliding windows tillader at overlappende chunks, 
# kan bibeholde context, og sikre at information der strækker sig over flere chunks
# ikke går tabt. 
