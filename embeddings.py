import numpy as np
from collections import Counter

MIN_COUNT = 2
WINDOW = 2
D = 30
results = []

with open('corpus.txt', 'r') as f:
    corpus = f.read()
    tokens = corpus.split()
    for token in tokens:
        results.append(token.lower())

frequencies = Counter(results)
vocab = [p for p in frequencies if frequencies[p] >= MIN_COUNT]
index = {word: i for i, word in enumerate(vocab)}

# Matriz de coocurrencia
cooc = np.zeros((len(vocab), len(vocab)))

for line in corpus.split("\n"):
    line_tokens = [t.lower() for t in line.split()]
    for i, central in enumerate(line_tokens):
        if central not in index:
            continue
        for j in range(i - WINDOW, i + WINDOW + 1):
            if j < 0 or j >= len(line_tokens) or j == i:
                continue
            neighbor = line_tokens[j]
            if neighbor not in index:
                continue
            cooc[index[central]][index[neighbor]] += 1

# Probabilidades e independencia
total = cooc.sum()
if total > 0:
    p_joint = cooc / total
    p1 = cooc.sum(axis=1) / total
    p2 = cooc.sum(axis=0) / total

    ind_mat = np.outer(p1, p2)

    # 1. Corrección de log(0): Evitar división por cero / valores nulos
    with np.errstate(divide='ignore', invalid='ignore'):
        pmi = np.log(p_joint / ind_mat)
        pmi[np.isneginf(pmi)] = 0
        pmi[np.isnan(pmi)] = 0

    ppmi = np.maximum(0, pmi)

    # 2. SVD optimizado
    U, S, Vh = np.linalg.svd(ppmi, full_matrices=False)

    # Truncado a la dimensión elegida D o por varianza explicada
    k = min(D, len(S))
    # Construcción estándar del embedding: U * sqrt(S)
    final_embed = U[:, :k] * np.sqrt(S[:k])
else:
    final_embed = np.zeros((len(vocab), D))

def getEmbedding(text):
    tokens = [t.lower() for t in text.split()]
    vectors = [final_embed[index[t]] for t in tokens if t in index]

    if not vectors:
        return np.zeros(final_embed.shape[1])

    vec = np.mean(vectors, axis=0)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

def cosine(v1, v2):
    # Asumiendo vectores previamente normalizados
    norm_1 = np.linalg.norm(v1)
    norm_2 = np.linalg.norm(v2)
    if norm_1 == 0 or norm_2 == 0:
        return 0.0
    return np.dot(v1, v2) / (norm_1 * norm_2)

# Precomputar vectores del corpus
corpus_vectors = [
    (line, getEmbedding(line))
    for line in corpus.split("\n")
    if line.strip()
]

def search(query, top_n=3):
    q_vec = getEmbedding(query)
    results = [(line, cosine(q_vec, vec)) for line, vec in corpus_vectors]
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_n]

# Test
for line, score in search("hello friend"):
    print(round(score, 4), line)
