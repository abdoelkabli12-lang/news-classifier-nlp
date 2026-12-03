from gensim.models import Word2Vec

def train_word2ve_cbow(
    train_texts,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    epochs: int = 10,
):
    tokenized_sentences = [str(text).split() for text in train_texts]

    w2v_model = Word2Vec(
        sentences=tokenized_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=0,
        workers=4,
        seed=42,
    )
    
    w2v_model.train(tokenized_sentences, total_examples=len(tokenized_sentences), epochs=epochs)
    
    return w2v_model