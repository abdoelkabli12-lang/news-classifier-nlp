from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

def build_onhot_b_of_w(train_text, val_text, test_text, max_features = 1000):
    bow_vectorizer = CountVectorizer(max_features=max_features)
    X_train_bow = bow_vectorizer.fit_transform(train_text)
    X_val_bow = bow_vectorizer.transform(val_text)
    X_test_bow = bow_vectorizer.transform(test_text)

    onehot_vectorizer = CountVectorizer(max_features=max_features, binary=True)
    X_train_onehot = onehot_vectorizer.fit_transform(train_text)
    X_val_onehot = onehot_vectorizer.transform(val_text)
    X_test_onehot = onehot_vectorizer.transform(test_text)

    return (
        (X_train_bow, X_val_bow, X_test_bow, bow_vectorizer),
        (X_train_onehot, X_val_onehot, X_test_onehot, onehot_vectorizer),
    )

def build_tfidf (train_text, val_text, test_text, max_features = 1000) :
    tfidf_vectorizer = TfidfVectorizer(max_features=max_features)
    x_train_tfidf = tfidf_vectorizer.fit_transform(train_text)
    x_val_tfidf = tfidf_vectorizer.transform(val_text)
    x_test_tfidf = tfidf_vectorizer.transform(test_text)
    return x_train_tfidf, x_val_tfidf, x_test_tfidf, tfidf_vectorizer