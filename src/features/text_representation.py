from sklearn.feature_extraction.text import CountVectorizer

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

