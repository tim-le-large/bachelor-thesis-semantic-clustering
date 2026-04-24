import re

import gensim
from gensim.models import Doc2Vec
from gensim.models.doc2vec import TaggedDocument
from nltk import WordNetLemmatizer, word_tokenize, PorterStemmer
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize(text):
    lemmatizer = WordNetLemmatizer()
    stemmer = PorterStemmer()
    text = text.lower()
    text = re.sub("[^a-zA-Z0-9]", " ", text)
    text = word_tokenize(text)
    text = [word for word in text if word not in stopwords.words("english")]
    clean_tokens_list = []
    for word in text:
        lemmatizer_tok = lemmatizer.lemmatize(word).strip()
        clean_tok = stemmer.stem(lemmatizer_tok)
        clean_tokens_list.append(clean_tok)
        return clean_tokens_list


def tf_idf(curr_articles_normalized):
    vectorizer: TfidfVectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform(curr_articles_normalized)

    return tfidf


def doc2vec(articles, epochs, vector_size):
    tagged_data = [TaggedDocument(_d, tags=[str(i)]) for i, _d in enumerate(articles)]
    model = gensim.models.doc2vec.Doc2Vec(vector_size=vector_size, min_count=2)
    model.build_vocab(tagged_data)
    model.train(tagged_data, total_examples=model.corpus_count, epochs=epochs)

    # model.save("Articles/d2v.model")
    # model = Doc2Vec.load("Articles/d2v.model")
    return model.dv


def sbert(curr_articles_normalized, model_name):
    # transformer
    model = SentenceTransformer(model_name)
    encode = model.encode(curr_articles_normalized, show_progress_bar=True)
    return encode
