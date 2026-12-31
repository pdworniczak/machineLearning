from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


def main():
    cooking_terms = (
        "flour",
        "yeast",
        "tomato",
        "garlic",
        "herb",
        "oven",
        "dough",
        "vegetable",
        "cheese",
        "sauce",
    )
    travel_terms = (
        "camp",
        "hiking",
        "coast",
        "harbor",
        "forest",
        "valley",
        "route",
        "ticket",
        "sightseeing",
        "vacation",
    )
    technology_terms = (
        "program",
        "laptop",
        "storage",
        "wireless",
        "system",
        "signal",
        "backup",
        "engineer",
        "hardware",
        "database",
    )
    documents = [
        *(
            f"cooking chef recipe kitchen ingredient food bread soup pasta {term}"
            for term in cooking_terms
        ),
        *(
            f"travel tourist journey hotel mountain trail beach map train island {term}"
            for term in travel_terms
        ),
        *(
            f"computer software network digital data code processor server security device {term}"
            for term in technology_terms
        ),
    ]
    vectorizer = CountVectorizer(stop_words="english")
    document_term_matrix = vectorizer.fit_transform(documents)
    model = LatentDirichletAllocation(
        n_components=3,
        doc_topic_prior=0.1,
        learning_method="batch",
        max_iter=100,
        random_state=1,
        topic_word_prior=0.01,
    )
    model.fit(document_term_matrix)
    terms = vectorizer.get_feature_names_out()

    for topic_id, topic_weights in enumerate(model.components_):
        top_indices = topic_weights.argsort()[-6:][::-1]
        top_terms = ", ".join(terms[index] for index in top_indices)
        print(f"Topic {topic_id + 1}: {top_terms}")


if __name__ == "__main__":
    main()
