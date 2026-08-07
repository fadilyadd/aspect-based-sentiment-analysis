"""
Data loader for IMDB Sentiment Analysis.
Loads the IMDB movie review dataset or generates synthetic data.
"""

import os
import random


SYNTHETIC_POSITIVE = [
    "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged throughout.",
    "What an amazing film! The cinematography is beautiful and the story is heartwarming.",
    "I thoroughly enjoyed this movie. Great performances from all the cast members.",
    "Brilliant! A masterpiece of modern cinema that deserves all the praise it gets.",
    "This is hands down one of the best films I've seen this year. Highly recommended.",
    "The director did an incredible job. Every scene was perfectly crafted and emotionally resonant.",
    "A truly wonderful movie experience. The script is smart and the characters are memorable.",
    "I loved every minute of this film. It's entertaining, thought-provoking, and beautifully made.",
    "Outstanding movie! The performances are Oscar-worthy and the direction is masterful.",
    "This film exceeded all my expectations. It's a must-watch for any movie lover.",
    "An absolute gem of a movie. The story is touching and the execution is flawless.",
    "Great movie! The visuals are stunning and the acting is top-notch throughout.",
    "I was blown away by this film. It's creative, engaging, and emotionally powerful.",
    "Fantastic film-making! Every aspect of this movie from script to score is excellent.",
    "This movie is a triumph. It's rare to see such quality and passion on screen.",
    "Wonderful and captivating. The lead actor delivers an unforgettable performance.",
    "A beautiful and moving film. I left the theater feeling deeply touched.",
    "Excellent movie with a compelling story and brilliant performances. Five stars!",
    "This film is a delight from start to finish. The attention to detail is remarkable.",
    "Superb acting and a gripping story. This movie kept me on the edge of my seat.",
    "Truly impressive work. The director's vision shines through every frame.",
    "One of the most enjoyable movies I've seen. Great for the whole family.",
    "The movie is beautifully crafted with an inspiring story and fantastic cast.",
    "I can't stop thinking about this film. It's smart, funny, and deeply human.",
    "A wonderful cinematic experience. The soundtrack alone is worth the price of admission.",
    "This movie has it all — great story, amazing acting, and stunning visuals.",
    "I highly recommend this film to everyone. It's a true masterpiece of storytelling.",
    "Brilliantly written and directed. This film is a testament to great cinema.",
    "The best movie I've seen in a long time. Absolutely loved every aspect of it.",
    "Captivating, emotional, and brilliant. This film deserves all the accolades.",
    "A truly exceptional movie. The screenplay is masterful and the cast is perfect.",
    "I was impressed from the opening scene to the final credits. Highly recommended.",
    "This film is a work of art. The visual storytelling is absolutely breathtaking.",
    "Amazing plot twists and wonderful characters. I was completely absorbed.",
    "A feel-good movie that doesn't insult your intelligence. Truly refreshing.",
    "The acting here is phenomenal. Every character feels real and relatable.",
    "A fantastic movie experience that I would happily repeat anytime.",
    "This is cinema at its finest. The director has created something truly special.",
    "Gripping, emotional, and unforgettable. This movie will stay with me for years.",
    "One of the greatest films ever made. The craftsmanship is evident in every scene.",
    "An inspiring and uplifting movie. I left the theater in high spirits.",
    "Beautifully shot and powerfully acted. This film is a true achievement.",
    "I laughed, I cried, I was moved. This movie has everything you could want.",
    "Absolutely brilliant! The writer has crafted something truly memorable here.",
    "A stunning film that deserves far more recognition than it received.",
    "This movie kept me engaged throughout with its clever writing and great cast.",
    "Outstanding from beginning to end. It's rare to find a movie this good.",
    "The story is original and the execution is flawless. A true masterpiece.",
    "I would watch this movie again in a heartbeat. It's a modern classic.",
]

SYNTHETIC_NEGATIVE = [
    "This movie was absolutely terrible. The acting was awful and the plot made no sense at all.",
    "What a waste of time! The film was boring, predictable, and poorly executed.",
    "I did not enjoy this movie at all. The script was weak and the characters were flat.",
    "Terrible! A disaster of a film that should never have been made.",
    "This is one of the worst movies I've ever seen. The directing was incompetent.",
    "The movie was confusing, slow, and ultimately disappointing. I want my time back.",
    "A truly awful experience. The cinematography is poor and the editing is terrible.",
    "I hated this movie. The story is nonsensical and the acting is embarrassingly bad.",
    "Poorly made film with no redeeming qualities whatsoever. Total garbage.",
    "This film is a complete failure on every level. Avoid at all costs.",
    "Disappointing movie that fails to deliver anything interesting or engaging.",
    "The acting is wooden and unconvincing. The whole cast seems phoning it in.",
    "A boring and pretentious film that thinks it's smarter than it actually is.",
    "I regret watching this movie. It's overlong, muddled, and completely unenjoyable.",
    "This is a badly constructed film with terrible dialogue and weak performances.",
    "The movie was a mess from start to finish. No clear story and awful pacing.",
    "I was deeply disappointed. This film wastes its potential completely.",
    "A dull and lifeless movie that failed to capture my attention at any point.",
    "The worst movie I've seen this year. Nothing works in this disaster of a film.",
    "Poorly directed and badly written. This film has no idea what it wants to be.",
    "I was cringing throughout this movie. The script is embarrassingly bad.",
    "An incompetent film that can't decide what genre it wants to be.",
    "This movie is tedious and overwrought. The director should be embarrassed.",
    "I couldn't wait for this movie to end. It's a complete snoozefest.",
    "The film is stuffed with clichés and has zero originality or creativity.",
    "A terrible movie with terrible writing, terrible acting, and terrible direction.",
    "I fell asleep halfway through this boring excuse for a film. Not worth waking up for.",
    "This film is a perfect example of how not to make a movie.",
    "The story is shallow and the characters are one-dimensional. Skip this one.",
    "I was frustrated and bored. This movie has serious pacing problems.",
    "A disappointing film that fails to deliver on any of its promises.",
    "The dialogue is stiff and unrealistic. The whole thing feels artificial.",
    "This movie has no flow and no coherence. It's a jumbled mess of scenes.",
    "Worst film of the year! The producers should be ashamed of this product.",
    "A completely forgettable movie that I wish I could forget even faster.",
    "The film tries too hard to be deep and ends up being just pretentious garbage.",
    "I was embarrassed for everyone involved in making this terrible movie.",
    "No chemistry between the actors, no interesting story, and no good scenes.",
    "A disaster of a film that wastes the talents of everyone involved.",
    "This movie is painful to watch. The writing is incompetent and uninspired.",
    "The plot has more holes than substance. A truly disappointing experience.",
    "I would give this movie zero stars if I could. It's that bad.",
    "A pretentious and boring film that adds up to absolutely nothing.",
    "The movie fails to engage and just drags on and on painfully.",
    "Everything about this film is subpar. It's amateur hour all around.",
    "I have no idea what the director was thinking. This is a complete failure.",
    "A bland and forgettable movie with no memorable moments whatsoever.",
    "The only good thing about this film is that it eventually ended.",
    "Stay far away from this terrible movie. It's a complete waste.",
    "No soul, no creativity, and no reason to watch. This film is dead on arrival.",
]


def load_data(data_dir=None):
    """
    Load IMDB sentiment analysis data.
    Returns X (list of text), y (list of labels), feature_names.
    Falls back to synthetic data if no real dataset is found.
    """
    data_path = None
    if data_dir:
        candidates = [
            os.path.join(data_dir, "IMDB Dataset.csv"),
            os.path.join(data_dir, "imdb_dataset.csv"),
            os.path.join(data_dir, "reviews.csv"),
        ]
        for c in candidates:
            if os.path.exists(c):
                data_path = c
                break

    if data_path and os.path.exists(data_path):
        import pandas as pd
        df = pd.read_csv(data_path)
        X = df["review"].tolist()[:50000]
        y = df["sentiment"].tolist()[:50000]
        return X, y, ["review"]

    # Synthetic fallback — 50 positive + 50 negative
    texts = []
    labels = []
    for text in SYNTHETIC_POSITIVE:
        texts.append(text)
        labels.append("positive")
    for text in SYNTHETIC_NEGATIVE:
        texts.append(text)
        labels.append("negative")

    # Augment with slight variations to have more data
    augmented = []
    aug_labels = []
    for i, (t, l) in enumerate(zip(texts, labels)):
        # Original
        augmented.append(t)
        aug_labels.append(l)
        # Slight variations
        for word in ["really", "truly", "absolutely", "definitely", "totally"]:
            augmented.append(f"{t} {word}." if not t.endswith('.') else t[:-1] + f" {word}.")
            aug_labels.append(l)

    return augmented, aug_labels, ["review"]


if __name__ == "__main__":
    X, y, fn = load_data()
    print(f"Loaded {len(X)} samples")
    print(f"Labels: {list(set(y))}")
