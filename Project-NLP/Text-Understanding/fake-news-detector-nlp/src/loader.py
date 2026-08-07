import numpy as np
import pandas as pd
import os


def generate_synthetic_fake_news_data():
    """Generate realistic synthetic fake news / real news dataset."""
    np.random.seed(42)

    fake_templates = [
        "BREAKING: {} — You won't believe what happened next!",
        "SHOCKING: {} reveals terrifying secret about {}",
        "URGENT: {} just admitted the truth about {}",
        "EXPOSED: The mainstream media won't tell you about {}",
        "CONFIDENTIAL: {} caught red-handed doing {}",
        "ALERT: {} is hiding a massive scandal involving {}",
        "INCREDIBLE: {} shares bombshell information about {}",
        "WARNING: {} conspiracy theory confirmed by new evidence",
        "SENSATIONAL: {} uncovered shocking details about {}",
        "MUST READ: {} finally reveals what happened to {}",
        "WOW: {} says {} is the biggest fraud in history",
        "REVEALED: {} plans secret attack on {} — details inside",
        "UNBELIEVABLE: {} discovered that {} has been lying all along",
        "TOP SECRET: {} document leaked exposing {}",
        "VIRAL: {} shares never-before-seen footage of {}",
        "SCANDAL: {} faces jail time over {} allegations",
        "BOMBSHELL: {} admits {} scandal was orchestrated",
        "OUTRAGEOUS: {} refuses to comment on {} controversy",
        "DEVELOPING: {} sources confirm {} story is true",
        "FRIGHTENING: {} warns that {} will destroy the world",
    ]

    real_templates = [
        "Federal Reserve announces interest rate decision for Q{}",
        "Scientists at {} publish peer-reviewed study on {} in Nature",
        "European Union reaches agreement on {} regulations",
        "WHO releases updated guidelines for {} treatment protocols",
        "NASA confirms {} mission timeline for {} launch window",
        "World Bank releases economic outlook report for {}",
        "Supreme Court hears arguments in {} case involving {}",
        "IMF reports on {} economic growth trends in {}",
        "Researchers at {} University discover new {} treatment",
        "United Nations Security Council discusses {} resolution",
        "FDA approves {} for treatment of {} conditions",
        "Climate scientists at {} publish report on {} trends",
        "International Monetary Fund forecasts {} GDP growth for {}",
        "WHO declares {} outbreak under control in {} region",
        "MIT researchers develop new approach to {} using {}",
        "OECD releases {} economic survey for {} member nations",
        " Lancet publishes clinical trial results for {} drug",
        "European Central Bank maintains {} monetary policy stance",
        "Stanford researchers find {} link to {} in major study",
        "Global health officials meet to discuss {} prevention strategies",
    ]

    topics = [
        "vaccines", "climate change", "election fraud", "economic collapse",
        "UFO sightings", "health supplements", "political scandal", "celebrity news",
        "tech companies", "banking sector", "energy crisis", "food safety",
        "medical breakthrough", "space exploration", "cybersecurity threat",
        "renewable energy", "global trade", "immigration policy", "tax reform",
        "housing market", "artificial intelligence", "5G networks", "pandemic response",
        "central bank digital currency", "stock market manipulation",
    ]

    entities = [
        "the government", "Big Pharma", "Big Tech", "the media",
        "the FBI", "the CIA", "the White House", "Congress",
        "the United Nations", "the WHO", "NASA", "the Fed",
        "silicon valley", "Wall Street", "Hollywood", "the Vatican",
        "the military", "intelligence agencies", "the deep state",
        "major banks", "the pharmaceutical industry", "social media giants",
    ]

    fake_texts = []
    for _ in range(1500):
        t = np.random.choice(fake_templates)
        topic = np.random.choice(topics)
        entity = np.random.choice(entities)
        title = t.format(entity, topic)
        text = f"{title} " + " ".join([
            f"According to sources close to {entity}, {topic} has been "
            f"confirmed as a major issue. Experts warn that {topic} could "
            f"have devastating consequences for everyone. The truth about "
            f"{topic} has been hidden for years, but now finally exposed. "
            f"Share this article to spread awareness about {topic} before "
            f"it's too late. Many are questioning why {entity} would hide "
            f"such critical information about {topic}."
            for _ in range(3)
        ])
        fake_texts.append({"title": title, "text": text, "label": 1})

    real_texts = []
    for _ in range(1500):
        t = np.random.choice(real_templates)
        q1 = np.random.randint(1, 5)
        topic = np.random.choice(topics)
        entity = np.random.choice(entities)
        region = np.random.choice(["Southeast Asia", "Europe", "North America", "Middle East", "Africa", "Asia-Pacific"])
        year = np.random.randint(2020, 2025)
        title = t.format(q1, topic, year)
        text = f"{title}. " + " ".join([
            f"According to the official report published by {entity}, "
            f"the {topic} situation has shown measurable improvement this quarter. "
            f"Researchers from multiple institutions have confirmed these findings "
            f"through peer review and independent verification. The data indicates "
            f"a positive trend that experts attribute to coordinated policy efforts. "
            f"Stakeholders remain cautiously optimistic about the outlook for {topic}."
            for _ in range(3)
        ])
        real_texts.append({"title": title, "text": text, "label": 0})

    all_data = fake_texts + real_texts
    df = pd.DataFrame(all_data).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def load_data():
    """Load dataset from data/dataset.csv, generating synthetic data if missing."""
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'dataset.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        print("[loader] No dataset.csv found — generating synthetic fake news data...")
        df = generate_synthetic_fake_news_data()
        os.makedirs(os.path.join(os.path.dirname(__file__), 'data'), exist_ok=True)
        df.to_csv(data_path, index=False)
        print(f"[loader] Saved synthetic data to {data_path} ({len(df)} rows)")

    # Combine title and text for richer features
    df['combined'] = df['title'].fillna('') + " " + df['text'].fillna('')
    X = df['combined'].tolist()
    y = df['label'].values
    feature_names = ['text']
    return X, y, feature_names
