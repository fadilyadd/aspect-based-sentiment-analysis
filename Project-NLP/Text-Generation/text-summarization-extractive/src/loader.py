import numpy as np
import pandas as pd
import os
import re


def sentence_tokenize(text):
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def generate_synthetic():
    np.random.seed(42)

    articles = [
        {
            "text": (
                "Artificial intelligence is transforming industries across the globe. "
                "Machine learning algorithms are now capable of performing tasks that were "
                "once thought to require human intelligence. From image recognition to "
                "natural language processing, AI systems are achieving remarkable accuracy. "
                "Companies are investing billions of dollars in AI research and development. "
                "The technology has implications for healthcare, finance, transportation, and "
                "many other sectors. Experts believe that AI will continue to reshape the "
                "way we live and work in the coming decades."
            ),
        },
        {
            "text": (
                "Climate change remains one of the most pressing challenges facing humanity today. "
                "Rising global temperatures are causing glaciers to melt and sea levels to rise. "
                "Extreme weather events are becoming more frequent and more severe. "
                "Scientists urge governments to take immediate action to reduce carbon emissions. "
                "Renewable energy sources like solar and wind are growing rapidly. "
                "Electric vehicles are becoming more affordable and popular. "
                "Many countries have committed to achieving carbon neutrality by 2050. "
                "Individual actions like reducing waste and conserving energy also matter."
            ),
        },
        {
            "text": (
                "The global economy is undergoing a significant transformation driven by technology. "
                "E-commerce has grown exponentially in recent years, changing how people shop. "
                "Remote work has become the new normal for millions of office workers. "
                "Digital payment systems are replacing cash transactions in many places. "
                "Cryptocurrencies and blockchain technology are disrupting traditional finance. "
                "Supply chains are being reconfigured to be more resilient and flexible. "
                "Small businesses are leveraging digital tools to compete with larger enterprises. "
                "The future of work will likely be more distributed and technology-driven."
            ),
        },
        {
            "text": (
                "Space exploration has entered a new era with private companies joining governments. "
                "SpaceX has successfully launched and landed reusable rockets multiple times. "
                "NASA's Artemis program aims to return humans to the Moon by 2025. "
                "Mars colonization is no longer science fiction but a serious engineering challenge. "
                "Satellite internet constellations are bringing broadband to remote areas. "
                "Telescopes like the James Webb Space Telescope are revealing the universe's secrets. "
                "International collaboration continues to drive scientific discovery in space. "
                "Commercial space tourism is expected to become accessible within this decade."
            ),
        },
        {
            "text": (
                "The healthcare industry is experiencing a digital revolution. "
                "Telemedicine has made it possible for patients to consult doctors from home. "
                "Wearable devices can monitor vital signs and detect health issues early. "
                "Artificial intelligence is helping doctors diagnose diseases more accurately. "
                "Electronic health records are improving the coordination of patient care. "
                "Gene editing technologies like CRISPR offer hope for treating genetic disorders. "
                "Personalized medicine based on individual genetics is becoming a reality. "
                "Healthcare costs remain a challenge, but technology is helping to address efficiency."
            ),
        },
        {
            "text": (
                "Education is being transformed by digital technology and online learning platforms. "
                "MOOCs from top universities are providing free education to millions worldwide. "
                "Students can now access courses from anywhere with an internet connection. "
                "Interactive simulations and virtual labs are making learning more engaging. "
                "Adaptive learning systems personalize the educational experience for each student. "
                "Language learning apps use AI to provide instant feedback on pronunciation. "
                "The traditional classroom is evolving to incorporate more technology. "
                "Educators are exploring how to best blend online and in-person instruction."
            ),
        },
        {
            "text": (
                "The sports industry has embraced data analytics to gain competitive advantages. "
                "Teams now employ data scientists to analyze player performance and strategy. "
                "Wearable sensors track athlete biometrics including heart rate and movement. "
                "Video analysis tools help coaches break down opponents' tactics in detail. "
                "Sports betting platforms use complex algorithms to set odds. "
                "Fantasy sports leagues have created new engagement models for fans. "
                "Stadium experiences are being enhanced with augmented reality features. "
                "Social media has changed how athletes connect with their audiences."
            ),
        },
        {
            "text": (
                "The food industry is responding to growing consumer demand for healthier options. "
                "Plant-based meat alternatives have moved from niche to mainstream shelves. "
                "Restaurants are expanding their menus to include vegan and vegetarian choices. "
                "Food delivery apps have revolutionized how people order and receive meals. "
                "Vertical farms are bringing fresh produce to urban areas year-round. "
                "Consumer awareness about sustainable and ethical food sourcing is increasing. "
                "Food waste reduction has become a priority for retailers and restaurants. "
                "Personalized nutrition based on genetic profiles is an emerging trend."
            ),
        },
    ]

    rows = []
    for art in articles:
        sentences = sentence_tokenize(art["text"])
        rows.append({
            "text": art["text"],
            "sentences": "|SENT|".join(sentences),
        })

    df = pd.DataFrame(rows)
    return df


def load_data():
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "dataset.csv")
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        np.random.seed(42)
        df = generate_synthetic()
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
    texts = df["text"].values
    sentence_lists = [
        s.split("|SENT|") for s in df["sentences"].values
    ]
    return texts, sentence_lists, None
