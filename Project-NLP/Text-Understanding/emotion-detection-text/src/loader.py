"""Synthetic data loader for emotion detection."""
import numpy as np

EMOTIONS = ["happy", "sad", "angry", "fearful", "surprised", "neutral"]
EMOTION_KEYWORDS = {
    "happy": ["great", "love", "wonderful", "joy", "amazing", "fantastic", "happy", "excellent", "delighted", "pleased"],
    "sad": ["unfortunate", "disappointed", "unhappy", "miss", "lonely", "cry", "hurt", "painful", "grief", "sorrow"],
    "angry": ["hate", "furious", "mad", "angry", "rage", "annoyed", "irritated", "frustrated", "outraged", "bitter"],
    "fearful": ["scared", "afraid", "terrified", "nervous", "anxious", "worried", "dread", "panic", "horror", "fright"],
    "surprised": ["wow", "unexpected", "shocked", "amazed", "astonished", "stunned", "surprising", "unbelievable", "incredible", "remarkable"],
    "neutral": ["information", "report", "document", "file", "data", "record", "system", "process", "result", "state"],
}

SEED = 42


def generate_texts(n=400):
    rng = np.random.RandomState(SEED)
    texts, labels = [], []

    emotion_pool = EMOTIONS * (n // len(EMOTIONS) + 1)
    rng.shuffle(emotion_pool)

    base_templates = [
        "I feel {} about this situation.",
        "The news is really {} today.",
        "This is {} and I cannot believe it.",
        "Wow, that seems {}!",
        "Everything feels {} right now.",
        "I am {} with the result.",
        "The weather makes me feel {}.",
        "It is quite {} to see this.",
    ]

    for i in range(n):
        emotion = emotion_pool[i]
        kw = rng.choice(EMOTION_KEYWORDS[emotion])
        template = rng.choice(base_templates)
        # 20% chance of mixing emotion keyword
        if rng.random() < 0.2:
            other_emotion = rng.choice([e for e in EMOTIONS if e != emotion])
            other_kw = rng.choice(EMOTION_KEYWORDS[other_emotion])
            text = template.format(kw) + f" {other_kw}"
        else:
            text = template.format(kw)

        # Add noise words
        noise_words = ["actually", "really", "very", "quite", "so", "much", "really"]
        if rng.random() < 0.3:
            noise = rng.choice(noise_words)
            words = text.split()
            pos = int(rng.randint(0, len(words) + 1))
            words.insert(pos, noise)
            text = " ".join(words)

        texts.append(text)
        labels.append(emotion)

    return texts, labels
