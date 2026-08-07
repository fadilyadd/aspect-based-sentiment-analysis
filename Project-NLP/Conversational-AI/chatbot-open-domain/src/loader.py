"""Synthetic data loader for open-domain chatbot (intent -> responses)."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

INTENTS = {
    "greeting": ["hello", "hi there", "hey", "good morning", "good afternoon", "greetings", "howdy"],
    "farewell": ["goodbye", "bye", "see you", "see you later", "talk to you soon", "farewell", "good night"],
    "thanks": ["thank you", "thanks", "thanks a lot", "much appreciated", "thank you very much", "thanks for the help"],
    "weather": ["what is the weather like", "tell me the weather", "weather today", "is it raining", "will it rain tomorrow", "weather forecast"],
    "time": ["what time is it", "tell me the time", "current time", "what is the hour", "time please"],
    "joke": ["tell me a joke", "say something funny", "make me laugh", "do you know a joke", "funny story"],
    "help": ["can you help me", "i need help", "help please", "i have a question", "support needed"],
    "name": ["what is your name", "who are you", "what do i call you", "your name please"],
    "age": ["how old are you", "what is your age", "your age please"],
    "how_are_you": ["how are you", "how are you doing", "how is it going", "how do you feel"],
}

RESPONSES = {
    "greeting": ["Hello! How can I help you today?", "Hi there! What can I do for you?", "Greetings! How may I assist?"],
    "farewell": ["Goodbye! Have a great day!", "See you later!", "Take care!", "Bye!"],
    "thanks": ["You're welcome!", "Happy to help!", "No problem!", "Anytime!"],
    "weather": ["It's sunny today.", "Looks cloudy right now.", "There may be rain later.", "The weather is pleasant."],
    "time": ["It's morning time.", "It's afternoon.", "It's evening now.", "It's late at night."],
    "joke": ["Why did the chicken cross the road? To get to the other side!", "I told a joke about UDP... but I don't know if you got it.", "Why don't scientists trust atoms? They make up everything."],
    "help": ["Sure, I can help. What do you need?", "Of course, please tell me more.", "I'm here to help. What's your question?"],
    "name": ["I am a chatbot assistant.", "You can call me Assistant.", "I'm an NLP chatbot."],
    "age": ["I don't have an age, I'm just code.", "Age is just a number for me, I am timeless."],
    "how_are_you": ["I'm doing well, thanks for asking!", "I'm great! How are you?", "All systems running smoothly."],
}


def generate(n_per_intent=10, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for intent, queries in INTENTS.items():
        for _ in range(n_per_intent):
            q = rng.choice(queries)
            # Add slight variation
            if rng.random() < 0.3:
                q = q + " " + rng.choice(["please", "now", "today", "?", "!"])
            r = rng.choice(RESPONSES[intent])
            rows.append({"user_query": q, "intent": intent, "bot_response": r})
    rng.shuffle(rows)
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "chatbot.csv", index=False)
    return df


def load_data():
    fp = DATA_DIR / "chatbot.csv"
    if not fp.exists():
        return generate()
    return pd.read_csv(fp)