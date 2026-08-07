import numpy as np
import pandas as pd
import os


TOXIC_COMMENTS = [
    "You are such a complete idiot, go die in a hole!",
    "This is the dumbest thing I've ever read in my life.",
    "What the hell is wrong with you, you stupid moron?",
    "I will personally find you and hurt you for saying that.",
    "Shut up you worthless piece of garbage.",
    "Go back to where you came from, nobody wants you here.",
    "Your mother should have swallowed you, you worthless scumbag.",
    "This comment section is full of brain-dead idiots.",
    "I hope you get cancer and die, you disgusting creature.",
    "You people are all the same, dumb and useless.",
    "What a bunch of garbage opinions in this thread.",
    "Kill yourself already, nobody would miss you.",
    "You're the worst kind of human garbage on this planet.",
    "This site is run by complete idiots who don't know anything.",
    "Every single one of you is a worthless loser.",
    "You deserve to die a painful death for saying that.",
    "What a stupid, ignorant, and idiotic thing to say.",
    "These comments are an embarrassment to humanity.",
    "You should be ashamed of yourself, you pathetic loser.",
    "All you do is spread hate and garbage on this platform.",
    "What the hell were you thinking, you brain-dead moron?",
    "This is why the world would be better without people like you.",
    "I can't stand how stupid and annoying you are.",
    "You're nothing but a bunch of hateful garbage humans.",
    "Every comment from you is pure trash and stupidity.",
    "You are the most hateful, ignorant person I have ever seen.",
    "This entire community is filled with toxic garbage people.",
    "I wish terrible things upon you and your entire family.",
    "You are an absolute waste of oxygen and space.",
    "Nothing you say is worth anything, you stupid idiot.",
    "How dare you say something so disgusting and hateful.",
    "You are a disgrace to humanity and should be banned.",
    "I will destroy your life for making that comment.",
    "Your existence is a mistake and you should disappear.",
    "This is the kind of toxic garbage that ruins the internet.",
    "I hate everything about you and your stupid opinions.",
    "You people are what's wrong with society today.",
    "Die already, nobody wants you or your garbage opinions.",
    "What a hateful, bigoted, and disgusting thing to say.",
    "You should be ashamed, you pathetic excuse for a human.",
]

NON_TOXIC_COMMENTS = [
    "Great article! I really enjoyed reading your perspective on this topic.",
    "Thank you for sharing this information, it was very helpful.",
    "I agree with some points here, but I think we can discuss it respectfully.",
    "This is an interesting viewpoint, I had not considered it before.",
    "Could you please provide more details about the methodology used?",
    "I appreciate the time you took to write this, well done.",
    "The data in this article seems reliable and well-researched.",
    "I disagree with this conclusion but respect the argument presented.",
    "This is a fascinating topic that deserves more attention.",
    "Thank you for addressing this important issue.",
    "I found this very informative and will share it with others.",
    "The author makes some valid points here worth considering.",
    "I would love to see a follow-up article on this subject.",
    "This is a well-written piece with clear arguments.",
    "Interesting perspective, though I might add some additional context.",
    "The examples provided really help illustrate the main point.",
    "I learned something new today, thank you for that.",
    "This discussion has been very productive and educational.",
    "I appreciate the balanced approach taken in this analysis.",
    "Great work bringing attention to this important topic.",
    "The statistics cited here are quite compelling.",
    "I had a different experience but can see where you're coming from.",
    "This is exactly the kind of content this community needs.",
    "Thank you for being so thorough in your research.",
    "I will definitely be applying some of these insights to my work.",
    "A thoughtful and nuanced take on a complex issue.",
    "Your explanation really helped clarify this concept for me.",
    "This deserves more visibility, please keep posting similar content.",
    "I respect your opinion even though I see it differently.",
    "The examples are very relatable and well-chosen.",
    "This has been a great discussion, learned a lot from everyone.",
    "Thank you for keeping this conversation civil and productive.",
    "I bookmarked this page for future reference.",
    "The references at the end are very useful for further reading.",
    "This is a refreshing change from the usual content online.",
    "Well organized and easy to follow, great job!",
    "I appreciate how you addressed counterarguments fairly.",
    "This topic is close to my heart, thank you for covering it.",
    "The visual aids really helped me understand the concept better.",
    "Looking forward to more content like this from you.",
    "A very balanced and well-reasoned article.",
]


def generate_synthetic_toxic_data():
    """Generate realistic synthetic toxic/non-toxic comment dataset."""
    np.random.seed(42)
    rows = []

    # Add base toxic and non-toxic comments
    for comment in TOXIC_COMMENTS:
        rows.append({"comment_text": comment, "is_toxic": 1})

    for comment in NON_TOXIC_COMMENTS:
        rows.append({"comment_text": comment, "is_toxic": 0})

    # Generate variations for more data
    toxic_prefixes = ["Seriously", "Again", "Wow", "Look here", "Everyone knows that", "Let's be honest", "Truth is", "Face it"]
    toxic_suffixes = ["forever", "you all", "in this place", "at this point", "honestly", "seriously", "truly", "always"]
    toxic_word_combos = [
        "incredibly stupid", "absolutely ridiculous", "completely useless",
        "totally wrong", "utterly mindless", "completely idiotic",
        "utterly disgusting", "completely brain-dead", "absolutely worthless",
    ]
    non_prefixes = ["I think", "In my opinion", "From what I understand", "Based on research", "Generally speaking"]
    non_middles = [
        "this is an important issue that deserves attention.",
        "we should consider multiple perspectives on this.",
        "the evidence supports a nuanced understanding of this topic.",
        "this approach seems reasonable given the available information.",
        "I appreciate the balanced viewpoint here.",
        "there are several factors to consider here.",
        "this aligns with what experts have found.",
        "we should approach this with an open mind.",
    ]

    for _ in range(150):
        # Toxic variations
        prefix = np.random.choice(toxic_prefixes)
        combo = np.random.choice(toxic_word_combos)
        suffix = np.random.choice(toxic_suffixes)
        toxic_text = f"{prefix}, {combo}, {suffix}."
        rows.append({"comment_text": toxic_text, "is_toxic": 1})

        # Non-toxic variations
        pref = np.random.choice(non_prefixes)
        mid = np.random.choice(non_middles)
        non_text = f"{pref}, {mid}"
        rows.append({"comment_text": non_text, "is_toxic": 0})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def load_data():
    """Load dataset from data/dataset.csv, generating synthetic data if missing."""
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'dataset.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        print("[loader] No dataset.csv found — generating synthetic toxic comment data...")
        df = generate_synthetic_toxic_data()
        os.makedirs(os.path.join(os.path.dirname(__file__), 'data'), exist_ok=True)
        df.to_csv(data_path, index=False)
        print(f"[loader] Saved synthetic data to {data_path} ({len(df)} rows)")

    X = df['comment_text'].fillna('').tolist()
    y = df['is_toxic'].values
    feature_names = ['comment_text']
    return X, y, feature_names
