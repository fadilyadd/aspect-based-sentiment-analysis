import numpy as np
import pandas as pd
import os


def generate_synthetic():
    np.random.seed(42)
    texts = []
    labels = []

    templates = {
        "smileys": [
            "I'm so happy today! Everything is wonderful!",
            "That is hilarious! I can't stop laughing!",
            "Feeling great! Life is good!",
            "Wow, that is amazing!",
            "Yay! Great news!",
            "I'm so excited about this!",
            "This is the best day ever!",
            "Ha ha, so funny!",
            "I love it! Absolutely love it!",
            "So happy right now!",
            "What a delightful surprise!",
            "This makes me so joyful!",
            "I am thrilled about this!",
            "Everything is going perfectly!",
            "So glad to hear that!",
            "Fantastic! Absolutely fantastic!",
            "I am overjoyed!",
            "Such wonderful news!",
            "This is so cool!",
            "I feel so blessed!",
            "That is awesome!",
            "I am having a great time!",
            "What a beautiful moment!",
            "My heart is so full of joy!",
            "Simply the best!",
        ],
        "animals": [
            "My cat is sleeping on my lap right now.",
            "Look at this cute puppy!",
            "I saw a beautiful bird outside today.",
            "The dog followed me home.",
            "My fish tank looks amazing.",
            "I love visiting the zoo.",
            "A butterfly landed on my flower.",
            "The kitten is so playful today.",
            "I saw a deer in the garden this morning.",
            "My rabbit loves carrots so much.",
            "Look at this owl I spotted!",
            "The horse at the farm is huge.",
            "My turtle is 20 years old!",
            "I rescued a little squirrel.",
            "The panda at the sanctuary is so cute.",
            "I love watching the dolphins play.",
            "My hamster runs on the wheel all night.",
            "The fox was hiding behind the tree.",
            "I found a cute frog by the pond.",
            "The seal waved at me!",
            "My bird learned a new song.",
            "The lion at the museum looks so real.",
            "I love my furry friends.",
            "The puppy is barking at the mailman.",
            "My goldfish is the smartest ever!",
        ],
        "food": [
            "I'm cooking pasta for dinner tonight.",
            "This pizza is absolutely delicious!",
            "I made fresh homemade bread today.",
            "The sushi restaurant opened near us.",
            "Chocolate cake is my weakness!",
            "I'm having a BBQ party this weekend.",
            "Fresh fruit salad for breakfast!",
            "The bakery around the corner is amazing.",
            "I tried the new ramen place downtown.",
            "Homemade soup is so comforting.",
            "Ice cream on a hot day is perfect.",
            "I'm baking cookies with my kids.",
            "The steak was cooked to perfection.",
            "Tacos and margaritas sound great!",
            "I love breakfast pancakes with syrup.",
            "The farmers market has fresh veggies.",
            "I'm making a salad with everything in it.",
            "This coffee is exactly what I needed.",
            "The burger joint is the best in town.",
            "I am starving! Need food now!",
            "My mom makes the best lasagna ever.",
            "Sushi night is the best night!",
            "The food at this restaurant is incredible.",
            "I'm craving something sweet right now.",
            "Dim sum for brunch sounds perfect!",
        ],
        "activities": [
            "I'm going to the gym this morning.",
            "Let's play basketball after work!",
            "The concert last night was amazing!",
            "I am learning to play the guitar.",
            "Going hiking in the mountains this weekend.",
            "My soccer team won the championship!",
            "I love swimming in the ocean.",
            "Watching the game with friends tonight.",
            "Yoga class at 6am, here I come!",
            "I finished my first marathon!",
            "The festival this weekend was so fun!",
            "I am playing tennis with my brother.",
            "The movie was absolutely thrilling!",
            "Going cycling through the park tomorrow.",
            "I love dancing at parties!",
            "The camping trip was incredible!",
            "I went skiing for the first time!",
            "My book club meets every Thursday.",
            "Painting is so relaxing for me.",
            "Volleyball at the beach is the best!",
            "The theater show was breathtaking!",
            "I am training for a triathlon.",
            "The arcade was so much fun!",
            "Running along the river at sunrise!",
            "Photography walk in the city today.",
        ],
        "objects": [
            "I just bought a new laptop!",
            "My phone battery died again.",
            "The camera takes amazing photos.",
            "I need a new backpack for travel.",
            "The watch I ordered finally arrived!",
            "My headphones are broken.",
            "The television screen is huge!",
            "I love my new headphones!",
            "The bag I bought is so stylish.",
            "My computer is running slow.",
            "The book I ordered is here!",
            "I need to buy new glasses.",
            "The mirror in the hallway is cracked.",
            "My umbrella is in my bag.",
            "The guitar is beautiful and sounds great.",
            "I lost my keys again!",
            "The ring is absolutely stunning.",
            "I just got new furniture delivered!",
            "My alarm clock didn't go off today.",
            "The lamp gives perfect warm light.",
            "I found an old photo album!",
            "My wallet is leather and handmade.",
            "The bracelet is a birthday gift.",
            "I need to fix the door lock.",
            "My sneakers are worn out.",
        ],
        "symbols": [
            "Check out my new profile picture!",
            "No way! That is unbelievable!",
            "I love you so much!",
            "This is a verified account!",
            "All done! Task completed!",
            "Please check the important details!",
            "Subscribe to my channel now!",
            "Shopping cart is full and ready!",
            "The new logo is #1 in design!",
            "This sale is 50% off!",
            "Please read the instructions carefully.",
            "The password has special characters.",
            "Star rating: 5 out of 5 stars!",
            "Follow me for daily updates!",
            "The heart symbol represents love.",
            "Welcome! Please sign in here.",
            "The email has an attachment.",
            "Bookmark this page for later!",
            "Please agree to the terms first.",
            "Reply to this message ASAP.",
            "Use the search icon to find things.",
            "This website uses HTTPS encryption.",
            "Share this with your friends!",
            "Turn on notifications please!",
            "The question mark means clarification needed.",
        ],
    }

    for category, phrases in templates.items():
        for phrase in phrases:
            texts.append(phrase)
            labels.append(category)

    df = pd.DataFrame({"text": texts, "emoji_category": labels})
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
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
    X = df["text"].values
    y = df["emoji_category"].values
    return X, y, None
