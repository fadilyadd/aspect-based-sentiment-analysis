"""
Data loader for News Category Classification.
Loads the news category dataset or generates synthetic data.
"""

import os


CATEGORIES = [
    "Business", "Sports", "Politics", "Technology", "Entertainment",
    "Science", "Health", "World"
]

SYNTHETIC_DATA = {
    "Business": [
        "Stock market reaches record high amid strong earnings reports from major tech companies",
        "Federal Reserve signals potential interest rate hike in coming months to combat inflation",
        "Tech giant announces $50 billion acquisition of leading renewable energy company",
        "Global trade tensions ease as new tariffs agreement signed between major economies",
        "Retail sales surge in Q4, beating analyst expectations and boosting economic outlook",
        "Cryptocurrency markets see major volatility after regulatory announcements from multiple countries",
        "Major bank reports record quarterly profits, driven by investment banking division growth",
        "Oil prices drop below $70 per barrel amid concerns over slowing global demand growth",
        "Startup unicorn valued at $10 billion after latest funding round led by top venture firms",
        "Supply chain disruptions ease as shipping costs return to pre-pandemic levels",
        "Central bank maintains current monetary policy stance, citing stable inflation outlook",
        "Corporate earnings season kicks off with mixed results from S&P 500 companies",
        "Manufacturing index shows expansion for third consecutive month, indicating sector strength",
        "Luxury goods sector outperforms expectations as consumer spending remains resilient",
        "Electric vehicle sales hit new record, challenging traditional automakers to accelerate transition",
        "Real estate market shows signs of cooling as mortgage rates reach 15-year highs",
        "Trade deficit narrows as exports increase to record levels in key markets",
        "Consumer confidence index rises to highest level in two years, signaling optimism",
        "Merger talks between major media companies spark consolidation speculation in entertainment sector",
        "Sustainability initiatives drive growth in green bonds market to record levels",
    ],
    "Sports": [
        "Championship game goes into overtime as underdog team stuns defending champions with late rally",
        "Star athlete signs record $500 million contract extension with team in historic deal",
        "Olympic Committee announces host city for 2036 Summer Games after years of deliberation",
        "Tennis champion wins Grand Slam title after incredible five-set comeback victory",
        "Soccer team advances to World Cup semifinals after dramatic penalty shootout victory",
        "Basketball rookie breaks scoring record in debut season with stunning 60-point game",
        "Marathon runner breaks world record by nearly two minutes in historic achievement",
        "Golf tournament ends with playoff as competitor sinks incredible 40-foot putt to win",
        "Swimmer wins gold medal in record time, cementing status as greatest of all time",
        "Coach inducted into Hall of Fame after leading team to ten consecutive championships",
        "Esports team wins world championship, taking home $5 million prize pool",
        "Track and field athlete tests positive and stripped of Olympic medal in doping scandal",
        "Formula One driver clinches championship title after dominant season with seven wins",
        "College football playoff bracket announced with three teams competing for national title",
        "Cricket team wins test series against rivals after thrilling run chase in final innings",
        "Boxing champion unifies weight class titles with unanimous decision victory",
        "NBA draft lottery results shock fans as struggling team wins top pick",
        "Baseball season opens with new rule changes aimed at increasing pace of play",
        "Skiing world cup tour cancelled due to severe weather conditions in Alpine region",
        "Women's soccer league announces expansion with new franchise in major metropolitan area",
    ],
    "Politics": [
        "President signs landmark infrastructure bill into law after months of bipartisan negotiations",
        "Senate passes sweeping climate legislation with historic 52-48 vote along party lines",
        "Supreme Court issues landmark ruling on voting rights case, striking down key provisions",
        "International summit reaches agreement on nuclear non-proliferation after marathon sessions",
        "New immigration policy announced as administration faces pressure from both sides of debate",
        "Cabinet member resigns amid controversy over undisclosed financial interests",
        "Former prime minister launches political comeback bid ahead of upcoming general election",
        "UN Security Council holds emergency session as geopolitical tensions escalate in region",
        "Governor signs state budget with record education funding after budget standoff ends",
        "Congressional hearings examine tech company practices and antitrust concerns in industry",
        "Diplomatic talks between rival nations resume after years of frozen relations",
        "Mayoral race tightens as candidates clash on urban development and public safety",
        "White House announces executive order on artificial intelligence regulation and oversight",
        "European Parliament passes major reform package affecting digital services across continent",
        "Opposition party gains ground in polls as approval ratings hit new lows for incumbent",
        "National security advisor briefs lawmakers on emerging threats in cybersecurity landscape",
        "Campaign finance records reveal unprecedented fundraising totals for upcoming election cycle",
        "Treaty negotiations stall over disagreements on enforcement mechanisms and compliance",
        "Municipal election results signal shift in voter priorities on housing and transportation",
        "Intelligence report declassified and released to public after years of legal battles",
    ],
    "Technology": [
        "Tech company unveils next-generation AI assistant that can autonomously complete complex tasks",
        "Major data breach exposes personal information of millions of users across multiple platforms",
        "Antitrust regulators file lawsuit against leading tech company for alleged market dominance abuse",
        "Revolutionary quantum computer achieves milestone with 1000-qubit processor demonstration",
        "Self-driving car company receives regulatory approval to launch robotaxi service in major city",
        "Open source AI model released with unprecedented capabilities, democratizing access to AI",
        "Semiconductor shortage shows signs of easing as chip production reaches new capacity milestones",
        "Social media platform introduces new privacy controls after data handling controversy",
        "Augmented reality glasses launch commercially, offering immersive computing experience",
        "Space company successfully tests reusable rocket system capable of rapid turnaround flights",
        "Cybersecurity researchers discover critical vulnerability affecting billions of connected devices",
        "Cloud computing market consolidation continues as major acquisition reshapes industry landscape",
        "Electric vehicle startup begins production of affordable long-range battery-powered cars",
        "Satellite internet constellation reaches global coverage milestone, connecting remote areas",
        "Machine learning model passes medical licensing exam with scores exceeding human doctors",
        "Smartphone manufacturer announces breakthrough in solid-state battery technology",
        "Developer ecosystem grows as platform surpasses 1 million active applications worldwide",
        "Tech layoffs continue as companies restructure amid economic uncertainty and market shifts",
        "Virtual reality platform launches with social features competing for metaverse dominance",
        "Chip designer unveils processor optimized for AI workloads, challenging market leaders",
    ],
    "Entertainment": [
        "Streaming platform releases highly anticipated series finale, breaking viewership records",
        "Acclaimed director wins Academy Award for Best Picture at star-studded Hollywood ceremony",
        "Blockbuster film opens with record-breaking $300 million worldwide opening weekend",
        "Music streaming service surpasses 500 million monthly active users globally",
        "Pop star announces world tour with stadium dates across five continents sold out instantly",
        "Broadway show extends run for third time due to unprecedented ticket demand",
        "Television network cancels long-running drama series after controversy over lead actor's remarks",
        "Virtual concert by digital artist attracts 100 million concurrent viewers worldwide",
        "Streaming wars intensify as new platform launches with exclusive content lineup",
        "Famous band reunites for anniversary tour after decade-long hiatus, tickets sell out in minutes",
        "Documentary series exposes shocking revelations, becoming most-watched series on platform",
        "Video game adaptation becomes highest-grossing film of the year at box office",
        "Award-winning author signs multi-book deal worth reported $50 million with major publisher",
        "Celebrity couple announces engagement at high-profile charity event attended by thousands",
        "Reality TV show returns for milestone season with cast changes and new format elements",
        "Independent film wins Palme d'Or at Cannes, launching unknown director into stardom",
        "Podcast series becomes cultural phenomenon, spawning merchandise and live events",
        "Comedy special by viral internet personality becomes Netflix's most-watched debut ever",
        "Musical adaptation of beloved novel announces Broadway premiere for next season",
        "Festival lineup announced featuring legendary headliners and breakthrough artists",
    ],
    "Science": [
        "Scientists discover new species of deep-sea creature with bioluminescent properties",
        "Breakthrough in nuclear fusion technology achieves net energy gain for second time",
        "Mars rover discovers organic compounds that could indicate past microbial life on planet",
        "Climate research reveals accelerated ice sheet melting in Antarctic region",
        "Gene therapy trial shows promising results for treating rare genetic disorder in children",
        "Astronomers detect mysterious radio signals from galaxy located 3 billion light-years away",
        "Ocean acidification threatens coral reef ecosystems worldwide, new study confirms",
        "Artificial enzyme developed that can break down plastic pollution in weeks instead of centuries",
        "Archaeological team uncovers ancient city dating back 9000 years in Middle Eastern dig site",
        "Quantum physics experiment confirms Einstein's predictions about quantum entanglement",
        "New antibiotic effective against drug-resistant bacteria discovered in soil sample",
        "Psychologists identify brain mechanism responsible for creativity and divergent thinking",
        "Space telescope captures clearest images of early universe galaxies from 13 billion years ago",
        "Neuroscience study maps brain regions involved in processing moral judgments and decisions",
        "Renewable energy research achieves record efficiency in solar cell technology",
        "Paleontologists discover perfectly preserved dinosaur fossil with intact soft tissue",
        "Immunotherapy approach shows breakthrough results in treating aggressive forms of cancer",
        "Biodiversity survey documents over 1000 new species in unexplored rainforest canopy",
        "Physics researchers observe new state of matter with potential computing applications",
        "Microbiome study reveals connection between gut bacteria and mental health conditions",
    ],
    "Health": [
        "New study links regular exercise to significant reduction in Alzheimer's disease risk",
        "FDA approves revolutionary gene therapy for treating inherited blindness condition",
        "Mental health awareness campaign launches as rates of anxiety and depression rise globally",
        "Research reveals processed food consumption associated with increased cardiovascular disease risk",
        "Breakthrough cancer treatment using patient's own immune cells achieves remission in trial",
        "Sleep researchers discover optimal sleep duration linked to reduced dementia risk in study",
        "Nutritionists recommend Mediterranean diet as best overall eating pattern for health",
        "Telehealth adoption accelerates as patients embrace virtual healthcare consultations",
        "Antibiotic resistance crisis deepens as new superbug strain identified in multiple countries",
        "Vaccine development for malaria shows 90% efficacy in large-scale clinical trial",
        "Physical therapy guidelines updated based on new research about chronic pain management",
        "Hospital systems face capacity challenges as respiratory illness cases spike in winter",
        "Public health officials warn about rising obesity rates among children worldwide",
        "New screening method detects early-stage pancreatic cancer with 95% accuracy",
        "Medication for treating opioid addiction becomes more accessible under new guidelines",
        "Wearable health devices shown to accurately detect irregular heart rhythms",
        "Dental researchers develop cavity-filling material that promotes natural tooth regeneration",
        "Nutrition science reveals surprising health benefits of previously discouraged foods",
        "Pandemic preparedness report calls for increased investment in surveillance systems",
        "Yoga and meditation programs shown to significantly reduce symptoms of PTSD",
    ],
    "World": [
        "Earthquake of magnitude 7.8 strikes region, triggering widespread rescue operations",
        "International peace talks begin as ceasefire agreement reached between conflicting parties",
        "Global humanitarian crisis worsens as millions face food insecurity and displacement",
        "Historic flooding devastates coastal cities as climate change intensifies extreme weather",
        "Diplomatic incident sparks tensions between nations over territorial waters dispute",
        "Cyclone makes landfall with 200 mph winds, causing catastrophic damage across island nation",
        "Refugee camp expands as conflict forces thousands to flee violence in home region",
        "International court issues arrest warrant for former leader accused of war crimes",
        "Global pandemic preparedness summit results in new cooperation framework between nations",
        "Trade agreement between regional blocs eliminates tariffs on thousands of products",
        "Volcanic eruption disrupts air travel across continent as ash cloud spreads hundreds of miles",
        "Historic peace treaty signed after decades of conflict between neighboring countries",
        "International investigation reveals sophisticated cyber espionage operation by state actors",
        "Drought conditions worsen across agricultural regions, threatening food production globally",
        "Nuclear safety concerns raised as aging power plant experiences cooling system failure",
        "Maritime boundary dispute resolved through international arbitration after years of negotiation",
        "Tsunami warning issued following undersea earthquake in Pacific region",
        "Global water crisis intensifies as aquifers depleted faster than natural replenishment",
        "Terrorism incident at major international airport leaves dozens injured and security tightened",
        "Historic elections in emerging democracy draw record turnout amid peaceful proceedings",
    ],
}


def load_data(data_dir=None, n_samples=None):
    """
    Load news category classification data.
    Returns X (list of combined headline+description), y (list of categories), feature_names.
    Falls back to synthetic data if no real dataset is found.
    """
    data_path = None
    if data_dir:
        candidates = [
            os.path.join(data_dir, "News_Category_Dataset.json"),
            os.path.join(data_dir, "news_category.json"),
            os.path.join(data_dir, "news.csv"),
        ]
        for c in candidates:
            if os.path.exists(c):
                data_path = c
                break

    if data_path and os.path.exists(data_path):
        import pandas as pd
        if data_path.endswith('.json'):
            df = pd.read_json(data_path, lines=True)
        else:
            df = pd.read_csv(data_path)
        text_col = None
        for col in df.columns:
            if 'text' in col.lower() or 'content' in col.lower():
                text_col = col
                break
        if text_col is None:
            headline_col = next((c for c in df.columns if 'headline' in c.lower()), None)
            desc_col = next((c for c in df.columns if 'description' in c.lower() or 'short_description' in c.lower()), None)
            if headline_col:
                if desc_col:
                    df['_combined'] = df[headline_col].fillna('') + ' ' + df[desc_col].fillna('')
                    text_col = '_combined'
                else:
                    text_col = headline_col
            else:
                text_col = df.columns[0]
        label_col = next((c for c in df.columns if 'category' in c.lower()), df.columns[-1])
        X = df[text_col].tolist()
        y = df[label_col].tolist()
        if n_samples:
            X = X[:n_samples]
            y = y[:n_samples]
        return X, y, ["headline", "short_description"]

    # Synthetic fallback
    texts = []
    labels = []

    for category, headlines in SYNTHETIC_DATA.items():
        for headline in headlines:
            texts.append(headline)
            labels.append(category)

    # Augment with variations
    augmented = []
    aug_labels = []
    for t, l in zip(texts, labels):
        augmented.append(t)
        aug_labels.append(l)
        # Add some with description-like augmentation
        if len(aug_labels) % 2 == 0:
            augmented.append(f"{t} More details are emerging as experts weigh in on implications.")
            aug_labels.append(l)

    if n_samples:
        augmented = augmented[:n_samples]
        aug_labels = aug_labels[:n_samples]

    return augmented, aug_labels, ["headline"]


if __name__ == "__main__":
    X, y, fn = load_data()
    print(f"Loaded {len(X)} samples")
    print(f"Categories: {sorted(set(y))}")
