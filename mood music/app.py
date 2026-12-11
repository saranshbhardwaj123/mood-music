# AI-Based Mood Detection and Hindi Music Recommendation System
# Run with:  python -m streamlit run app.py

import math
import random
import re
from collections import Counter
from urllib.parse import quote_plus

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------
# 1. TRAINING DATA (English + Roman Hinglish sentences for 7 moods)
# ---------------------------------------------------------------
TRAINING_DATA = {
    "Sad": [
        "sad", "i am sad", "i feel lonely", "i am crying", "my heart is broken",
        "i am upset and hurt", "feeling depressed and low", "i miss someone so much",
        "i am not happy", "not feeling good today", "udaas", "main bahut udaas hoon",
        "mera dil toot gaya", "mujhe rona aa raha hai", "akela mehsoos kar raha hoon",
        "mann dukhi hai", "bahut dard ho raha hai dil mein", "kisi ki yaad aa rahi hai",
        "main khush nahi hoon", "mood kharab hai",
    ],
    "Romantic": [
        "romantic", "i am in love", "i love you", "feeling romantic tonight",
        "i have a crush", "thinking about my love", "going on a date",
        "my heart beats for you", "pyaar", "mujhe pyaar ho gaya hai",
        "tumse mohabbat hai", "ishq wala feeling", "dil deewana ho gaya",
        "apne partner ki yaad mein romantic", "pyar bhara mausam",
        "tum bahut pyaare lagte ho",
    ],
    "Happy": [
        "happy", "i am very happy", "i feel great today", "such a wonderful day",
        "i am so excited and joyful", "i got good marks", "life is beautiful",
        "i am smiling", "khush", "main bahut khush hoon", "aaj maza aa gaya",
        "dil khush ho gaya", "aaj ka din bahut accha hai", "bahut khushi ho rahi hai",
        "mast mood hai", "result accha aaya",
    ],
    "Dance": [
        "dance", "i want to dance", "party time", "lets party tonight",
        "play some dance music", "feeling energetic on the dance floor",
        "it is a wedding celebration", "dj night", "nachna hai",
        "mujhe nachne ka mann hai", "party karni hai", "aaj thumke lagane hain",
        "shaadi mein dance karenge", "dhamaal machana hai", "dj wale gaana bajao",
        "jhoomne ka mann hai",
    ],
    "Relaxed": [
        "relaxed", "i want to relax", "feeling calm and peaceful", "i am chilling",
        "need some rest", "enjoying a quiet evening", "i want soothing music",
        "i am tired and want to sleep", "sukoon", "mujhe sukoon chahiye",
        "aaram karna hai", "shant mann hai", "thak gaya hoon neend aa rahi hai",
        "chill karne ka mann hai", "halka sangeet sunna hai", "chai ke saath aaram",
    ],
    "Motivated": [
        "motivated", "i want to achieve my goals", "i will succeed",
        "time to work hard", "i am going to the gym", "i need motivation to study",
        "i will never give up", "exam preparation and focus", "josh",
        "mujhe mehnat karni hai", "kuch bada karna hai", "haar nahi manunga",
        "sapne pure karne hain", "aaj padhai ka josh hai", "jeetna hai mujhe",
        "himmat aur hausla chahiye",
    ],
    "Adventure": [
        "adventure", "i want to travel", "going on a road trip", "lets go trekking",
        "i want to explore mountains", "planning a trip with friends",
        "camping in the forest", "long bike ride", "ghumna hai",
        "pahadon par jana hai", "safar par nikalna hai", "kahin ghoomne chalte hain",
        "trip ka plan hai", "trekking karni hai", "nayi jagah dekhni hai",
        "road trip par chalein",
    ],
}

# Common words that tell us nothing about mood
STOP_WORDS = [
    "i", "am", "is", "are", "the", "a", "an", "to", "my", "me", "it", "in", "on",
    "of", "for", "and", "so", "some", "very", "feel", "feeling", "want", "today",
    "tonight", "time", "with", "go", "going", "lets", "play", "need",
    "main", "mein", "mujhe", "mera", "hai", "hain", "hoon", "hu", "ho", "ka", "ki",
    "ke", "ko", "se", "par", "aaj", "raha", "rahi", "gaya", "bahut", "kar",
    "karna", "karni", "mann", "wala", "aa",
]

# ---------------------------------------------------------------
# 2. MOOD DETAILS: emoji, message and 3 songs
#    Paste a YouTube video link inside "" for each song.
# ---------------------------------------------------------------
MOODS = {
    "Sad": {
        "emoji": "😢",
        "message": "It's okay to feel low. Better days are coming.",
        "songs": [
            {"name": "Channa Mereya (Ae Dil Hai Mushkil)", "link": ""},
            {"name": "Agar Tum Saath Ho (Tamasha)", "link": ""},
            {"name": "Tujhe Bhula Diya (Anjaana Anjaani)", "link": ""},
        ],
    },
    "Romantic": {
        "emoji": "❤️",
        "message": "Love is in the air. Enjoy the moment!",
        "songs": [
            {"name": "Tum Hi Ho (Aashiqui 2)", "link": ""},
            {"name": "Raabta (Agent Vinod)", "link": ""},
            {"name": "Pehla Nasha (Jo Jeeta Wohi Sikandar)", "link": ""},
        ],
    },
    "Happy": {
        "emoji": "😊",
        "message": "Keep smiling and spread the happiness!",
        "songs": [
            {"name": "Love You Zindagi (Dear Zindagi)", "link": ""},
            {"name": "Gallan Goodiyaan (Dil Dhadakne Do)", "link": ""},
            {"name": "Aal Izz Well (3 Idiots)", "link": ""},
        ],
    },
    "Dance": {
        "emoji": "💃",
        "message": "Turn up the music and move your feet!",
        "songs": [
            {"name": "Badtameez Dil (Yeh Jawaani Hai Deewani)", "link": ""},
            {"name": "London Thumakda (Queen)", "link": ""},
            {"name": "Kala Chashma (Baar Baar Dekho)", "link": ""},
        ],
    },
    "Relaxed": {
        "emoji": "😌",
        "message": "Take a deep breath and enjoy the calm.",
        "songs": [
            {"name": "Iktara (Wake Up Sid)", "link": ""},
            {"name": "Kun Faya Kun (Rockstar)", "link": ""},
            {"name": "Khaabon Ke Parinday (Zindagi Na Milegi Dobara)", "link": ""},
        ],
    },
    "Motivated": {
        "emoji": "💪",
        "message": "You can do it. Keep going!",
        "songs": [
            {"name": "Zinda (Bhaag Milkha Bhaag)", "link": ""},
            {"name": "Chak De India (Chak De! India)", "link": ""},
            {"name": "Kar Har Maidaan Fateh (Sanju)", "link": ""},
        ],
    },
    "Adventure": {
        "emoji": "🏔️",
        "message": "New places are waiting. Start exploring!",
        "songs": [
            {"name": "Ilahi (Yeh Jawaani Hai Deewani)", "link": ""},
            {"name": "Safarnama (Tamasha)", "link": ""},
            {"name": "Phir Se Ud Chala (Rockstar)", "link": ""},
        ],
    },
}


# ---------------------------------------------------------------
# 3. MULTINOMIAL NAIVE BAYES (written in pure Python)
# ---------------------------------------------------------------
ALPHA = 0.5  # smoothing: stops a probability from becoming zero


def get_words(text):
    """Make text lowercase, split it into words and remove common words."""
    words = re.findall(r"\b\w\w+\b", text.lower())  # words of 2+ letters
    return [word for word in words if word not in STOP_WORDS]


@st.cache_resource
def train_model():
    word_counts = {}  # how often each word appears in each mood
    vocabulary = set()  # all different words in the training data

    for mood, sentences in TRAINING_DATA.items():
        word_counts[mood] = Counter()
        for sentence in sentences:
            words = get_words(sentence)
            word_counts[mood].update(words)
            vocabulary.update(words)

    return word_counts, vocabulary


def predict_mood(text):
    """Return the mood name, or None if the text is not understood."""
    word_counts, vocabulary = train_model()

    # keep only the words that the model knows
    words = [word for word in get_words(text) if word in vocabulary]
    if not set(words) - {"not", "nahi"}:  # "not"/"nahi" alone mean nothing
        return None

    total_sentences = sum(len(s) for s in TRAINING_DATA.values())
    scores = {}
    for mood, counts in word_counts.items():
        # start with how common this mood is: P(mood)
        score = math.log(len(TRAINING_DATA[mood]) / total_sentences)
        total_words = sum(counts.values())
        # add P(word | mood) for every word (logs let us add, not multiply)
        for word in words:
            probability = (counts[word] + ALPHA) / (total_words + ALPHA * len(vocabulary))
            score += math.log(probability)
        scores[mood] = score

    # on a tie, the first mood in A-Z order wins
    best_mood = max(sorted(scores), key=lambda mood: round(scores[mood], 9))

    # turn the scores into probabilities between 0 and 1
    highest = scores[best_mood]
    total = sum(math.exp(score - highest) for score in scores.values())
    if 1 / total < 0.30:  # model is not sure enough
        return None

    return best_mood


# ---------------------------------------------------------------
# 4. SHOW SONG CARDS AND VIDEO PLAYER
# ---------------------------------------------------------------
def show_songs(mood, key):
    songs = MOODS[mood]["songs"]

    columns = st.columns(3)
    for column, song in zip(columns, songs):
        column.markdown(
            f'<div class="card">🎵<br>{song["name"]}</div>', unsafe_allow_html=True
        )

    names = [song["name"] for song in songs]
    choice = st.radio("Select a song to play:", names, key=key)
    song = songs[names.index(choice)]

    if song["link"]:
        st.video(song["link"])
    else:
        st.info("No video link added yet for this song.")
        search = "https://www.youtube.com/results?search_query=" + quote_plus(choice)
        st.link_button("🔎 Find on YouTube", search)


# ---------------------------------------------------------------
# 5. PAGE DESIGN
# ---------------------------------------------------------------
st.set_page_config(page_title="Mood Music", page_icon="🎶", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(160deg, #dff1ff, #ece6ff, #ffffff); }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label { color: #2d2a55; }
    .stApp h1 { text-align: center; }
    .stApp button, .stApp a[data-testid^="stBaseLinkButton"] {
        background: #ffffff; border: 2px solid #b9a7f5;
    }
    .card {
        background: #ffffff; border: 2px solid #cbbcff; border-radius: 16px;
        padding: 16px; text-align: center; min-height: 130px; margin-bottom: 10px;
        color: #2d2a55; font-weight: 600;
        box-shadow: 0 4px 12px rgba(120, 100, 200, 0.18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session memory (cleared when the page is refreshed)
if "history" not in st.session_state:
    st.session_state.history = []
if "mood" not in st.session_state:
    st.session_state.mood = None
if "surprise" not in st.session_state:
    st.session_state.surprise = None

st.title("🎶 AI Mood Detection & Hindi Music Recommender")

home_tab, history_tab = st.tabs(["🏠 Detect Mood", "📊 History & Chart"])

# ---------------- Home tab ----------------
with home_tab:
    with st.form("mood_form"):
        text = st.text_input(
            "How are you feeling? (English or Hinglish)",
            placeholder="Example: main bahut khush hoon",
        )
        submitted = st.form_submit_button("✨ Detect My Mood")

    if submitted:
        st.session_state.surprise = None
        if not text.strip():
            st.session_state.mood = None
            st.warning("🙂 Please type a word or a sentence first.")
        else:
            mood = predict_mood(text)
            st.session_state.mood = mood
            if mood is None:
                st.warning("🤔 I could not understand your mood. Try: 'I am sad'.")
            else:
                st.session_state.history.append(mood)

    mood = st.session_state.mood
    if mood:
        st.subheader(f"Your mood: {mood} {MOODS[mood]['emoji']}")
        st.success(MOODS[mood]["message"])
        show_songs(mood, key=f"main_{mood}")

        if st.button("🎲 Surprise Me"):
            st.session_state.surprise = random.choice(MOODS[mood]["songs"])

        surprise = st.session_state.surprise
        if surprise:
            st.markdown(f"### 🎁 {surprise['name']}")
            if surprise["link"]:
                st.video(surprise["link"])
            else:
                st.info("No video link added yet for this song.")

        st.divider()
        st.subheader("🔄 Want to change your mood?")
        others = [name for name in MOODS if name != mood]
        new_mood = st.selectbox(
            "Choose the mood you want:", others, index=None, placeholder="Select a mood"
        )
        if new_mood:
            st.success(MOODS[new_mood]["message"])
            show_songs(new_mood, key=f"switch_{new_mood}")

# ---------------- History tab ----------------
with history_tab:
    history = st.session_state.history

    if not history:
        st.info("No moods detected yet.")
    else:
        st.subheader("🕘 Last 5 Moods")
        for number, past_mood in enumerate(reversed(history[-5:]), start=1):
            st.write(f"{number}. {past_mood} {MOODS[past_mood]['emoji']}")

        st.subheader("📊 Mood Distribution")
        counts = pd.Series(history).value_counts().reset_index()
        counts.columns = ["Mood", "Count"]
        st.bar_chart(counts, x="Mood", y="Count", color="#8f7ae5")

        # on_click runs before the page redraws, so the screen updates at once
        st.button("🗑️ Clear History", on_click=history.clear)