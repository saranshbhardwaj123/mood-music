# AI-Based Mood Detection and Hindi Music Recommendation System
# Run with:  python -m streamlit run app.py



from io import BytesIO
from urllib.parse import quote

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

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
# 2. MOOD DETAILS: emoji, message and 5 songs
#    Each song has a YouTube link. Change it here if a video does not play.
# ---------------------------------------------------------------
MOODS = {
    "Sad": {
        "emoji": "😢",
        "message": "Aaj dil thoda udaas sahi,\nPar kal ki subah khaas sahi.",
        "songs": [
            {"name": "Channa Mereya (Ae Dil Hai Mushkil)", "link": "https://www.youtube.com/watch?v=284Ov7ysmfA"},
            {"name": "Agar Tum Saath Ho (Tamasha)", "link": "https://www.youtube.com/watch?v=xRb8hxwN5zc"},
            {"name": "Tujhe Bhula Diya (Anjaana Anjaani)", "link": "https://www.youtube.com/watch?v=4zkI8GqYLSQ"},
            {"name": "Phir Le Aya Dil (Barfi)", "link": "https://www.youtube.com/watch?v=2AO2Utn2eoU"},
            {"name": "Hamari Adhuri Kahani (Hamari Adhuri Kahani)", "link": "https://www.youtube.com/watch?v=w-WJY5zGItk"},
        ],
    },
    "Romantic": {
        "emoji": "❤️",
        "message": "Nazron se jo baat ho jaaye,\nDil ki har raat khaas ho jaaye.",
        "songs": [
            {"name": "Tum Hi Ho (Aashiqui 2)", "link": "https://www.youtube.com/watch?v=IJq0yyWug1k"},
            {"name": "Raabta (Agent Vinod)", "link": "https://www.youtube.com/watch?v=zlt38OOqwDc"},
            {"name": "Raataan Lambiyan (Shershaah)", "link": "https://www.youtube.com/watch?v=_lEPbzbsVqg"},
            {"name": "Tum Se Hi (Jab We Met)", "link": "https://www.youtube.com/watch?v=mt9xg0mmt28"},
            {"name": "Kesariya (Brahmastra)", "link": "https://www.youtube.com/watch?v=50M10TAjc7E"},
        ],
    },
    "Happy": {
        "emoji": "😊",
        "message": "Hansi tumhari yunhi khilti rahe,\nHar pal nayi khushi milti rahe.",
        "songs": [
            {"name": "Ude Dil Befikre (Befikre)", "link": "https://www.youtube.com/watch?v=gXe-KWe-YMs"},
            {"name": "Gallan Goodiyaan (Dil Dhadakne Do)", "link": "https://www.youtube.com/watch?v=jCEdTq3j-0U"},
            {"name": "Aal Izz Well (3 Idiots)", "link": "https://www.youtube.com/watch?v=uz9QHe9bqjE"},
            {"name": "Matargashti (Tamasha)", "link": "https://www.youtube.com/watch?v=6vKucgAeF_Q"},
            {"name": "Dil Dhadakne Do (Zindagi Na Milegi Dobara)", "link": "https://www.youtube.com/watch?v=WuMWwPHTSoY"},
        ],
    },
    "Dance": {
        "emoji": "💃",
        "message": "Dhol baje to rukna kaisa,\nJhoom ke nacho, jhukna kaisa.",
        "songs": [
            {"name": "Badtameez Dil (Yeh Jawaani Hai Deewani)", "link": "https://www.youtube.com/watch?v=II2EO3Nw4m0"},
            {"name": "London Thumakda (Queen)", "link": "https://www.youtube.com/watch?v=udra3Mfw2oo"},
            {"name": "Kala Chashma (Baar Baar Dekho)", "link": "https://www.youtube.com/watch?v=kMCQA7y2bfc"},
            {"name": "Nagada Sang Dhol (Ram Leela)", "link": "https://www.youtube.com/watch?v=3X7x4Ye-tqo"},
            {"name": "Kar Gayi Chull (Kapoor and Sons)", "link": "https://www.youtube.com/watch?v=-sWXx1mbgtU"},
        ],
    },
    "Relaxed": {
        "emoji": "😌",
        "message": "Dheemi hawa aur shaam suhani,\nSukoon se likho apni kahani.",
        "songs": [
            {"name": "Iktara (Wake Up Sid)", "link": "https://www.youtube.com/watch?v=_DQxbGZz54Q"},
            {"name": "Kho Gaye Hum Kahan (Baar Baar Dekho)", "link": "https://www.youtube.com/watch?v=vt4jX0iRgCg"},
            {"name": "Khaabon Ke Parinday (Zindagi Na Milegi Dobara)", "link": "https://www.youtube.com/watch?v=cscdqZUdgCk"},
            {"name": "Shaam (Aisha)", "link": "https://www.youtube.com/watch?v=fFyXcX-s0C8"},
            {"name": "Kabira (Yeh Jawaani Hai Deewani)", "link": "https://www.youtube.com/watch?v=2cyAzr9LbvM"},
        ],
    },
    "Motivated": {
        "emoji": "💪",
        "message": "Mushkil se tum haar na maano,\nApni taaqat khud pehchaano.",
        "songs": [
            {"name": "Zinda (Bhaag Milkha Bhaag)", "link": "https://www.youtube.com/watch?v=fP6MNznzVcQ"},
            {"name": "Chak De India (Chak De! India)", "link": "https://www.youtube.com/watch?v=OQVU_cJdxxU"},
            {"name": "Kar Har Maidaan Fateh (Sanju)", "link": "https://www.youtube.com/watch?v=9iIX4PBplAY"},
            {"name": "Lakshya (Lakshya)", "link": "https://www.youtube.com/watch?v=8DMF0U6xV78"},
            {"name": "Dangal (Dangal)", "link": "https://www.youtube.com/watch?v=jMfvlh0tjyo"},
        ],
    },
    "Adventure": {
        "emoji": "🏔️",
        "message": "Raahein nayi, naya aasmaan,\nChal pado, bulata hai jahaan.",
        "songs": [
            {"name": "Ilahi (Yeh Jawaani Hai Deewani)", "link": "https://www.youtube.com/watch?v=fdubeMFwuGs"},
            {"name": "Safarnama (Tamasha)", "link": "https://www.youtube.com/watch?v=7mTDBsdfw88"},
            {"name": "Phir Se Ud Chala (Rockstar)", "link": "https://www.youtube.com/watch?v=2mWaqsC3U7k"},
            {"name": "Hairat (Anjaana Anjaani)", "link": "https://www.youtube.com/watch?v=wqTQNs9sO6M"},
            {"name": "Yun Hi Chala Chal (Swades)", "link": "https://www.youtube.com/watch?v=259wjv5-5NE"},
        ],
    },
}

# Your app's web address (used in the WhatsApp message)
APP_LINK = "https://mood-music-lfsdijeugcyn9f23co6kjx.streamlit.app"

# Theme for each mood: (background color, button color, decoration)
SKY_THEME = ("#d6efff", "#9edcff", "🎵 ☁️ 🎵")
THEMES = {
    "Sad": ("#e1e9fa", "#bdcff5", "🌧️ ☁️ 🌧️"),
    "Romantic": ("#ffe3e8", "#ffb3c4", "💕 🌹 💕"),
    "Happy": ("#fff6c9", "#ffe066", "☀️ 🌼 ☀️"),
    "Dance": ("#f0e6ff", "#d6bfff", "🪩 💃 🪩"),
    "Relaxed": ("#dcf8f4", "#a5eadf", "🍃 🌊 🍃"),
    "Motivated": ("#ffead6", "#ffc999", "🔥 🏆 🔥"),
    "Adventure": ("#e3f7e0", "#b5e8ad", "🌲 🏔️ 🌲"),
}


# ---------------------------------------------------------------
# 3. TRAIN THE MODEL (runs only once)
# ---------------------------------------------------------------
@st.cache_resource
def train_model():
    sentences = []
    labels = []
    for mood, examples in TRAINING_DATA.items():
        for sentence in examples:
            sentences.append(sentence)
            labels.append(mood)

    vectorizer = CountVectorizer(stop_words=STOP_WORDS)  # text -> word counts
    X = vectorizer.fit_transform(sentences)

    model = MultinomialNB(alpha=0.5)  # learns which words belong to which mood
    model.fit(X, labels)
    return vectorizer, model


def predict_mood(text):
    """Return the mood name, or None if the text is not understood."""
    vectorizer, model = train_model()
    X = vectorizer.transform([text])

    # words from the text that the model knows ("not"/"nahi" alone mean nothing)
    known = set(vectorizer.inverse_transform(X)[0]) - {"not", "nahi"}
    if not known:
        return None

    probabilities = model.predict_proba(X)[0]
    if probabilities.max() < 0.30:  # model is not sure enough
        return None

    return model.classes_[probabilities.argmax()]


# ---------------------------------------------------------------
# 4. SMALL HELPER FUNCTIONS
# ---------------------------------------------------------------
def all_songs():
    return [song for info in MOODS.values() for song in info["songs"]]


def cover(song):
    """Picture of the YouTube video, used like an album cover."""
    video_id = song["link"].split("v=")[-1]
    return f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# These functions run when a button is clicked
def play(song):
    st.session_state.playing = song
    recent = st.session_state.recent
    if song["name"] in recent:
        recent.remove(song["name"])
    recent.insert(0, song["name"])
    del recent[3:]  # keep only the last 3


def toggle_like(name):
    liked = st.session_state.liked
    if name in liked:
        liked.remove(name)
    else:
        liked.append(name)


def switch_mood(mood):
    st.session_state.mood = mood
    st.session_state.playing = None


def show_cards(songs, where):
    """Show songs as cards, 3 in a row, with a Play button."""
    for start in range(0, len(songs), 3):
        columns = st.columns(3)
        for column, song in zip(columns, songs[start:start + 3]):
            title, movie = song["name"].rstrip(")").split(" (", 1)
            playing = st.session_state.playing == song
            liked = song["name"] in st.session_state.liked
            with column:
                st.markdown(
                    f'<div class="card {"active" if playing else ""}">'
                    f'<div class="cover" style="background-image:url({cover(song)}),'
                    f'linear-gradient(135deg,var(--accent),var(--bg))"></div>'
                    f'<div class="song">{title}</div>'
                    f'<div class="movie">{movie}</div></div>',
                    unsafe_allow_html=True,
                )
                left, right, _ = st.columns([1, 1, 2])
                left.button(
                    "⏸" if playing else "▶",
                    key=f"play_{where}_{song['name']}",
                    on_click=play, args=(song,),
                )
                right.button(
                    "💙" if liked else "🤍",
                    key=f"like_{where}_{song['name']}",
                    on_click=toggle_like, args=(song["name"],),
                )


def make_card(mood, song_name):
    """Draw a square picture that can be shared."""
    background, accent, _ = THEMES[mood]
    image = Image.new("RGB", (1080, 1080), background)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((70, 70, 1010, 1010), radius=50, fill="#ffffff")
    draw.rounded_rectangle((70, 70, 1010, 400), radius=50, fill=accent)

    def write(text, y, size):
        font = ImageFont.load_default(size=size)
        while draw.textlength(text, font=font) > 860:  # shrink long text
            size -= 2
            font = ImageFont.load_default(size=size)
        draw.text((540, y), text, font=font, fill="#10233f", anchor="mm")

    write("MY MOOD TODAY", 165, 44)
    write(mood.upper(), 285, 130)
    first, second = MOODS[mood]["message"].split("\n")
    write(first, 540, 50)
    write(second, 615, 50)
    write("NOW LISTENING", 780, 34)
    write(song_name, 850, 46)
    write("MoodTunes", 950, 34)

    file = BytesIO()
    image.save(file, format="PNG")
    return file.getvalue()


def show_share_card(mood):
    st.subheader("🖼️ Share Your Mood Card")
    song = st.session_state.playing or MOODS[mood]["songs"][0]
    picture = make_card(mood, song["name"])
    st.image(picture, width=360)
    left, right = st.columns(2)
    left.download_button(
        "⬇️ Download Card", picture, file_name=f"{mood}_mood_card.png", mime="image/png"
    )
    text = f"My mood today: {mood}\n{MOODS[mood]['message']}\n🎵 {song['name']}\n{APP_LINK}"
    right.link_button("💬 Share text on WhatsApp", "https://wa.me/?text=" + quote(text))
    st.caption("For Instagram or Snapchat: download the card, then post it from your phone or app.")


def show_player():
    song = st.session_state.playing
    if song:
        st.markdown(
            f'<div class="now">🎧 NOW PLAYING<br><b>{song["name"]}</b></div>',
            unsafe_allow_html=True,
        )
        st.video(song["link"], autoplay=True)


# ---------------------------------------------------------------
# 5. PAGE DESIGN (light colors, music-app style)
# ---------------------------------------------------------------
st.set_page_config(page_title="MoodTunes", page_icon="🎧", layout="wide")

st.markdown(
    """
    <style>
    :root { --bg: #d6efff; --accent: #9edcff; }
    .stApp { background: linear-gradient(180deg, var(--bg) 0%, #ffffff 75%); }
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: var(--bg); }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp li,
    [data-testid="stSidebar"] * { color: #10233f; }

    .stApp button, .stApp button:hover, .stApp button:focus, .stApp button:active { background: var(--accent) !important; border: none; border-radius: 30px; font-weight: 700; }
    .stApp button p, .stApp button span { color: #10233f; }
    .stApp button:hover { filter: brightness(0.96); }

    .stApp [data-testid="stForm"] { border: none; padding: 0; }
    .stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp input {
        background: #ffffff !important; color: #10233f !important; border-radius: 30px;
    }
    .stApp input::placeholder { color: #66708f !important; }

    .hero { background: var(--accent); border-radius: 18px; padding: 28px; margin: 12px 0; }
    .stApp .hero div { color: #10233f; }
    .hero .big { font-size: 40px; font-weight: 800; }
    .card {
        background: #ffffff; border-radius: 14px; padding: 12px; margin-bottom: 8px;
        border: 2px solid transparent; box-shadow: 0 4px 14px rgba(16, 35, 63, 0.14);
    }
    .card:hover { transform: translateY(-4px); }
    .card.active { border-color: var(--accent); }
    .cover { height: 140px; border-radius: 10px; background-size: cover; background-position: center; }
    .song { color: #10233f; font-weight: 700; margin-top: 8px; min-height: 48px; }
    .movie { color: #5b6b87; font-size: 14px; min-height: 42px; }
    .note, .now {
        background: #ffffff; border-left: 5px solid var(--accent); border-radius: 10px;
        padding: 14px; margin: 10px 0; color: #10233f;
    }
    .bar { background: var(--accent); height: 22px; border-radius: 12px; margin-bottom: 12px; }
    /* menu as light pills instead of dark circles */
    [data-testid="stRadioOption"] > div > div:first-child { display: none; }
    [data-testid="stRadioOption"] {
        background: #ffffff; border-radius: 30px; padding: 8px 16px; margin-bottom: 8px;
    }
    [data-testid="stRadioOption"][data-selected="true"] { background: var(--accent); }
    .stApp [data-testid="stTextInputRootElement"] {
        background: #ffffff !important; border-color: var(--accent) !important; border-radius: 30px;
    }
    .stApp a[data-testid^="stBaseLinkButton"] {
        background: var(--accent); border: none; border-radius: 30px;
    }
    .stApp a[data-testid^="stBaseLinkButton"] p { color: #10233f; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session memory (cleared when the page is refreshed)
for name, value in {"history": [], "liked": [], "recent": [], "mood": None, "playing": None}.items():
    if name not in st.session_state:
        st.session_state[name] = value

# ---------------------------------------------------------------
# 6. SIDEBAR MENU
# ---------------------------------------------------------------
st.sidebar.markdown("## 🎧 MoodTunes")
page = st.sidebar.radio(
    "Menu", ["🏠 Home", "💙 Liked Songs", "📊 My Moods"], label_visibility="collapsed"
)

# ---------------- Home page ----------------
if page == "🏠 Home":
    st.title("AI Mood Detection & Hindi Music Recommender")

    with st.form("mood_form"):
        text = st.text_input(
            "How are you feeling? (English or Hinglish)",
            placeholder="Example: main bahut khush hoon",
        )
        submitted = st.form_submit_button("✨ Detect My Mood")

    if submitted:
        st.session_state.playing = None
        if not text.strip():
            st.session_state.mood = None
            note("🙂 Please type a word or a sentence first.")
        else:
            mood = predict_mood(text)
            st.session_state.mood = mood
            if mood is None:
                note("🤔 I could not understand your mood. Try: 'I am sad'.")
            else:
                st.session_state.history.append(mood)

    mood = st.session_state.mood
    if mood:
        info = MOODS[mood]
        st.markdown(
            f'<div class="hero">'
            f'<div>{THEMES[mood][2]} YOUR MOOD PLAYLIST</div>'
            f'<div class="big">{info["emoji"]} {mood}</div>'
            f'<div><i>{info["message"].replace(chr(10), "<br>")}</i></div></div>',
            unsafe_allow_html=True,
        )
        show_player()
        show_cards(info["songs"], "main")

        if mood == "Sad":
            st.subheader("🪜 Mood Lift Journey")
            note("Step by step: first feel it, then relax, then smile.")
            journey = [MOODS[m]["songs"][0] for m in ["Sad", "Relaxed", "Happy"]]
            show_cards(journey, "journey")

        show_share_card(mood)

    st.subheader("🔄 Want to change your mood?" if mood else "🎛️ Or pick a mood")
    columns = st.columns(4)
    others = [name for name in MOODS if name != mood]
    for number, name in enumerate(others):
        columns[number % 4].button(
            f"{MOODS[name]['emoji']} {name}", key=f"tile_{name}",
            on_click=switch_mood, args=(name,), use_container_width=True,
        )

# ---------------- Liked Songs page ----------------
elif page == "💙 Liked Songs":
    st.title("💙 Liked Songs")
    liked = [song for song in all_songs() if song["name"] in st.session_state.liked]
    if not liked:
        note("No liked songs yet. Press 🤍 under any song.")
    else:
        show_player()
        show_cards(liked, "liked")

# ---------------- History and chart page ----------------
else:
    st.title("📊 My Moods")
    history = st.session_state.history

    if not history:
        note("No moods detected yet.")
    else:
        st.subheader("🕘 Last 5 Moods")
        for number, past_mood in enumerate(reversed(history[-5:]), start=1):
            note(f"{number}. {MOODS[past_mood]['emoji']} {past_mood}")

        st.subheader("📈 Mood Distribution")
        counts = pd.Series(history).value_counts()  # Pandas counts each mood
        for name, count in counts.items():
            width = int(count / counts.max() * 100)
            st.markdown(
                f"{MOODS[name]['emoji']} **{name}**: {count}"
                f'<div class="bar" style="width:{width}%"></div>',
                unsafe_allow_html=True,
            )

        st.button("🗑️ Clear History", on_click=history.clear)

# Shown last, so the left side is always up to date
side = st.sidebar
side.markdown("---")

song = st.session_state.playing
if song:
    side.markdown("**🎧 Now Playing**")
    side.markdown(
        f'<div class="card"><div class="cover" style="background-image:url({cover(song)}),'
        f'linear-gradient(135deg,var(--accent),var(--bg))"></div>'
        f'<div class="song">{song["name"]}</div></div>',
        unsafe_allow_html=True,
    )

if st.session_state.history:
    top = pd.Series(st.session_state.history).value_counts().idxmax()
    side.markdown(f"**🏆 Top Mood:** {MOODS[top]['emoji']} {top}")

if st.session_state.recent:
    side.markdown("**🕘 Recently Played**")
    for name in st.session_state.recent:
        side.markdown(f"🎵 {name}")

if st.session_state.mood:
    side.markdown("**✍️ Aaj ki Shayari**")
    side.markdown("*" + MOODS[st.session_state.mood]["message"].replace("\n", "*  \n*") + "*")

side.markdown(f"**Moods detected:** {len(st.session_state.history)}")
side.markdown(f"**Liked songs:** {len(st.session_state.liked)}")

# Change page colors to match the mood (also shown last)
mood = st.session_state.mood
background, accent, _ = THEMES[mood] if mood else SKY_THEME
st.markdown(
    f"<style>:root {{ --bg: {background}; --accent: {accent}; }}</style>",
    unsafe_allow_html=True,
)