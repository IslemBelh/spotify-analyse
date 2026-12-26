import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

st.set_page_config(page_title="Analyse Spotify", page_icon="🎵", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def charger():
    return pd.read_csv("spotify_light.csv.gz")


df = charger()

# ---------- En-tête ----------
st.title(f"🎵 Analyse de {len(df):,} morceaux Spotify".replace(",", " "))
st.markdown("**Question : qu'est-ce qui rend un morceau populaire, "
            "et comment la musique a-t-elle évolué depuis 1950 ?**")

# ---------- Filtres ----------
st.sidebar.header("Filtres")
annees = st.sidebar.slider("Période", 1950, 2020, (1950, 2020))
explicite = st.sidebar.selectbox("Contenu", ["Tous", "Explicite", "Non explicite"])

d = df[df["year"].between(*annees)]
if explicite == "Explicite":
    d = d[d["explicit"] == 1]
elif explicite == "Non explicite":
    d = d[d["explicit"] == 0]

c1, c2, c3 = st.columns(3)
c1.metric("Morceaux", f"{len(d):,}".replace(",", " "))
c2.metric("Popularité moyenne", f"{d['popularity'].mean():.1f}")
c3.metric("Durée moyenne (min)", f"{d['duration_min'].mean():.1f}")

# ---------- Onglets ----------
t1, t2, t3, t4 = st.tabs(["Popularité", "Évolution", "Corrélations", "Genres et titres"])

with t1:
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        sns.histplot(d["popularity"], bins=30, kde=True, color="#1DB954", ax=ax)
        ax.set_title("Distribution de la popularité")
        st.pyplot(fig)
        st.caption("La majorité des morceaux ont une popularité entre 20 et 45.")
    with col2:
        fig, ax = plt.subplots()
        sns.boxplot(data=d, x="explicit", y="popularity", hue="explicit",
                    palette=["#1DB954", "#E8115B"], legend=False, ax=ax)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Non explicite", "Explicite"])
        ax.set_xlabel("")
        ax.set_title("Popularité selon le contenu explicite")
        st.pyplot(fig)
        st.caption("Les morceaux explicites sont plus populaires, mais ils sont aussi plus récents.")

with t2:
    evo = d.groupby("year")[["energy", "danceability", "valence", "loudness"]].mean()
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        evo[["energy", "danceability", "valence"]].plot(ax=ax)
        ax.set_title("Caractéristiques audio par année")
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots()
        evo["loudness"].plot(ax=ax, color="#E8115B")
        ax.set_title("Volume sonore (dB) par année")
        st.pyplot(fig)
    st.caption("Depuis 1950, la musique est plus énergique, plus forte et plus dansante, "
               "et moins joyeuse depuis 2010.")

with t3:
    cols = ["popularity", "danceability", "energy", "loudness", "speechiness",
            "acousticness", "instrumentalness", "liveness", "valence", "tempo", "duration_min"]
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(d[cols].corr(), annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                    annot_kws={"size": 7}, ax=ax)
        ax.set_title("Corrélations")
        st.pyplot(fig)
    with col2:
        ech = d.sample(min(5000, len(d)), random_state=42)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(data=ech, x="loudness", y="energy", hue="popularity",
                        palette="viridis", alpha=0.5, ax=ax)
        ax.set_title("Volume sonore vs énergie")
        st.pyplot(fig)
    st.caption("Aucune variable audio n'explique fortement la popularité (maximum 0,28).")

with t4:
    col1, col2 = st.columns(2)
    with col1:
        g = (d.groupby("main_genre")
             .agg(nb=("popularity", "count"), pop=("popularity", "mean"))
             .query("nb >= 200").nlargest(10, "pop").reset_index())
        fig, ax = plt.subplots()
        sns.barplot(data=g, x="pop", y="main_genre", hue="main_genre",
                    palette="viridis", legend=False, ax=ax)
        ax.set_title("Genres les plus populaires")
        ax.set_ylabel("")
        st.pyplot(fig)
    with col2:
        stop = {"the","a","of","in","to","de","la","le","and","feat","version","remastered",
                "remaster","live","mix","mixed","from","with","for","el","en","y","remix","radio",
                "edit","original","mono","stereo","ft","i","me","my","you","it","on","no","is",
                "your","do","we","all","be","te","mi","na","lo","que","del","ao","un","por","und",
                "der","die","da","se","tu","di","si","at","up","out","if","so","as","can","ti",
                "con","las","les","du","il","una","ma","ya","ke","ka","hai","cut","single",
                "soundtrack","instrumental","acoustic","theme","digital","part","pt","vol",
                "that","what","this","are","don't","i'm","when","got","get","let","one","not"}
        texte = " ".join(d["name"].dropna().astype(str).sample(min(30000, len(d)), random_state=42))
        wc = WordCloud(width=800, height=500, background_color="white",
                       stopwords=stop, min_word_length=3, colormap="viridis").generate(texte)
        fig, ax = plt.subplots()
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("Mots fréquents dans les titres")
        st.pyplot(fig)
