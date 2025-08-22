import re
import time
import math
import feedparser
import pandas as pd
import streamlit as st
import altair as alt
from collections import Counter
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# One-time downloads (cached by Streamlit)
@st.cache_resource
def setup_nltk():
    nltk.download('vader_lexicon', quiet=True)
    return SentimentIntensityAnalyzer()

sia = setup_nltk()

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below between both but by
could did do does doing down during each few for from further had has have having he he'd he'll he's her here here's
hers herself him himself his how how's i i'd i'll i'm i've if in into is it it's its itself let's me more most my
myself nor of on once only or other ought our ours ourselves out over own same she she'd she'll she's should so some
such than that that's the their theirs them themselves then there there's these they they'd they'll they're they've this
those through to too under until up very was we we'd we'll we're we've were what what's when when's where where's which
while who who's whom why why's with would you you'd you'll you're you've your yours yourself yourselves
""".split())

def clean_text(s):
    s = s.lower()
    s = re.sub(r'http\S+|www\.\S+', ' ', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def tokens(s):
    return [t for t in clean_text(s).split() if t not in STOPWORDS and len(t) > 2 and not t.isnumeric()]

def bigrams(tok):
    return [f"{tok[i]} {tok[i+1]}" for i in range(len(tok)-1)]

def fetch_reddit_rss(subreddit, listing, time_range, limit):
    """
    listing: 'top' or 'hot'
    time_range: 'day' or 'week' (applies to 'top' only)
    """
    base = f"https://www.reddit.com/r/{subreddit}/{listing}/.rss"
    if listing == "top":
        base += f"?t={'day' if time_range=='Last 24h' else 'week'}"
    feed = feedparser.parse(base)
    entries = feed.entries[:limit]
    rows = []
    for e in entries:
        title = e.title
        link = e.link
        # Try to parse score/comments from common patterns in RSS summary (not guaranteed)
        summary = getattr(e, "summary", "")
        score = None
        comments = None
        # Fallback: leave NaN if not found
        rows.append({
            "title": title,
            "link": link,
            "summary": summary,
            "score": score,
            "comments": comments
        })
    return pd.DataFrame(rows)

st.set_page_config(page_title="Reddit Trend Scraper", page_icon="🧭", layout="wide")
st.title("🧭 Reddit Trend Scraper (No API Key)")

with st.sidebar:
    st.header("Settings")
    subreddit = st.text_input("Subreddit (no r/)", value="dataisbeautiful")
    listing = st.selectbox("Listing", ["top", "hot"])
    time_range = st.selectbox("Time range", ["Last 24h", "Last 7d"]) if listing == "top" else "Last 24h"
    limit = st.slider("Posts to analyze", min_value=10, max_value=200, value=80, step=10)
    st.caption("Tip: Use ~80–150 posts for quick trends.")
    run = st.button("Fetch & Analyze")

if run:
    with st.spinner("Fetching posts…"):
        df = fetch_reddit_rss(subreddit, listing, time_range, limit)
        if df.empty:
            st.warning("No posts found. Try another subreddit or lower the limit.")
            st.stop()

    # sentiment
    df["title_clean"] = df["title"].apply(clean_text)
    df["sentiment"] = df["title"].apply(lambda s: sia.polarity_scores(s)["compound"])

    # tokens & ngrams
    df["tokens"] = df["title"].apply(tokens)
    all_tokens = [t for row in df["tokens"] for t in row]
    all_bigrams = [b for row in df["tokens"] for b in bigrams(row)]

    top_n = 20
    top_tokens = Counter(all_tokens).most_common(top_n)
    top_bigrams = Counter(all_bigrams).most_common(top_n)

    # Layout
    col1, col2 = st.columns([1.4, 1])
    with col1:
        st.subheader(f"Recent posts in r/{subreddit}")
        st.dataframe(df[["title", "link", "sentiment"]])

    with col2:
        st.subheader("Download")
        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"{subreddit}_posts.csv")

    # Charts
    st.markdown("### Keyword frequency (unigrams)")
    uni_df = pd.DataFrame(top_tokens, columns=["token", "count"])
    if not uni_df.empty:
        chart = alt.Chart(uni_df).mark_bar().encode(
            x=alt.X('count:Q', title='Count'),
            y=alt.Y('token:N', sort='-x', title='Token')
        ).properties(height=400)
        st.altair_chart(chart, use_container_width=True)
    else:
        st.info("No tokens extracted.")

    st.markdown("### Keyword frequency (bigrams)")
    bi_df = pd.DataFrame(top_bigrams, columns=["bigram", "count"])
    if not bi_df.empty:
        chart2 = alt.Chart(bi_df).mark_bar().encode(
            x=alt.X('count:Q', title='Count'),
            y=alt.Y('bigram:N', sort='-x', title='Bigram')
        ).properties(height=400)
        st.altair_chart(chart2, use_container_width=True)
    else:
        st.info("No bigrams extracted.")

    st.markdown("### Sentiment distribution (title compound score)")
    hist = alt.Chart(df).mark_bar().encode(
        x=alt.X('sentiment:Q', bin=alt.Bin(maxbins=30), title='Compound sentiment'),
        y=alt.Y('count()', title='Posts')
    ).properties(height=300)
    st.altair_chart(hist, use_container_width=True)

    st.markdown("### Top posts (by positive/negative sentiment)")
    top_pos = df.sort_values("sentiment", ascending=False).head(10)[["title", "link", "sentiment"]]
    top_neg = df.sort_values("sentiment", ascending=True).head(10)[["title", "link", "sentiment"]]
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Most Positive**")
        st.dataframe(top_pos)
    with c2:
        st.write("**Most Negative**")
        st.dataframe(top_neg)

    st.caption("Note: Scores/comments not always present via RSS. For richer metrics, switch to Reddit API (PRAW).")
else:
    st.info("Enter a subreddit and click **Fetch & Analyze** to see trends.")
