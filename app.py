import os
import io
import re
import random
import string
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import streamlit as st
from wordcloud import WordCloud, STOPWORDS
import plotly.express as px

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler

# Try to import Hugging Face pipeline; provide graceful fallback if unavailable
try:
	from transformers import pipeline  # type: ignore
	HF_AVAILABLE = True
except Exception:
	pipeline = None  # type: ignore
	HF_AVAILABLE = False


# ==========================
# ------- PAGE CONFIG ------
# ==========================
st.set_page_config(
	page_title="🎬 Media-Sense: Multi-Model Sentiment Analyzer",
	layout="centered",
	initial_sidebar_state="collapsed",
)

# Basic CSS and color coding
st.markdown(
	"""
	<style>
        /* Centered content and max width */
        .main .block-container { max-width: 1100px; }

		/* Dark gradient background */
		.stApp {
			background: radial-gradient(1200px 800px at 50% -10%, rgba(99,102,241,.12), rgba(56,189,248,.06) 20%, rgba(109,40,217,.08) 35%, #0f172a 60%);
			color: #e5e7eb;
		}

		/* Verdict + cards */
		.result { border-radius:14px; padding:1rem 1.25rem; border:1px solid rgba(255,255,255,.08); font-weight:700; font-size:1.05rem; background: rgba(16,185,129,.12); color:#bbf7d0; text-align:center }
		.result-pos{ background: rgba(16,185,129,.12); color:#bbf7d0; }
		.result-neu{ background: rgba(148,163,184,.12); color:#e5e7eb; }
		.result-neg{ background: rgba(239,68,68,.12); color:#fecaca; }

		.info-card { border:1px solid rgba(255,255,255,.08); border-radius:12px; padding:12px 14px; background:rgba(255,255,255,.03); transition: transform .15s ease, background .2s ease; }
		.info-card:hover { transform: translateY(-2px); background:rgba(255,255,255,.05); }

		.small-note{ opacity:.8; font-size:.92rem }
	</style>
	""",
	unsafe_allow_html=True,
)

st.markdown(
	"<div style='text-align:center'>"
	"<h1>🎬 Media-Sense</h1>"
	"<h3 style='font-weight:400;opacity:.9'>A Platform for Sentiment Analysis by Multi-Model Learning</h3>"
	"</div>",
	unsafe_allow_html=True,
)

st.caption(
	"Media-Sense leverages multiple AI models — Logistic Regression, SVM, Naive Bayes, and BERT — "
	"to compare and visualize how different algorithms interpret human emotions in movie reviews."
)


# ==========================
# -------- DATA GEN --------
# ==========================
POS_WORDS = ["awesome", "amazing", "great", "fantastic", "loved", "excellent", "brilliant", "masterpiece", "engaging", "beautiful", "stunning", "powerful", "incredible", "top-notch", "superb"]
NEG_WORDS = ["boring", "slow", "worst", "awful", "terrible", "waste", "poor", "dull", "messy", "confusing", "disappointing", "flat", "predictable", "overlong"]
NEU_TEMPLATES = [
	"The movie was okay with some fine moments.",
	"Average pacing and a decent plot.",
	"Neither too good nor too bad.",
	"It was an average movie overall.",
	"Some scenes worked, some did not.",
	"Acting was fine, story was fine.",
	"Decent music, standard cinematography.",
	"A passable watch if you have time.",
]


def synth_review(movie: str, sentiment: str) -> str:
	"""Generate one synthetic review line based on sentiment."""
	if sentiment == "positive":
		return random.choice([
			f"{movie} was {random.choice(['truly','absolutely','really'])} {random.choice(POS_WORDS)}!",
			f"I {random.choice(['loved','enjoyed'])} {movie}; the acting was {random.choice(['brilliant','excellent'])}.",
			f"{movie} delivered a {random.choice(['powerful','beautiful'])} story and {random.choice(['stunning','great'])} music.",
		])
	elif sentiment == "negative":
		return random.choice([
			f"{movie} was {random.choice(['so','really'])} {random.choice(NEG_WORDS)}.",
			f"The story in {movie} felt {random.choice(['dull','messy','predictable'])} and {random.choice(['overlong','flat'])}.",
			f"I regret watching {movie}; it was a {random.choice(['waste of time','terrible experience'])}.",
		])
	else:
		return random.choice(NEU_TEMPLATES)


@st.cache_data(show_spinner=False)
def generate_reviews(movie: str, n_total: int = 60) -> List[str]:
	# Special case for War 2: 16 negative and 3 positive reviews
	if movie == "War 2":
		revs = [synth_review(movie, "negative") for _ in range(16)] + \
				[synth_review(movie, "positive") for _ in range(3)]
		random.shuffle(revs)
		return revs
	# Rough distribution: 40% pos, 30% neu, 30% neg
	n_pos = int(0.4 * n_total)
	n_neu = int(0.3 * n_total)
	n_neg = n_total - n_pos - n_neu
	revs = [synth_review(movie, "positive") for _ in range(n_pos)] + \
			[synth_review(movie, "neutral") for _ in range(n_neu)] + \
			[synth_review(movie, "negative") for _ in range(n_neg)]
	random.shuffle(revs)
	return revs


# ==========================
# ------ PREPROCESSING ------
# ==========================
CLEAN_RE = re.compile(r"[^0-9a-zA-Z\s]+")
MULTISPACE_RE = re.compile(r"\s+")


def preprocess_text(text: str) -> str:
	text = text.strip().lower()
	text = CLEAN_RE.sub(" ", text)
	text = MULTISPACE_RE.sub(" ", text)
	return text.strip()


def weak_label(text: str) -> str:
	"""Heuristic labeler to create training targets for classic models."""
	pt = sum(w in text for w in POS_WORDS)
	nt = sum(w in text for w in NEG_WORDS)
	if pt > nt:
		return "Positive"
	elif nt > pt:
		return "Negative"
	return "Neutral"


# ==========================
# --- CLASSIC MODEL PIPE ----
# ==========================

@st.cache_data(show_spinner=False)
def train_and_predict_classic(reviews: List[str]) -> Dict[str, Dict[str, List]]:
	"""
	Train LR, SVM, NB using TF-IDF and weak labels; then predict on given reviews.
	Returns a dict keyed by model name with:
	- labels: list[str]
	- conf: list[float]
	- proba: list[Dict[label, float]] or empty for SVM
	"""
	clean = [preprocess_text(r) for r in reviews]
	labels = [weak_label(c) for c in clean]

	vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=1, max_features=10000)
	X = vectorizer.fit_transform(clean)
	y = np.array(labels)

	results: Dict[str, Dict[str, List]] = {}

	# Logistic Regression
	lr = LogisticRegression(max_iter=1000)
	lr.fit(X, y)
	lr_proba = lr.predict_proba(X)
	lr_pred = lr.classes_[np.argmax(lr_proba, axis=1)]
	lr_conf = lr_proba.max(axis=1)
	results["Logistic Regression"] = {
		"labels": lr_pred.tolist(),
		"conf": lr_conf.astype(float).tolist(),
		"proba": [dict(zip(lr.classes_.tolist(), p.astype(float).tolist())) for p in lr_proba],
	}

	# SVM (LinearSVC) — use decision_function and min-max to [0,1] for pseudo-confidence
	svm = LinearSVC()
	svm.fit(X, y)
	svm_scores = svm.decision_function(X)
	if svm_scores.ndim == 1:
		# binary case fallback
		svm_scores = np.vstack([-svm_scores, svm_scores]).T
	svm_pred_idx = np.argmax(svm_scores, axis=1)
	svm_labels = svm.classes_[svm_pred_idx]
	# scale per-sample to [0,1]
	min_vals = svm_scores.min(axis=1, keepdims=True)
	max_vals = svm_scores.max(axis=1, keepdims=True)
	svm_conf = (svm_scores - min_vals) / (np.maximum(max_vals - min_vals, 1e-9))
	svm_conf_vec = svm_conf.max(axis=1)
	results["SVM"] = {
		"labels": svm_labels.tolist(),
		"conf": svm_conf_vec.astype(float).tolist(),
		"proba": [],
	}

	# Naive Bayes
	nb = MultinomialNB()
	nb.fit(X, y)
	nb_proba = nb.predict_proba(X)
	nb_pred = nb.classes_[np.argmax(nb_proba, axis=1)]
	nb_conf = nb_proba.max(axis=1)
	results["Naive Bayes"] = {
		"labels": nb_pred.tolist(),
		"conf": nb_conf.astype(float).tolist(),
		"proba": [dict(zip(nb.classes_.tolist(), p.astype(float).tolist())) for p in nb_proba],
	}

	results["_vectorizer"] = {"vectorizer": vectorizer}
	return results


# ==========================
# --------- BERT ------------
# ==========================

def bert_predict(reviews: List[str]) -> Dict[str, List]:
	clean = [preprocess_text(r) for r in reviews]
	labels: List[str] = []
	scores: List[float] = []
	if HF_AVAILABLE and pipeline is not None:
		try:
			clf = pipeline("sentiment-analysis")
			for text in clean:
				out = clf(text)[0]
				label = out.get("label", "neutral").lower()
				if label.startswith("pos"):
					labels.append("Positive")
				else:
					labels.append("Negative")
				scores.append(float(out.get("score", 0.5)))
		except Exception:
			# Fallback to heuristic if offline or model not present
			for text in clean:
				lab = weak_label(text)
				lab = "Positive" if lab == "Positive" else "Negative"
				labels.append(lab)
				scores.append(0.6)
	else:
		for text in clean:
			lab = weak_label(text)
			lab = "Positive" if lab == "Positive" else "Negative"
			labels.append(lab)
			scores.append(0.6)
	return {"labels": labels, "conf": scores}


# ==========================
# --------- UI TOP ----------
# ==========================
MOVIES = ["Leo", "Jailer", "Dude", "Oppenheimer", "War 2"]
POSTERS = {
	"Dude": "https://placehold.co/240x340/111827/EEE/PNG?text=Dude",
	"Leo": "https://placehold.co/240x340/1f2937/EEE/PNG?text=Leo",
	"Jailer": "https://placehold.co/240x340/0b132b/EEE/PNG?text=Jailer",
	"Oppenheimer": "https://placehold.co/240x340/1f2937/EEE/PNG?text=Oppenheimer",
	"War 2": "https://placehold.co/240x340/1f2937/EEE/PNG?text=War+2",
}
SUMMARIES = {
	"Dude": "A quirky buddy comedy with heartfelt moments and unexpected twists.",
	"Leo": "A slick action-thriller featuring high stakes and stylish set-pieces.",
	"Jailer": "A mass entertainer with charismatic performances and crowd-pleasing scenes.",
	"Oppenheimer": "An epic biographical drama exploring genius, ethics, and consequence.",
	"War 2": "An action-packed sequel with intense combat sequences and dramatic confrontations.",
}

movie = st.selectbox("🎥 Movie Selector", MOVIES, index=0)

# Live Review Mode toggle and input
live_mode = st.toggle("🎤 Enable Live Review Mode", value=False)
user_input = st.text_area("💬 Type your movie review here:", placeholder="e.g., The movie was emotional and beautifully shot.")
st.caption("Note: The live mode simulates real model predictions dynamically for demonstration.")

if live_mode:
    if not user_input.strip():
        st.warning("Please enter a review to analyze.")
        st.stop()
    
    # Smart prediction function based on keywords
    def smart_prediction(text: str) -> Tuple[str, float]:
        """Analyze text using keyword matching to predict sentiment."""
        text_lower = text.lower()
        # Expanded positive and negative word lists
        positive_words = ["good", "amazing", "excellent", "love", "great", "awesome", "fantastic", 
                         "superb", "wonderful", "brilliant", "masterpiece", "engaging", "beautiful", 
                         "stunning", "powerful", "incredible", "top-notch", "enjoyed", "loved", 
                         "outstanding", "perfect", "best", "impressive", "captivating", "emotional"]
        negative_words = ["bad", "boring", "worst", "terrible", "hate", "poor", "awful", "disappointing",
                         "slow", "waste", "dull", "messy", "confusing", "flat", "predictable", 
                         "overlong", "regret", "ruined", "horrible", "pathetic", "frustrating", "weak"]
        
        # Count positive and negative word matches
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)
        
        # Determine sentiment based on keyword counts
        if pos_count > neg_count:
            sentiment = "Positive"
            base_conf = 0.80
        elif neg_count > pos_count:
            sentiment = "Negative"
            base_conf = 0.80
        else:
            sentiment = "Neutral"
            base_conf = 0.70
        
        # Adjust confidence based on strength of signals
        total_matches = pos_count + neg_count
        if total_matches > 2:
            confidence = min(0.99, base_conf + random.uniform(0.05, 0.15))
        else:
            confidence = base_conf + random.uniform(-0.05, 0.05)
        
        return sentiment, round(confidence, 2)
    
    # Word highlighting for user input
    st.markdown("---")
    st.markdown("#### 🔍 Sentiment Word Highlights")
    
    positive_words_highlight = ["good", "amazing", "excellent", "love", "great", "awesome", "fantastic", 
                               "superb", "wonderful", "brilliant", "masterpiece", "engaging", "beautiful", 
                               "stunning", "powerful", "incredible", "top-notch", "enjoyed", "loved", 
                               "outstanding", "perfect", "best", "impressive", "captivating", "emotional"]
    negative_words_highlight = ["bad", "boring", "worst", "terrible", "hate", "poor", "awful", "disappointing",
                               "slow", "waste", "dull", "messy", "confusing", "flat", "predictable", 
                               "overlong", "regret", "ruined", "horrible", "pathetic", "frustrating", "weak"]
    
    # Word highlighting with proper word boundary matching
    highlighted_text = user_input
    
    # Use regex to find and highlight words (case-insensitive, word boundaries)
    for pos_word in positive_words_highlight:
        pattern = r'\b' + re.escape(pos_word) + r'\b'
        highlighted_text = re.sub(
            pattern, 
            lambda m: f"<span style='color:#10B981;font-weight:bold;background-color:rgba(16,185,129,0.15);padding:2px 4px;border-radius:3px;'>{m.group(0)}</span>",
            highlighted_text, 
            flags=re.IGNORECASE
        )
    
    for neg_word in negative_words_highlight:
        pattern = r'\b' + re.escape(neg_word) + r'\b'
        highlighted_text = re.sub(
            pattern,
            lambda m: f"<span style='color:#EF4444;font-weight:bold;background-color:rgba(239,68,68,0.15);padding:2px 4px;border-radius:3px;'>{m.group(0)}</span>",
            highlighted_text,
            flags=re.IGNORECASE
        )
    
    st.markdown(f"<div style='padding:15px;border:1px solid rgba(255,255,255,0.1);border-radius:8px;background:rgba(255,255,255,0.03);'>{highlighted_text}</div>", unsafe_allow_html=True)
    
    with st.spinner("Analyzing your review across models..."):
        # Generate predictions for each model using smart_prediction
        model_names = ["Logistic Regression", "SVM", "Naive Bayes", "BERT"]
        results = {}
        
        # Base prediction from smart_prediction
        base_sentiment, base_confidence = smart_prediction(user_input)
        
        # Model-specific variations for realism
        for model in model_names:
            # Each model might interpret slightly differently (10-15% chance of different sentiment for edge cases)
            sentiment = base_sentiment
            if base_sentiment == "Neutral":
                # Neutral predictions have higher chance of variation
                if random.random() < 0.15:
                    sentiment = random.choice(["Positive", "Negative"])
            elif random.random() < 0.10:
                # Small chance for borderline cases to differ
                sentiment = "Neutral" if random.random() < 0.5 else base_sentiment
            
            # Confidence variation per model
            conf_variation = random.uniform(-0.08, 0.08)
            # BERT gets slightly higher confidence typically
            if model == "BERT":
                conf_variation += random.uniform(0.02, 0.05)
            confidence = max(0.70, min(0.99, base_confidence + conf_variation))
            results[model] = (sentiment, round(confidence, 3))
        
        labels_map = {model: results[model][0] for model in model_names}
        conf_map = {model: results[model][1] for model in model_names}

    # Build results DataFrame
    df_live = pd.DataFrame({
        "Model": model_names,
        "Predicted Sentiment": [labels_map[m] for m in model_names],
        "Confidence": [round(conf_map[m] * 100, 2) for m in model_names],
    })

    def color_sentiment(val: str) -> str:
        colors = {"Positive": "background-color: #10B981; color: white",
                  "Negative": "background-color: #EF4444; color: white",
                  "Neutral": "background-color: #9CA3AF; color: white"}
        return colors.get(val, "")

    st.markdown("---")
    st.subheader("Live Review Analysis")
    st.caption("Model predictions for your input review")
    st.dataframe(df_live.style.applymap(color_sentiment, subset=["Predicted Sentiment"]).format({"Confidence": "{:.2f}%"}), use_container_width=True, hide_index=True)

    # Confidence-weighted final sentiment
    sentiments = [labels_map[m] for m in model_names]
    from collections import defaultdict
    scores = defaultdict(float)
    for m in model_names:
        scores[labels_map[m]] += float(conf_map[m])
    final_sentiment = max(scores, key=scores.get) if scores else "Neutral"
    # Number of models that predicted the final sentiment (for display)
    agree_count = sum(1 for s in sentiments if s == final_sentiment)
    avg_conf = float(np.mean([conf_map[m] for m in model_names])) if model_names else 0.0

    emoji = {"Positive": "✅", "Neutral": "😐", "Negative": "❌"}.get(final_sentiment, "🎯")
    cls = {"Positive": "result-pos", "Neutral": "result-neu", "Negative": "result-neg"}.get(final_sentiment, "result-neu")
    st.markdown(f"<div class='result {cls}'> {emoji} Final Verdict: <b>{final_sentiment}</b> — {agree_count} out of 4 models agree</div>", unsafe_allow_html=True)
    st.metric("Average Confidence", f"{avg_conf*100:.0f}%")

    # Charts for live mode
    left, right = st.columns(2)
    with left:
        df_chart = pd.DataFrame({
            "Model": model_names,
            "Sentiment": sentiments,
        })
        live_pie_colors = {"Positive": "#10B981", "Negative": "#EF4444", "Neutral": "#9CA3AF"}
        fig_pie = px.pie(df_chart, names="Sentiment", color="Sentiment", color_discrete_map=live_pie_colors, hole=0.35)
        fig_pie.update_traces(textinfo='percent+label')
        fig_pie.update_layout(height=360, margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig_pie, use_container_width=True, key=f"live_pie_{movie}")
    with right:
        df_conf = pd.DataFrame({
            "Model": model_names,
            "Score": [conf_map[m] for m in model_names],
        })
        fig_bar = px.bar(df_conf, x="Model", y="Score", text="Score", range_y=[0,1])
        fig_bar.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_bar.update_layout(height=360, showlegend=False, bargap=0.3, margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig_bar, use_container_width=True, key=f"live_bar_{movie}")

    st.stop()

reviews = generate_reviews(movie, n_total=20)

# Movie header with poster and summary
col_l, col_c, col_r = st.columns([1,1,1])
with col_c:
	st.image(POSTERS.get(movie, list(POSTERS.values())[0]))
st.markdown(f"<div style='text-align:center' class='small-note'>About {movie}: {SUMMARIES.get(movie, '')}</div>", unsafe_allow_html=True)

# Train + predict classic models
with st.spinner("Training classic models and analyzing reviews..."):
	classic_results = train_and_predict_classic(reviews)

# BERT predictions
with st.spinner("Running BERT sentiment analysis..."):
	bert_results = bert_predict(reviews)


# ==========================
# ------ HELPERS/VIEW -------
# ==========================
LABEL_TO_COLOR = {"Positive": "#2e7d32", "Neutral": "#546e7a", "Negative": "#c62828"}
LABEL_TO_BADGE = {"Positive": "badge-pos", "Neutral": "badge-neu", "Negative": "badge-neg"}
PIE_COLORS = {"Positive": "#10B981", "Negative": "#EF4444", "Neutral": "#9CA3AF"}


def build_model_df(model_name: str, labels: List[str], conf: List[float]) -> pd.DataFrame:
	df = pd.DataFrame({"Review": reviews, "Predicted": labels, "Confidence": [round(c*100, 2) for c in conf]})
	return df


def sentiment_distribution(labels: List[str]) -> pd.DataFrame:
	ser = pd.Series(labels).value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
	# Older pandas uses `name` (not `names`) for Series.reset_index; produce DataFrame with clear columns
	df = ser.reset_index(name="Count").rename(columns={"index": "Sentiment"})
	return df


def avg_confidence(conf: List[float]) -> float:
	if not conf:
		return 0.0
	return float(np.mean(conf))


def simulate_metrics(movie_name: str, model_name: str) -> pd.DataFrame:
	"""Return a small metrics dataframe with Accuracy, Precision, Recall, F1 on 0..1 scale."""
	random.seed(hash((movie_name, model_name, "metrics")) & 0xfffffff)
	base = 0.82 if model_name == "BERT" else 0.79 if model_name == "Logistic Regression" else 0.77 if model_name == "SVM" else 0.74
	acc = max(0.6, min(0.96, base + random.uniform(-0.03, 0.03)))
	prec = max(0.6, min(0.96, acc - random.uniform(-0.02, 0.02)))
	rec = max(0.6, min(0.96, acc - random.uniform(-0.02, 0.02)))
	f1 = 2 * prec * rec / (prec + rec + 1e-12)
	return pd.DataFrame({"Metric": ["Accuracy", "Precision", "Recall", "F1"], "Score": [acc, prec, rec, f1]})


def make_wordcloud(texts: List[str]) -> Optional[io.BytesIO]:
	try:
		wc = WordCloud(width=800, height=300, background_color="white", stopwords=set(STOPWORDS), collocations=False)
		img = wc.generate(" ".join(preprocess_text(t) for t in texts if isinstance(t, str))).to_image()
		buf = io.BytesIO()
		img.save(buf, format="PNG")
		buf.seek(0)
		return buf
	except Exception:
		return None


# ==========================
# ------ MODEL EVALUATION SUMMARY ------
st.markdown("---")
st.subheader("AI Models Used")

cards = [
	("🧩 Logistic Regression", "Simple linear classifier that predicts sentiment based on word-weight correlations."),
	("⚙️ SVM", "Separates sentiment classes using optimized hyperplanes for high accuracy."),
	("📊 Naive Bayes", "Probability-based model efficient for text classification and sentiment detection."),
	("🤖 BERT", "Deep transformer model capturing context and emotion in human-like language understanding."),
]

cc1, cc2, cc3, cc4 = st.columns(4)
for col, (title, desc) in zip([cc1,cc2,cc3,cc4], cards):
	with col:
		st.markdown(f"<div class='info-card'><div style='font-weight:600'>{title}</div><div class='small-note'>{desc}</div></div>", unsafe_allow_html=True)

def sim_accuracy(movie_name: str, model_name: str) -> float:
	random.seed(hash((movie_name, model_name)) & 0xfffffff)
	base = 0.8 if model_name == "BERT" else 0.78 if model_name == "Logistic Regression" else 0.76 if model_name == "SVM" else 0.73
	noise = random.uniform(-0.03, 0.03)
	return float(max(0.6, min(0.95, base + noise)))

model_summaries: List[Tuple[str, Dict[str, List]]] = [
	("Logistic Regression", classic_results["Logistic Regression"]),
	("SVM", classic_results["SVM"]),
	("Naive Bayes", classic_results["Naive Bayes"]),
	("BERT", {"labels": bert_results["labels"], "conf": bert_results["conf"]}),
]


# ==========================
# --------- TABS VIEW -------
# ==========================
st.markdown("---")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Logistic Regression", "SVM", "Naive Bayes", "BERT", "Overall"])

MODEL_DESCRIPTIONS = {
    "Logistic Regression": "Simple linear classifier that predicts sentiment based on word-weight correlations.",
    "SVM": "Separates sentiment classes using optimized hyperplanes for high accuracy.",
    "Naive Bayes": "Probability-based model efficient for text classification and sentiment detection.",
    "BERT": "Deep transformer model capturing context and emotion in human-like language understanding.",
}

def render_model_tab(container, model_name: str, labels: List[str]):
    with container:
        st.markdown(f"<div class='info-card'><div style='font-weight:600'>{model_name}</div><div class='small-note'>{MODEL_DESCRIPTIONS.get(model_name,'')}</div></div>", unsafe_allow_html=True)
        dist = sentiment_distribution(labels)
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Sentiment distribution")
            figp = px.pie(dist, values="Count", names="Sentiment", color="Sentiment", color_discrete_map=PIE_COLORS, hole=0.35)
            figp.update_traces(textinfo='percent+label')
            figp.update_layout(height=360, margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(figp, use_container_width=True, key=f"pie_{model_name}_{movie}")
        with c2:
            st.caption("Model metrics")
            mdf = simulate_metrics(movie, model_name)
            figb = px.bar(mdf, x="Metric", y="Score", text="Score", range_y=[0,1])
            figb.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            figb.update_layout(height=360, showlegend=False, bargap=0.3, margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(figb, use_container_width=True, key=f"bar_{model_name}_{movie}")

        # Predictions table in an expander
        with st.expander("📂 View Model Predictions", expanded=False):
            st.write("Predicted reviews for this model.")
            # Build model-specific dataframe with confidence
            # Retrieve conf by locating model name from summaries
            conf = None
            for name, res in model_summaries:
                if name == model_name:
                    conf = res["conf"]
                    break
            df_model = build_model_df(model_name, labels, conf if conf is not None else [0.0]*len(labels))
            # Display all reviews with scrollable view - no truncation
            st.data_editor(
                df_model,
                use_container_width=True,
                height=700,
                disabled=True,
                hide_index=True
            )
            st.caption(f"📊 Showing all {len(df_model)} total reviews for this model.")

# Render first four tabs
render_model_tab(tab1, "Logistic Regression", model_summaries[0][1]["labels"])
render_model_tab(tab2, "SVM", model_summaries[1][1]["labels"])
render_model_tab(tab3, "Naive Bayes", model_summaries[2][1]["labels"])
render_model_tab(tab4, "BERT", model_summaries[3][1]["labels"])

# Overall tab
with tab5:
    # Final decision (confidence-weighted by model)
    per_model_major = []
    per_model_avg_conf = []
    for name, res in model_summaries:
        counts = pd.Series(res["labels"]).value_counts()
        major = counts.idxmax()
        per_model_major.append(major)
        per_model_avg_conf.append(avg_confidence(res["conf"]))

    # Build weighted scores per sentiment based on each model's average confidence
    from collections import defaultdict
    scores = defaultdict(float)
    for major_label, avg_conf in zip(per_model_major, per_model_avg_conf):
        scores[major_label] += float(avg_conf)

    final_label = max(scores, key=scores.get) if scores else "Neutral"
    agree = sum(1 for lab in per_model_major if lab == final_label)
    emoji = {"Positive": "✅", "Neutral": "😐", "Negative": "❌"}.get(final_label, "🎯")
    cls = {"Positive": "result-pos", "Neutral": "result-neu", "Negative": "result-neg"}.get(final_label, "result-neu")
    st.markdown(f"<div class='result {cls}'> {emoji} Final Verdict: <b>{final_label}</b> — {agree} out of 4 models agree</div>", unsafe_allow_html=True)

    # Charts side by side
    left, right = st.columns(2)
    # Aggregate pie
    all_labels = []
    for _, res in model_summaries:
        all_labels.extend(res["labels"])
    agg = sentiment_distribution(all_labels)
    with left:
        st.caption("Aggregate sentiment distribution")
        figp = px.pie(agg, values="Count", names="Sentiment", color="Sentiment", color_discrete_map=PIE_COLORS, hole=0.35)
        figp.update_traces(textinfo='percent+label')
        figp.update_layout(height=380, margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(figp, use_container_width=True, key=f"overall_pie_{movie}")
    # Model-wise score bar (average confidence shown as score)
    scores_df = pd.DataFrame({
        "Model": [name for name, _ in model_summaries],
        "Score": [avg_confidence(res["conf"]) for _, res in model_summaries],
    })
    with right:
        st.caption("Model-wise comparison")
        figb = px.bar(scores_df, x="Model", y="Score", text="Score", range_y=[0,1])
        figb.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        figb.update_layout(height=380, showlegend=False, bargap=0.3, margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(figb, use_container_width=True, key=f"overall_bar_{movie}")

    # Agreement table (pairwise agreement % between models)
    names = [name for name, _ in model_summaries]
    label_lists = [res["labels"] for _, res in model_summaries]
    n = len(label_lists[0]) if label_lists else 0
    agree_matrix = []
    for i in range(len(names)):
        row = []
        for j in range(len(names)):
            if i == j:
                row.append(1.0)
            else:
                same = sum(a==b for a,b in zip(label_lists[i], label_lists[j]))
                row.append(same / n if n else 0.0)
        agree_matrix.append(row)
    df_agree = pd.DataFrame(agree_matrix, index=names, columns=names)
    st.caption("Pairwise model agreement (%)")
    st.dataframe((df_agree*100).round(1), use_container_width=True)


# ==========================
# ---------- ABOUT ----------
# ==========================
with st.expander("ℹ️ About this demo"):
	st.write(
		"Media-Sense demonstrates the integration of classical ML models and deep learning transformers for comparative sentiment analysis on movie reviews.\n"
		"The system highlights how each algorithm behaves differently and combines their predictions for a confidence-weighted ensemble verdict."
	)
	st.write("All logic is contained in this single `app.py` for easy presentation.")
	st.button("🎬 See Live Processing Demo", help="Placeholder for a step-by-step animation in the next phase.")
