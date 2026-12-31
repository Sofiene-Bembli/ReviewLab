from html import escape
from pathlib import Path

import streamlit as st

from src.analytics import common_words, export_reviews, prepare_import, product_summary, review_counts
from src.sentiment import MODEL_PATH, load_model, predict_review, word_contributions
from src.storage import delete_review, get_reviews, import_reviews, initialize, remove_samples, save_review
from src.text_processing import has_contrast


ROOT = Path(__file__).resolve().parent
GREEN = "#16856B"
RED = "#D06464"


@st.cache_resource
def cached_model(modified_at):
    return load_model()


def metrics(frame):
    counts = review_counts(frame)
    columns = st.columns(4)
    columns[0].metric("Reviews saved", counts["total"])
    columns[1].metric("Positive", counts["positive"])
    columns[2].metric("Negative", counts["negative"])
    columns[3].metric("Positive share", f"{counts['positive_rate']:.0%}")
    samples = int(frame["source"].eq("sample").sum())
    if samples:
        st.caption(f"Includes {samples} sample reviews. Counts use saved reviews only.")
    else:
        st.caption("Counts use saved reviews only. Previewing an edit does not add a review.")


def prediction_card(result, text):
    label = result["sentiment"]
    low = '<span class="low-confidence">Low confidence</span>' if result["confidence"] < 0.60 else ""
    st.markdown(
        f'<div class="prediction {label.lower()}">'
        f'<div class="prediction-line"><span class="sentiment-label">{label}</span>{low}'
        f'<span class="estimate">{result["confidence"]:.1%} model estimate</span></div>'
        f'<p class="review-quote">{escape(text)}</p>'
        f'<div class="probability-line">Positive {result["positive_probability"]:.1%}'
        f' · Negative {1 - result["positive_probability"]:.1%}</div></div>',
        unsafe_allow_html=True,
    )
    if has_contrast(text):
        st.caption("This review may contain mixed opinions. One overall label can miss part of the feedback.")


def save_workspace(analysis, version):
    text = analysis["text"] if version == "original" else analysis["edited_text"]
    prediction = analysis["prediction"] if version == "original" else analysis["edited_prediction"]
    outcome = save_review(
        analysis["product"], text, prediction, review_id=analysis["saved_id"]
    )
    if outcome["status"] == "missing":
        analysis["saved_id"] = None
        outcome = save_review(analysis["product"], text, prediction)
    if outcome["status"] == "duplicate":
        if analysis["saved_id"] is None:
            analysis["saved_id"] = outcome["id"]
            analysis["saved_text"] = text
        st.session_state["notice"] = "That review is already saved for this product. Totals were not increased."
    else:
        analysis["saved_id"] = outcome["id"]
        analysis["saved_text"] = text
        st.session_state["notice"] = "Review updated. Totals now reflect the edited version." if outcome["status"] == "updated" else "Review saved to your dashboard."
    st.rerun()


def studio(model, frame):
    previous = st.session_state.get("analysis")
    if "product_name" not in st.session_state:
        st.session_state["product_name"] = previous["product"] if previous else "General"
    if "review_text" not in st.session_state:
        st.session_state["review_text"] = previous["text"] if previous else ""
    st.markdown('<div class="eyebrow">REVIEW STUDIO</div>', unsafe_allow_html=True)
    st.title("Analyze customer feedback.")
    st.markdown('<p class="subtitle">See the sentiment, compare an edit, and save the review.</p>', unsafe_allow_html=True)
    metrics(frame)

    st.markdown('<div class="section-label">01 / ANALYZE A REVIEW</div>', unsafe_allow_html=True)
    with st.form("analyze_review", border=True):
        product = st.text_input("Product name", max_chars=100, key="product_name")
        text = st.text_area(
            "Your review", placeholder="The sound is clear and the headphones are comfortable.",
            height=130, max_chars=2000, key="review_text",
        )
        submitted = st.form_submit_button("Analyze review", type="primary")
    if submitted:
        try:
            prediction = predict_review(model, text)
            st.session_state["analysis"] = {
                "product": " ".join(product.split()) or "General", "text": text.strip(),
                "prediction": prediction, "edited_text": None, "edited_prediction": None,
                "saved_id": None, "saved_text": None,
            }
            st.session_state["edit_text"] = text.strip()
        except ValueError as error:
            st.warning(str(error))
            st.session_state.pop("analysis", None)

    analysis = st.session_state.get("analysis")
    if not analysis:
        st.markdown(
            '<div class="empty-preview"><span class="empty-number">02</span>'
            '<div><strong>Compare an edited version.</strong>'
            '<p>Analyze your review first. Then change its wording and compare the results.</p></div></div>',
            unsafe_allow_html=True,
        )
        return

    prediction_card(analysis["prediction"], analysis["text"])
    saved = analysis["saved_id"] is not None
    if st.button("Review saved" if saved else "Save review", disabled=saved, key="save_original"):
        save_workspace(analysis, "original")

    st.markdown('<div class="section-label">02 / TRY AN EDIT</div>', unsafe_allow_html=True)
    if "edit_text" not in st.session_state:
        st.session_state["edit_text"] = analysis["edited_text"] or analysis["text"]
    with st.form("edit_review", border=True):
        edited = st.text_area("Edit your review", key="edit_text", height=130, max_chars=2000)
        compared = st.form_submit_button("Compare changes", type="primary")
    if compared:
        try:
            analysis["edited_prediction"] = predict_review(model, edited)
            analysis["edited_text"] = edited.strip()
        except ValueError as error:
            analysis["edited_prediction"] = None
            analysis["edited_text"] = None
            st.warning(str(error))

    if analysis["edited_prediction"]:
        left, right = st.columns(2)
        with left:
            st.caption("ORIGINAL")
            prediction_card(analysis["prediction"], analysis["text"])
        with right:
            st.caption("EDITED")
            prediction_card(analysis["edited_prediction"], analysis["edited_text"])
        difference = (
            analysis["edited_prediction"]["positive_probability"]
            - analysis["prediction"]["positive_probability"]
        ) * 100
        direction = "more positive" if difference > 0 else "less positive" if difference < 0 else "unchanged"
        st.markdown(
            f'<div class="comparison-note"><strong>{difference:+.1f} percentage points</strong>'
            f'<span> in positive probability · {direction}</span></div>', unsafe_allow_html=True,
        )
        same = analysis["saved_text"] == analysis["edited_text"]
        label = "Edited review saved" if same else "Update saved review" if saved else "Save edited review"
        if st.button(label, disabled=same, key="save_edited"):
            save_workspace(analysis, "edited")
        st.caption("Saving an edit replaces this review's saved version, so it is counted once.")

    with st.expander("Words behind the prediction"):
        selected = analysis["edited_text"] if analysis["edited_prediction"] else analysis["text"]
        st.dataframe(word_contributions(model, selected), hide_index=True, width="stretch")
        st.caption("Signed contributions to the model's score, including words in a negated context. These values are not percentages.")


def word_chart(frame, sentiment):
    words = common_words(frame, sentiment)
    if words.empty:
        st.caption(f"Save {sentiment.lower()} reviews to see their common words.")
        return
    st.bar_chart(
        words.set_index("Word"), color=GREEN if sentiment == "Positive" else RED,
        horizontal=True, sort=True, height=300,
    )


def dashboard(frame):
    st.markdown('<div class="eyebrow">PRODUCT DASHBOARD</div>', unsafe_allow_html=True)
    st.title("Product review overview.")
    st.markdown('<p class="subtitle">Compare positive and negative feedback and find common words.</p>', unsafe_allow_html=True)
    products = sorted(frame["product"].unique())
    selected = st.selectbox(
        "Product", [None, *products],
        format_func=lambda value: "All products" if value is None else value,
        key="product_filter",
    )
    filtered = frame if selected is None else frame[frame["product"] == selected]
    metrics(filtered)
    if filtered.empty:
        st.info("Your dashboard is ready. Save a review in Review studio or import a CSV from the sidebar.")
        return

    st.markdown('<div class="section-label">SENTIMENT BY PRODUCT</div>', unsafe_allow_html=True)
    summary = product_summary(filtered)
    with st.container(border=True):
        st.bar_chart(
            summary.set_index("Product")[["Positive", "Negative"]],
            color=[GREEN, RED], horizontal=True, stack=True,
            height=min(420, max(180, len(summary) * 55)),
        )
        st.dataframe(
            summary, hide_index=True, width="stretch",
            column_config={"Positive rate": st.column_config.NumberColumn("Positive share", format="%.1f%%")},
        )

    st.markdown('<div class="section-label">COMMON WORDS</div>', unsafe_allow_html=True)
    st.caption("Each word is counted once per review. Adjacent negation is kept, for example 'not good'.")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("In positive reviews")
            word_chart(filtered, "Positive")
    with right:
        with st.container(border=True):
            st.subheader("In negative reviews")
            word_chart(filtered, "Negative")

    st.markdown('<div class="section-label">SAVED REVIEWS</div>', unsafe_allow_html=True)
    search, category = st.columns([2, 1])
    query = search.text_input("Search reviews", placeholder="Search a word or phrase")
    sentiment = category.selectbox("Sentiment", ["All sentiments", "Positive", "Negative"])
    history = filtered
    if query:
        history = history[history["review"].str.contains(query, case=False, regex=False)]
    if sentiment != "All sentiments":
        history = history[history["sentiment"] == sentiment]
    displayed = history[["id", "product", "review", "sentiment", "confidence", "source"]].copy()
    displayed["confidence"] = (displayed["confidence"] * 100).round(1)
    st.dataframe(
        displayed, hide_index=True, width="stretch", height=330,
        column_config={
            "id": st.column_config.NumberColumn("ID", width="small"),
            "product": "Product", "review": st.column_config.TextColumn("Review", width="large"),
            "sentiment": "Sentiment", "source": "Source",
            "confidence": st.column_config.NumberColumn("Model estimate", format="%.1f%%"),
        },
    )
    st.download_button("Export reviews", export_reviews(history), "reviewlab_reviews.csv", "text/csv")
    with st.expander("Manage saved reviews"):
        lookup = history.set_index("id")["review"].to_dict()
        review_id = st.selectbox(
            "Review to remove", [None, *lookup],
            format_func=lambda value: "Choose a review" if value is None else f"#{value} · {lookup[value][:90]}",
        )
        if st.button("Delete selected review", disabled=review_id is None):
            delete_review(review_id)
            st.session_state["notice"] = "Review removed from the dashboard."
            st.rerun()


st.set_page_config(page_title="ReviewLab", page_icon="◈", layout="wide")
st.markdown(f'<style>{(ROOT / "assets" / "style.css").read_text()}</style>', unsafe_allow_html=True)
initialize()
if not MODEL_PATH.exists():
    st.error("The model file is missing. Run python train.py in the project terminal.")
    st.stop()
try:
    model = cached_model(MODEL_PATH.stat().st_mtime_ns)
except Exception:
    st.error("The model could not be loaded. Install requirements.txt in your project environment and run python train.py again.")
    st.stop()

frame = get_reviews()
with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">RL</div><div><strong>ReviewLab</strong><span>Product review insights</span></div></div>', unsafe_allow_html=True)
    page = st.radio("Workspace", ["Review studio", "Product dashboard"], label_visibility="collapsed")
    st.divider()
    with st.expander("Import reviews"):
        st.caption("CSV columns: product, review. Up to 5,000 reviews per import.")
        upload = st.file_uploader("Choose a CSV", type=["csv"])
        st.download_button("Download CSV template", b"product,review\n", "reviewlab_template.csv", "text/csv")
        if st.button("Import CSV", disabled=upload is None):
            try:
                with st.spinner("Analyzing reviews..."):
                    records, invalid = prepare_import(upload.getvalue(), model)
                    added = import_reviews(records)
                st.session_state["notice"] = f"Imported {added} reviews. Skipped {len(records) - added} duplicates and {invalid} invalid reviews."
                st.rerun()
            except ValueError as error:
                st.error(str(error))
    with st.expander("Sample workspace"):
        st.caption("Try 24 sample reviews across three fictional products.")
        if st.button("Load sample reviews"):
            records, invalid = prepare_import((ROOT / "data" / "sample_reviews.csv").read_bytes(), model)
            added = import_reviews(records, source="sample")
            st.session_state["notice"] = f"Added {added} sample reviews."
            st.rerun()
        if frame["source"].eq("sample").any():
            if st.button("Remove sample reviews"):
                remove_samples()
                st.session_state["notice"] = "Sample reviews removed. Your other reviews were kept."
                st.rerun()
    include_samples = True
    if frame["source"].eq("sample").any():
        include_samples = st.checkbox("Include sample reviews", value=True)
    st.markdown('<div class="sidebar-note">ENGLISH REVIEWS<br>Saved locally on your computer</div>', unsafe_allow_html=True)

if not include_samples:
    frame = frame[frame["source"] != "sample"]
if "notice" in st.session_state:
    st.success(st.session_state.pop("notice"))
if page == "Review studio":
    studio(model, frame)
else:
    dashboard(frame)
st.markdown('<div class="footer-note">ReviewLab · Automatic sentiment estimates. Check low-confidence and mixed reviews.</div>', unsafe_allow_html=True)
