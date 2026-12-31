<h1 align="center">ReviewLab</h1>

<p align="center">
  <strong>From individual reviews to a clearer picture of customer feedback.</strong>
</p>

<p align="center">
  Analyze sentiment &nbsp;·&nbsp; Compare an edit &nbsp;·&nbsp; Explore feedback by product
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-16313A?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-0F766E?style=flat-square&amp;logo=streamlit&amp;logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/scikit--learn-16313A?style=flat-square&amp;logo=scikitlearn&amp;logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/SQLite-0F766E?style=flat-square&amp;logo=sqlite&amp;logoColor=white" alt="SQLite">
</p>

<p align="center">
  <a href="#start-locally">Run the app</a> &nbsp;·&nbsp;
  <a href="#what-you-can-explore">Explore the features</a> &nbsp;·&nbsp;
  <a href="#measured-results">See the results</a> &nbsp;·&nbsp;
  <a href="#inside-the-model">Read the method</a>
</p>

---

A customer may love a pair of headphones for its sound and dislike it for its battery. Across hundreds of reviews, this kind of feedback becomes harder to follow.

**ReviewLab brings those reviews into one workspace.** It predicts positive or negative sentiment, compares changes in wording, and organizes saved feedback by product. Companies can use the counts and common words to investigate what customers appreciate and which complaints deserve a closer look.

The app runs locally. Its model is trained from labeled text using TF-IDF and logistic regression, and saved reviews are stored in SQLite.

## What you can explore

| Start with… | Explore… |
|---|---|
| **One review** | Its predicted sentiment, estimated probabilities, and contributing words |
| **A change in wording** | The original and edited predictions, plus the change in positive probability |
| **A product** | Positive and negative counts, positive share, and common words in each category |
| **A CSV collection** | Batch predictions, searchable review history, and downloadable results |

**A preview is not a saved review.** Dashboard totals change when you save or import reviews. Updating a saved review replaces its existing version, so it is counted once. Duplicate reviews for the same product are skipped.

## Start locally

Clone the repository and enter the project folder:

```bash
git clone https://github.com/Sofiene-Bembli/ReviewLab.git
cd ReviewLab
```

Create a Conda environment, install the dependencies, and start the app:

```bash
conda create -n reviewlab python=3.12
conda activate reviewlab
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Already using the `reviewlab` environment? Skip the creation command and activate it. The included model was trained with Python 3.12.16; dependencies are pinned in [requirements.txt](requirements.txt).

Open **[http://127.0.0.1:8501](http://127.0.0.1:8501)**. Keep the terminal running, and press **Ctrl+C** there when you finish.

**The trained model is included.** Launching the dashboard does not require retraining or downloading the training datasets. Predictions use the local pipeline, without an external prediction API.

### A first walkthrough

1. In **Review studio**, enter a product and a review, then select **Analyze review**.
2. Change the text under **Edit your review** and select **Compare changes**.
3. Save your chosen version. If the original is already saved, **Update saved review** replaces it.
4. Open **Product dashboard** to explore the saved feedback, filter products, and export results.

For a ready-made example, select **Sample workspace → Load sample reviews** in the sidebar. It contains **24 fictional reviews across three products**. Sample reviews can be excluded or removed separately and are separate from model evaluation.

### Bring your own reviews

Open **Import reviews** in the sidebar and upload a UTF-8 CSV with these columns:

```csv
product,review
Wireless headphones,"Clear sound and comfortable ear pads."
Wireless headphones,"The battery does not last long enough."
Coffee maker,"Easy to clean and makes great coffee."
```

Imports support up to **5,000 rows**, product names up to **100 characters**, and reviews up to **2,000 characters**. Blank product names become `General`. Invalid rows and text without recognized model features are skipped; duplicate product-review pairs are skipped when saved.

Use the sidebar's CSV template or start with [data/sample_reviews.csv](data/sample_reviews.csv).

## Measured results

The included model was evaluated on **596 held-out UCI review sentences**, with 298 examples of each sentiment.

| **Test accuracy** | **Macro F1** | **Correct predictions** |
|:---:|:---:|:---:|
| **87.1%** | **0.871** | **519 / 596** |

The majority-class baseline achieves **50.0% accuracy** on the same test set. Macro F1 gives the negative and positive classes equal importance by averaging their F1 scores.

<p align="center">
  <img src="reports/confusion_matrix.png" alt="Confusion matrix showing 253 correct negative and 266 correct positive predictions on the UCI test set" width="520">
</p>

<details>
<summary><strong>Explore results by source and inspect the errors</strong></summary>

| Source | Test examples | Accuracy |
|---|---:|---:|
| Amazon | 182 | 85.2% |
| IMDb | 192 | 86.5% |
| Yelp | 222 | 89.2% |

- [Metrics and environment information](reports/metrics.json)
- [Individual test predictions](reports/test_predictions.csv)
- [Misclassified examples](reports/errors.csv)
- [Validation comparison](reports/validation_comparison.csv)

</details>

## Inside the model

| Step | What happens | Example or purpose |
|---|---|---|
| **01 · Prepare** | Lowercase text, normalize spacing, expand negative contractions, and mark negated words | `not good` becomes `not good_neg` |
| **02 · Represent** | Convert words and word pairs into TF-IDF features | Describe the text numerically |
| **03 · Classify** | Logistic regression combines learned feature weights | Predict positive or negative sentiment |

The vectorizer and classifier are saved together as one scikit-learn pipeline. The interface's word contributions are calculated as **TF-IDF value × classifier weight**. They show how features push the score toward either class; they are not percentages.

Common-word charts answer a different question: **which words appear in reviews assigned to each sentiment?** Each word is counted once per review, common English stop words are removed, and adjacent negations such as `not good` are kept together.

<details>
<summary><strong>Open the experiment: data, splits, and model selection</strong></summary>

**UCI Sentiment Labelled Sentences** contains 3,000 English review sentences from Amazon, IMDb, and Yelp. Each source contributes 500 positive and 500 negative examples. Removing 21 repeated sentences leaves **2,979 examples**. Labels are `0 = negative` and `1 = positive`.

**SST-2**, the binary version of the Stanford Sentiment Treebank, adds labeled movie-review text for training and validation.

| Split | Data | Examples | Role |
|---|---|---:|---|
| Training | UCI training portion + cleaned SST-2 training data | 58,527 | Learn features and weights |
| Validation | SST-2 validation data | 872 | Choose the classifier setting |
| Test | Held-out 20% of cleaned UCI data | 596 | Evaluate the selected model |

The UCI split is stratified by sentiment label and uses seed `42`. Cleaning removes empty text, repeated training examples, and contradictory labels for matching text. Normalized text keys are used to remove overlaps between training and the reserved validation/test data.

TF-IDF is fitted on **training data only**. It uses word unigrams and bigrams, `min_df=2`, `sublinear_tf=True`, and `max_features=60000`.

Logistic regression uses `solver="liblinear"` and `max_iter=1000`. Model selection compares two settings on validation macro F1:

| C | Validation macro F1 |
|---:|---:|
| 1 | 0.807 |
| **10 · selected** | **0.825** |

The selected model is then evaluated on the UCI test set. SST-2 downloads use a fixed dataset revision and SHA-256 integrity checks, recorded in [reports/metrics.json](reports/metrics.json).

</details>

<details>
<summary><strong>Train the model again</strong></summary>

With the environment activated, run from the project folder:

```bash
python train.py
```

The UCI files are included in `data/raw/`. The first run downloads SST-2 training and validation files and needs internet access. Later runs reuse the cached files.

Training writes prepared splits to `data/prepared/`, replaces `models/sentiment.joblib`, and regenerates the files in `reports/`. Reload the app afterward to use the updated model. Saving or importing dashboard reviews does not retrain the classifier.

</details>

## Project map

<details>
<summary><strong>Find the code behind each part of the app</strong></summary>

| Path | Responsibility |
|---|---|
| `app.py` | Streamlit interface and application workflow |
| `train.py` | Training, validation, evaluation, and model export |
| `src/datasets.py` | Dataset loading, downloading, cleaning, and splitting |
| `src/text_processing.py` | Text normalization, negation marking, and matching keys |
| `src/sentiment.py` | Predictions and feature contributions |
| `src/analytics.py` | Product summaries, common-word counts, and CSV processing |
| `src/storage.py` | SQLite storage, duplicate checks, updates, and deletion |
| `assets/style.css` | Interface styling |
| `.streamlit/config.toml` | Theme and local server settings |
| `data/` | Datasets, sample reviews, source metadata, and generated local data |
| `models/` | Saved sentiment pipeline |
| `reports/` | Metrics, predictions, errors, and the confusion matrix |

</details>

Saved reviews live in `data/reviews.db` on the computer running the app. The database, prepared splits, and cached SST-2 files are excluded from Git. Dashboard totals describe saved predictions and are separate from training and test statistics.

## Where the model needs care

- **Language and context:** short English reviews are the intended input. Sarcasm, neutral text, and mixed opinions remain difficult; negation handling follows simple rules.
- **Probability estimates:** scores are not calibrated. The interface flags estimates below 60% as low confidence.
- **New products and domains:** the reported results come from one fixed UCI split. A company's own review data needs separate evaluation.
- **Interpreting common words:** frequent mentions are clues for closer reading, not proof of a particular product problem.

Next steps are to evaluate company-specific reviews, investigate a neutral category and probability calibration, and study recurring prediction errors.

## Sources and credits

- **UCI:** Kotzias, D. (2015). *Sentiment Labelled Sentences*. [Dataset and citation](https://doi.org/10.24432/C57604) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **SST-2:** Socher, R. et al. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank*. [Paper](https://aclanthology.org/D13-1170/) · [Dataset](https://huggingface.co/datasets/stanfordnlp/sst2).

Dataset source details are recorded in [data/sources.json](data/sources.json).

---

<p align="center">
  <strong>Sofiene Bembli</strong><br>
  Data Science and Artificial Intelligence · Hochschule Düsseldorf<br>
  A student project in interactive sentiment analysis
</p>