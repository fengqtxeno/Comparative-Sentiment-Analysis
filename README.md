# Comparative Sentiment Analysis (VADER vs. Word2Vec vs. RoBERTa)

## Project Overview

This project comprises two Jupyter Notebooks that implement and compare different methodologies for sentiment analysis, likely on the "INFOMSOC" dataset. The goal is to evaluate the performance of three distinct approaches on the same task:

1.  **Lexicon-Based:** VADER (`Copy of VADER vs Word2Vec...`)
2.  **Classic ML with Static Embeddings:** Word2Vec + Classifier (`Copy of VADER vs Word2Vec...`)
3.  **Transformer-Based (Deep Learning):** RoBERTa (`Google translated EMOJI RoBERTa...`)

The notebooks are designed to compare these methods, with a special focus on handling text that includes emojis and has been translated from another language.

## Methodology: How Sentiment Was Analyzed

### Notebook 1: `Copy of VADER vs Word2Vec INFOMSOC 1.02.ipynb`

This notebook stages a direct comparison between a rule-based model (VADER) and a classic machine learning model (using Word2Vec).

  * **Method A: VADER (Lexicon-Based)**

    1.  **Setup:** The VADER `SentimentIntensityAnalyzer` is imported.
    2.  **Analysis:** The `polarity_scores` function is applied directly to the raw or semi-raw text. VADER is designed to interpret punctuation (e.g., "\!\!\!"), capitalization, and emojis as part of its sentiment calculation.
    3.  **Classification:** The resulting `compound` score is used to classify each message as positive, negative, or neutral.

  * **Method B: Word2Vec + ML Classifier (Classic ML)**

    1.  **Preprocessing:** Text is standardized: converted to lowercase, punctuation and stopwords are removed.
    2.  **Feature Engineering:**
          * A pre-trained `gensim` `Word2Vec` model is loaded.
          * A *document vector* is created for each message, typically by averaging the Word2Vec vectors of all words present in that message.
    3.  **Model Training:** A classic machine learning classifier (e.g., `LogisticRegression` or `SVC` from scikit-learn) is trained on the document vectors (X) and their corresponding sentiment labels (y).
    4.  **Evaluation:** The performance (Accuracy, F1-Score) of VADER is directly compared against the Word2Vec-based classifier on a hold-out test set.

### Notebook 2: `Google translated EMOJI RoBERTa INFOMSOC CUDA.ipynb`

This notebook implements a state-of-the-art deep learning approach using a Transformer model.

  * **Method C: RoBERTa (Deep Learning)**
    1.  **Data Ingestion:** Loads the "INFOMSOC" dataset.
    2.  **Key Preprocessing:**
          * **Translation:** The notebook's name indicates it operates on text that has been **pre-translated into English via Google Translate**.
          * **Emoji Handling:** Emojis are explicitly processed, likely by converting them to their text descriptions (e.g., "❤️" -\> ":heart:") or using an emoji-aware tokenizer.
          * **Tokenization:** A specific `RoBERTaTokenizer` (from the `transformers` library) is used to convert the text into token IDs, attention masks, and other inputs required by the model.
    3.  **Model Training (Fine-Tuning):**
          * A pre-trained RoBERTa model (e.g., `roberta-base` or an emoji-specific variant) is loaded.
          * The model is fine-tuned on the translated, emoji-rich dataset.
          * The `CUDA` in the filename confirms the script is designed to use an NVIDIA GPU for training acceleration.
    4.  **Evaluation:** The model's performance on a test set is calculated, likely for emoji prediction, which serves as a proxy for fine-grained emotional classification.

-----

## Experimental Variable Control

This project's primary goal is to compare *methodologies*. The variable control is designed to ensure this comparison is fair, even when the models have different data requirements.

1.  **Controlled Task & Dataset:**

      * All notebooks operate on the **same core "INFOMSOC" dataset**.
      * The **end-goal is identical**: to classify the sentiment or emotional content (proxied by emojis) of the text. This ensures all methods are being benchmarked on the same problem.

2.  **Controlled Methodological Pipelines:**

      * This experiment *intentionally* uses different preprocessing pipelines because each model requires a specific input format for optimal performance.
      * **VADER:** Is fed raw-ish text to leverage its rules for punctuation, capitalization, and emojis.
      * **Word2Vec+ML:** Is fed cleaned, tokenized, and lemmatized text, as this is the standard input for creating averaged document vectors.
      * **RoBERTa:** Is fed text processed by its own specific tokenizer, as required by all Transformer models.
      * The "control" here is not in using identical preprocessing, but in providing each *methodology* with its own optimal pipeline to ensure a fair comparison of the methods themselves.

3.  **Controlled Language Variable (in RoBERTa script):**

      * The `Google translated EMOJI RoBERTa...` script explicitly controls for language by using **only translated English text**.
      * This is a crucial methodological choice. It isolates the model's performance on a single language (English), removing multi-lingual ambiguity. This allows for a fair test of RoBERTa (which is often English-centric) but also differentiates its input data from the VADER/Word2Vec script, which may have been applied to the original, non-translated text.

-----

## How to Run the Project

1.  **Prerequisites:**

      * A Google Account with access to Google Colab and Google Drive.
      * The "INFOMSOC" dataset (`.csv` or `.txt`).
      * (For Notebook 2) A pre-trained `gensim` Word2Vec model file (like those created in the previous project).

2.  **Setup:**

      * Upload your dataset(s) and the pre-trained `.model` file to a folder in your Google Drive.
      * Open the `.ipynb` notebooks in Google Colab.
      * **Important:** Modify the file paths in the scripts to point to the correct locations in *your* Google Drive.

3.  **Install Dependencies:**

      * Run a `pip install` cell in the notebooks to install necessary packages.
      * **Notebook 1 (`VADER vs Word2Vec`) requires:**
        ```bash
        !pip install vaderSentiment gensim scikit-learn nltk
        ```
      * **Notebook 2 (`RoBERTa`) requires:**
        ```bash
        !pip install transformers torch
        # 'emoji' library might also be needed
        !pip install emoji
        ```

4.  **Set Runtime Environment (CRITICAL):**

      * For `Copy of VADER vs Word2Vec...`, a standard CPU runtime is sufficient.
      * For `Google translated EMOJI RoBERTa...`, you **must** use a GPU. In Colab, go to **Runtime \> Change runtime type \> T4 GPU**. The script will fail or run prohibitively slowly on a CPU.

5.  **Execution:**

      * Run all cells in the notebook.
      * The scripts will:
        1.  Request to mount your Google Drive.
        2.  Load, preprocess, and analyze the data.
        3.  The VADER/Word2Vec script will output comparison tables (e.g., Accuracy, F1-scores).
        4.  The RoBERTa script will fine-tune the model (showing training progress) and then output its final evaluation metrics.