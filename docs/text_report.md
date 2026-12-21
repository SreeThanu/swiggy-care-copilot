# Text report (Part C)

Written by `python -m src.part_c_reports` from the output of `python -m src.text`.

## 1. Text cleaning

`clean_text(s)` in `src/text.py`, in this order: lowercase; remove order references (`order #ORD000123`, removed first so the hashtag and digit rules cannot split them), web addresses, user mentions and hashtags with regular expressions; remove punctuation and digits; split into word tokens. `preprocess(s)` then removes scikit-learn's built-in English stop words and applies **Porter stemming** (NLTK).

Five tickets before and after cleaning (tokens joined by spaces):

| ticket | original ticket | clean_text | preprocess |
| --- | --- | --- | --- |
| T0545 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |
| T0161 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| T0439 | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent | card charg app say payment pend urgent |
| T0261 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| T0033 | order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks | order delay hour updat thank |

### Stemming versus lemmatization

Three words from this corpus where the two techniques give different results (lemmatization is NLTK's `WordNetLemmatizer` with its default part of speech, as it would be used without a tagger):

- **cancelled**: Porter stem `cancel`, WordNet lemma `cancelled`; stemming also maps `cancellation` to `cancel`, so all forms count as one feature, while the lemmatizer keeps them apart.
- **arrived**: Porter stem `arriv`, WordNet lemma `arrived`; stemming also maps `arrive`, `arrives` to `arriv`, so all forms count as one feature, while the lemmatizer keeps them apart.
- **taste**: Porter stem `tast`, WordNet lemma `taste`; stemming also maps `tasted` to `tast`, so all forms count as one feature, while the lemmatizer keeps them apart.

**Chosen: stemming.** Routing only needs to know which complaint a ticket is about, not to produce readable words. Stemming folds the inflections of a complaint word (cancellation, cancelled; arrive, arrived, arrives; taste, tasted) into one feature, so a classifier sees more examples of each signal, while the lemmatizer without a part-of-speech tagger leaves forms such as `cancelled`, `arrived`, `taste` unchanged. Stemming is also deterministic, fast and needs no data download.

The ten most frequent corpus words on which the two techniques disagree:

| word | occurrences | Porter stem (chosen) | WordNet lemma | corpus words with the same stem |
| --- | --- | --- | --- | --- |
| received | 86 | receiv | received | received |
| solution | 83 | solut | solution | solution |
| delivery | 83 | deliveri | delivery | delivery |
| kindly | 78 | kindli | kindly | kindly |
| resolve | 78 | resolv | resolve | resolve |
| thanks | 76 | thank | thanks | thanks |
| waiting | 72 | wait | waiting | waiting |
| disappointed | 71 | disappoint | disappointed | disappointed |
| minutes | 69 | minut | minute | minutes |
| promised | 54 | promis | promised | promised |

## 2. Bag of Words and TF-IDF

Both matrices are built over the 900 preprocessed tickets (the `preprocess` tokens).

Vocabulary size: **170** distinct terms.

| matrix | rows (tickets) | columns (vocabulary) | zero cells % |
| --- | --- | --- | --- |
| Bag of Words (CountVectorizer) | 900 | 170 | 96.13 |
| TF-IDF (TfidfVectorizer) | 900 | 170 | 96.13 |

Each ticket uses only a handful of the vocabulary's terms, so almost every cell is zero; both matrices have the same zero cells because TF-IDF only re-weights the non-zero counts.

### tfidf_manual, step by step

`tfidf_manual(corpus, doc_index, term)` in `src/text.py`: term frequency = (count of the term in the document) / (total terms in the document); inverse document frequency = ln(total documents / documents containing the term) with the natural log; result = tf x idf.

Ticket **T0545** (corpus index 0): "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Preprocessed tokens (5): `promis refund come account disappoint`

1. count of `refund` in the ticket = 1
2. total terms in the ticket = 5
3. tf = 1 / 5 = 0.200000
4. total documents = 900; documents containing `refund` = 129
5. idf = ln(900 / 129) = ln(6.976744) = 1.942582
6. tf-idf = 0.200000 x 1.942582 = **0.388516**

The five highest-scoring terms of T0545 under `tfidf_manual`:

| term | tfidf_manual |
| --- | --- |
| come | 0.716704 |
| promis | 0.562682 |
| account | 0.522548 |
| disappoint | 0.507943 |
| refund | 0.388516 |

`refund` scores lowest of the five because it is the most common of them across the corpus (lowest idf); every term appears once in this ticket, so tf is the same for all. scikit-learn's `TfidfVectorizer` gives different values because it smooths the idf (ln((1 + N) / (1 + df)) + 1) and scales each row to unit length; the formula above is the brief's.

## 3. Class balance

| category | tickets | share % |
| --- | --- | --- |
| app_or_account | 150 | 16.67 |
| food_quality | 150 | 16.67 |
| late_delivery | 150 | 16.67 |
| payment_failure | 150 | 16.67 |
| refund_status | 150 | 16.67 |
| wrong_or_missing_item | 150 | 16.67 |

Total: 900 tickets in 6 categories. The classes are exactly balanced, so accuracy and macro-F1 are not distorted by a majority class and no re-weighting is needed.
