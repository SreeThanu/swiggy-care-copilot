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
