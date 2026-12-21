# Text report (Part C)

Written by `python -m src.part_c_reports` from the output of `python -m src.text`.

## 1. Text cleaning

`clean_text(s)` in `src/text.py`, in this order: lowercase; remove order references (`order #ORD000123`, removed first so the hashtag and digit rules cannot split them), web addresses, user mentions and hashtags with regular expressions; remove punctuation and digits; split into word tokens. `preprocess(s)` then removes scikit-learn's built-in English stop words and applies **Porter stemming** (NLTK).

Five tickets before and after cleaning (tokens joined by spaces). Web addresses in the original text are shown as ⟨web address⟩ so this report holds no links; `clean_text` removes them:

| ticket | original ticket | clean_text | preprocess |
| --- | --- | --- | --- |
| T0545 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |
| T0161 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| T0439 | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent | card charg app say payment pend urgent |
| T0261 | incomplete order delivered, the raita is absent ⟨web address⟩ | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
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

## 4. Classifier 1: TF-IDF + logistic regression

Tickets split 80/20 with `random_state=42`, stratified on `category`:

| category | train | test |
| --- | --- | --- |
| app_or_account | 120 | 30 |
| food_quality | 120 | 30 |
| late_delivery | 120 | 30 |
| payment_failure | 120 | 30 |
| refund_status | 120 | 30 |
| wrong_or_missing_item | 120 | 30 |
| total | 720 | 180 |

`Pipeline(TfidfVectorizer(analyzer=preprocess), LogisticRegression)`: the vectoriser is fitted on the training tickets only (170 terms). Saved to `models/ticket_tfidf_v1.pkl`; it takes raw ticket text.

| category | precision | recall | F1 | test tickets |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1 | 0.9677 | 30 |
| refund_status | 1 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |

**Macro-F1: 0.9500** (accuracy 0.9500).

Confusion matrix (rows are the true category, columns the predicted one; each row sums to that category's test count):

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item | row total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| true: app_or_account | 28 | 0 | 1 | 1 | 0 | 0 | 30 |
| true: food_quality | 1 | 28 | 0 | 0 | 0 | 1 | 30 |
| true: late_delivery | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| true: payment_failure | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| true: refund_status | 1 | 0 | 0 | 1 | 27 | 1 | 30 |
| true: wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 | 30 |

## 5. Classifier 2: sentence embeddings + PyTorch network

The lightly cleaned tickets (`clean_text` tokens joined back together, no stop-word removal or stemming, so the sentence model sees natural word order) are encoded with `all-MiniLM-L6-v2` on the CPU (`src/embeddings.py`, downloaded automatically from the public Hugging Face hub on first use). The code asserts that the embedding matrices have 384 columns: train [720, 384], test [180, 384]. Same split as classifier 1.

Training setup (`TicketMLP` and `train_mlp` in `src/text.py`):

- `nn.Linear(384, 128)` -> `nn.ReLU()` -> `nn.Dropout(0.3)` -> `nn.Linear(128, 6)`, returning raw logits.
- `nn.CrossEntropyLoss` applied to the raw logits and integer class indices.
- Optimiser: Adam with learning rate 0.001.
- 200 epochs, full batch (all 720 training tickets each step), with the five steps in order: `optimiser.zero_grad()`, forward pass, loss, `loss.backward()`, `optimiser.step()`.
- **Regularization: dropout (0.3)** after the hidden layer. With only 720 training tickets and 384 inputs, a 128-unit layer can memorise the training set; randomly switching off 30% of hidden units each step stops the network relying on a few units and pushes it towards features that generalise.
- Seeds fixed with `random.seed`, `numpy.random.seed` and `torch.manual_seed` (42), `torch.use_deterministic_algorithms(True)`, CPU only: reruns give identical weights.

Training loss, recorded every 10 epochs (and at epoch 1):

| epoch | training loss |
| --- | --- |
| 1 | 1.7929 |
| 10 | 1.6915 |
| 20 | 1.5239 |
| 30 | 1.3012 |
| 40 | 1.0489 |
| 50 | 0.7924 |
| 60 | 0.5848 |
| 70 | 0.4274 |
| 80 | 0.3352 |
| 90 | 0.2650 |
| 100 | 0.2187 |
| 110 | 0.1934 |
| 120 | 0.1670 |
| 130 | 0.1462 |
| 140 | 0.1369 |
| 150 | 0.1264 |
| 160 | 0.0963 |
| 170 | 0.0968 |
| 180 | 0.0876 |
| 190 | 0.0781 |
| 200 | 0.0750 |

Evaluation on the test set uses `network.eval()` (dropout off) inside `torch.no_grad()`, so no gradients are computed and no parameters change. Saved to `models/ticket_mlp_v1.pt`.

| category | precision | recall | F1 | test tickets |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9375 | 1 | 0.9677 | 30 |
| food_quality | 1 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1 | 0.9667 | 0.9831 | 30 |
| payment_failure | 1 | 1 | 1 | 30 |
| refund_status | 0.9655 | 0.9333 | 0.9492 | 30 |
| wrong_or_missing_item | 0.9677 | 1 | 0.9836 | 30 |

**Macro-F1: 0.9778** (accuracy 0.9778).

Confusion matrix (rows are the true category, columns the predicted one; each row sums to that category's test count):

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item | row total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| true: app_or_account | 30 | 0 | 0 | 0 | 0 | 0 | 30 |
| true: food_quality | 0 | 29 | 0 | 0 | 1 | 0 | 30 |
| true: late_delivery | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| true: payment_failure | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| true: refund_status | 1 | 0 | 0 | 0 | 28 | 1 | 30 |
| true: wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 | 30 |

**Overfitting.** The training loss falls from 1.7929 to 0.0750, rising slightly in only 1 of the 20 intervals between recorded points (dropout makes each step's loss a little noisy), so training converged steadily; training macro-F1 (0.9903) is only 0.0125 above test macro-F1 (0.9778). A gap that small means the network has not memorised the training tickets: what it learned carries over to unseen tickets almost unchanged.

## 6. Comparison, error analysis and routing choice

| test set (180 tickets) | TF-IDF + logistic regression | MiniLM embeddings + PyTorch network |
| --- | --- | --- |
| F1 app_or_account | 0.9180 | 0.9677 |
| F1 food_quality | 0.9655 | 0.9831 |
| F1 late_delivery | 0.9508 | 0.9831 |
| F1 payment_failure | 0.9677 | 1 |
| F1 refund_status | 0.9474 | 0.9492 |
| F1 wrong_or_missing_item | 0.9508 | 0.9836 |
| macro-F1 | 0.9500 | 0.9778 |
| wrong test tickets | 9 | 4 |

### Wrong predictions

Every distinct test ticket that either classifier got wrong (10 tickets), the better classifier's (MiniLM embeddings + PyTorch network, 4 errors) first, then the other's (TF-IDF + logistic regression, 9 errors). Causes are found by rule in `likely_cause` (`src/text.py`): a ticket with an "also" clause has its clause classified on its own, and the words named are the clause words with the largest TF-IDF logistic-regression weights for the wrongly predicted category.

| ticket | ticket text | true | TF-IDF predicted | network predicted | wrong by | likely cause |
| --- | --- | --- | --- | --- | --- | --- |
| T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | app_or_account | network, TF-IDF | second, distracting complaint: the "also" clause on its own is classified app_or_account (words blank, code, doe) and outweighed the main late_delivery complaint |
| T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | app_or_account | network, TF-IDF | second, distracting complaint: the "also" clause on its own is classified app_or_account (words app, cart, crash) and outweighed the main refund_status complaint |
| T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | wrong_or_missing_item | network, TF-IDF | second, distracting complaint: the "also" clause on its own is classified wrong_or_missing_item (words item, wrong, extra) and outweighed the main refund_status complaint |
| T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | food_quality | refund_status | network | second, distracting complaint: the "also" clause on its own is classified refund_status (words refund, come, promis) and outweighed the main food_quality complaint |
| T0177 | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | wrong_or_missing_item | TF-IDF | second, distracting complaint: the "also" clause on its own is classified late_delivery (words forev, partner, take) and outweighed the main wrong_or_missing_item complaint |
| T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | refund_status | TF-IDF | second, distracting complaint: the "also" clause on its own is classified payment_failure (words transact, balanc, declin) and outweighed the main refund_status complaint |
| T0685 | the masala dosa was spilled everywhere and the packing was leaking, also the item I paid for is missing in the delivery order #ORD001101 | food_quality | wrong_or_missing_item | food_quality | TF-IDF | second, distracting complaint: the "also" clause on its own is classified wrong_or_missing_item (words item, miss, paid) and outweighed the main food_quality complaint |
| T0744 | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART | food_quality | app_or_account | food_quality | TF-IDF | second, distracting complaint: the "also" clause on its own is classified app_or_account (words app, cart, crash) and outweighed the main food_quality complaint |
| T0756 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | app_or_account | TF-IDF | second, distracting complaint: the "also" clause on its own is classified payment_failure (words payment, did, gone) and outweighed the main app_or_account complaint |
| T0836 | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck | app_or_account | late_delivery | app_or_account | TF-IDF | second, distracting complaint: the "also" clause on its own is classified late_delivery (words forev, partner, take) and outweighed the main app_or_account complaint |

10 of the 10 errors are tickets whose second, distracting complaint was classified instead of the main one. The generator adds such a clause to about a quarter of tickets and the label is always the first complaint, but neither classifier is told which complaint comes first and matters, so when the second complaint has the more distinctive words it can win.

### Routing classifier: MiniLM embeddings + PyTorch network

**Chosen for routing in Parts E and F: MiniLM embeddings + PyTorch network**, because it has the higher test macro-F1 (0.9778 against 0.9500) and makes fewer errors (4 against 9), including fewer on tickets with a distracting second complaint (4 against 9). A plausible reason is that the sentence embedding represents the ticket as a whole, word order included, rather than adding up word weights, so the opening complaint is less easily outvoted. The cost is a 384-dimension embedding model at prediction time (slower and larger than the TF-IDF pipeline), which is acceptable for routing one ticket at a time.

**Limitation:** this choice was made on the test set, as the brief specifies, so the chosen classifier's test macro-F1 is a slightly optimistic estimate for new tickets.

`classify_ticket(text)` in `src/text.py` returns `(category, confidence)` from the chosen classifier (`ROUTING_CLASSIFIER = "embedding_mlp"`). Check: `classify_ticket("my order has not arrived and it is late")` returns `("late_delivery", 0.9837)`.
