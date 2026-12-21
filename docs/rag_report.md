# RAG report (Part D)

Written by `python -m src.part_d_reports` from the output of `python -m src.rag`.

## 1. Chunking

Two chunkers in `src/rag.py`:

- `section_chunks`: one chunk per policy section, split at each `## Pxx - Title` heading, keeping the policy ID, title and the section's original text.
- `fixed_chunks`: the whole handbook (2,976 characters, including the `# Care Policy Handbook` title) cut every 200 characters, ignoring words, sentences and sections.

| chunker | chunks |
| --- | --- |
| section chunker | 12 |
| fixed-size chunker | 15 |

| section chunk | title | characters |
| --- | --- | --- |
| P01 | Late Delivery Compensation | 303 |
| P02 | Refund Timelines | 276 |
| P03 | Missing or Wrong Items | 226 |
| P04 | Food Quality Complaints | 258 |
| P05 | Failed Payments with Amount Deducted | 266 |
| P06 | Cash on Delivery Rules | 205 |
| P07 | Order Cancellation | 260 |
| P08 | Promo Codes and Discounts | 205 |
| P09 | Account and Mobile Number Changes | 274 |
| P10 | App Problems | 221 |
| P11 | Gold Membership Benefits | 206 |
| P12 | Escalation | 229 |

| fixed chunk | start | end | policies overlapped |
| --- | --- | --- | --- |
| F00 | 0 | 200 | P01 |
| F01 | 200 | 400 | P01, P02 |
| F02 | 400 | 600 | P02 |
| F03 | 600 | 800 | P02, P03 |
| F04 | 800 | 1,000 | P03, P04 |
| F05 | 1,000 | 1,200 | P04, P05 |
| F06 | 1,200 | 1,400 | P05, P06 |
| F07 | 1,400 | 1,600 | P06, P07 |
| F08 | 1,600 | 1,800 | P07 |
| F09 | 1,800 | 2,000 | P07, P08 |
| F10 | 2,000 | 2,200 | P08, P09 |
| F11 | 2,200 | 2,400 | P09, P10 |
| F12 | 2,400 | 2,600 | P10, P11 |
| F13 | 2,600 | 2,800 | P11, P12 |
| F14 | 2,800 | 2,976 | P12 |

### Three fixed-size chunks that cut words and sentences

Newlines are shown as ⏎.

**F02** (characters 400-600, overlaps P02):

> ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl

- It **begins mid-word** with "ent", the end of "payment". The start of that sentence, "Approved refunds go back to the original paym", is in the previous chunk, so this chunk opens on a word fragment and a sentence with no subject.
- It **ends mid-word** with "pl", the start of "placed"; the rest of that sentence, "aced.", is in the next chunk, so the chunk's last sentence is unfinished.
- **What that does to meaning:** read alone, the chunk's first sentence says "ent method." without its opening "Approved refunds go back to the original paym", and its last sentence "Refund timelines start when the refund is approved, not when the order was pl" never reaches "aced.". A rule quoted from it is missing its subject, condition or outcome, and the missing half is not in the context to correct it.

**F05** (characters 1000-1200, overlaps P04, P05):

> und of up to 100 percent of the affected item value and the restaurant is flagged for review. ⏎ ## P05 - Failed Payments with Amount Deducted ⏎ If money is deducted but the order is not confirmed, the am

- It **begins mid-word** with "und", the end of "refund". The start of that sentence, "Verified complaints receive a ref", is in the previous chunk, so this chunk opens on a word fragment and a sentence with no subject.
- It **ends mid-word** with "am", the start of "amount"; the rest of that sentence, "ount is reversed automatically within 48 hours.", is in the next chunk, so the chunk's last sentence is unfinished.
- It also spans two policies (the end of P04 and the start of P05), so its one vector mixes two unrelated topics.
- **What that does to meaning:** read alone, the chunk's first sentence says "und of up to 100 percent of the affected item value and the restaurant is flagged for review." without its opening "Verified complaints receive a ref", and its last sentence "If money is deducted but the order is not confirmed, the am" never reaches "ount is reversed automatically within 48 hours.". A rule quoted from it is missing its subject, condition or outcome, and the missing half is not in the context to correct it.

**F09** (characters 1800-2000, overlaps P07, P08):

> ked up it cannot be cancelled. ⏎ ## P08 - Promo Codes and Discounts ⏎ Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not co

- It **begins mid-word** with "ked", the end of "picked". The start of that sentence, "Once the order is pic", is in the previous chunk, so this chunk opens on a word fragment and a sentence with no subject.
- It **ends mid-word** with "co", the start of "combinable"; the rest of that sentence, "mbinable with wallet cashback offers.", is in the next chunk, so the chunk's last sentence is unfinished.
- It also spans two policies (the end of P07 and the start of P08), so its one vector mixes two unrelated topics.
- **What that does to meaning:** read alone, the chunk's first sentence says "ked up it cannot be cancelled." without its opening "Once the order is pic", and its last sentence "Discounts are not co" never reaches "mbinable with wallet cashback offers.". A rule quoted from it is missing its subject, condition or outcome, and the missing half is not in the context to correct it.

## 2. Embeddings and cosine similarity

Both chunk sets are embedded with `all-MiniLM-L6-v2` through `src/embeddings.py` (the same CPU setup as Part C); the code asserts 384 columns: section chunks [12, 384], fixed-size chunks [15, 384].

`cosine_sim(a, b)` in `src/rag.py` computes a . b / (|a| |b|) from `np.dot` and the square roots of each vector's dot product with itself. It was checked against `sklearn.metrics.pairwise.cosine_similarity` on every (section chunk, fixed chunk) pair: **180 pairs, largest absolute difference 9.78e-08**, within the required 1e-6. The tiny difference is floating-point rounding: `cosine_sim` works in float64 while scikit-learn keeps the embeddings' float32.

## 3. Store and retrieve

The section-chunk store is `data/processed/policy_store_sections.jsonl` (12 entries), a plain JSON Lines file: one line per chunk with the fields `chunk_id`, `policy_id`, `title`, `start`, `end`, `text`, `vector` (the chunk ID, the original section text and its 384-number vector, plus metadata). The fixed-size chunks are stored the same way in `data/processed/policy_store_fixed.jsonl`. No vector database is used; the code checks that the vectors read back from the file equal the ones written.

`retrieve(query, k=3, store=...)` embeds the query with the same MiniLM model, scores every stored chunk with `cosine_sim` and returns the top k chunk IDs, texts and scores in descending order. Example, `retrieve("How long does a UPI refund take?")`:

| rank / chunk | score |
| --- | --- |
| P02 | 0.7169 |
| P12 | 0.4277 |
| P01 | 0.4076 |
