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

## 4. Retrieval evaluation

Twelve labelled in-scope questions. hit@1: the correct policy is the top result; hit@3: it is among the top three. A fixed-size chunk counts as correct when it overlaps the correct policy section's text. The keyword baseline (`keyword_retrieve`) scores each section chunk by how many of the question's distinct words it contains, after lowercasing and removing scikit-learn's English stop words; ties keep handbook order and a chunk with no matching word is not returned.

| method | hit@1 | hit@1 % | hit@3 | hit@3 % |
| --- | --- | --- | --- | --- |
| semantic, section chunks | 10/12 | 83.3 | 11/12 | 91.7 |
| semantic, fixed-size chunks | 10/12 | 83.3 | 11/12 | 91.7 |
| keyword baseline, section chunks | 5/12 | 41.7 | 6/12 | 50 |

Every question with the top-1 result of each method (cosine score for the semantic methods; matched words for the keyword baseline):

| # | question | correct | top-1: semantic, section chunks | top-1: semantic, fixed-size chunks | top-1: keyword baseline, section chunks |
| --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 0.446 (miss) | F04 (P03, P04) 0.410 (miss) | P04 (2 words: food, hour) (miss) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 0.534 (hit) | F02 (P02) 0.482 (hit) | P05 (1 word: money) (miss) |
| 3 | They forgot to include my raita | P03 | P03 0.308 (hit) | F03 (P02, P03) 0.274 (hit) | no chunk matched (miss) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 0.276 (hit) | F04 (P03, P04) 0.249 (hit) | P04 (1 word: cold) (hit) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 0.519 (hit) | F05 (P04, P05) 0.471 (hit) | P02 (2 words: order, upi) (miss) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 0.551 (hit) | F07 (P06, P07) 0.499 (hit) | P01 (1 word: order) (miss) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 0.409 (hit) | F08 (P07) 0.478 (hit) | P07 (3 words: charge, order, placing) (hit) |
| 8 | Can I use two coupons together? | P08 | P08 0.425 (hit) | F09 (P07, P08) 0.380 (hit) | no chunk matched (miss) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 0.491 (hit) | F10 (P08, P09) 0.365 (hit) | P09 (2 words: number, registered) (hit) |
| 10 | The app freezes whenever I open the cart | P10 | P10 0.531 (hit) | F12 (P10, P11) 0.411 (hit) | P10 (1 word: app) (hit) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 0.662 (hit) | F07 (P06, P07) 0.484 (miss) | P11 (4 words: delivery, gold, members, orders) (hit) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 0.332 (miss) | F14 (P12) 0.304 (hit) | P02 (1 word: days) (miss) |

### Where the keyword baseline fails and semantic retrieval succeeds

Semantic retrieval here is the section-chunk method. The vocabulary gap for each (question wording against policy wording; the code checks that the question-side words really are absent from the policy):

- **Q2** (P02): question says "money back in my bank account", policy says "refunds go back to the original payment method"; the keyword baseline matched only "money" and ranked P05 first.
- **Q3** (P03): question says "forgot to include", policy says "missing or incorrect item"; the keyword baseline matched no chunk at all.
- **Q5** (P05): question says "debited", policy says "deducted"; the keyword baseline matched only "order", "upi" and ranked P02 first.
- **Q6** (P06): question says "3000 rupee order", policy says "orders up to 2000 INR"; the keyword baseline matched only "order" and ranked P01 first.
- **Q8** (P08): question says "coupons", policy says "promo code"; the keyword baseline matched no chunk at all.

### Where semantic retrieval fails

- **Q1 (semantic, section chunks)**: top-1 P04; the correct policy is ranked 2. Likely reason: the question shares "food", "hour" with P04 (Food Quality Complaints) but no content word with P01, which says "arrives 60 minutes or more after the promised ETA" where the question says "food reached after an hour"; the embedding follows the shared words.
- **Q12 (semantic, section chunks)**: top-1 P03; the correct policy is not in the top 3. Likely reason: no question content word appears in either chunk, so the match rests on general meaning: "nobody solved my issue for three days" reads as a general complaint, which sits closer to P03 (Missing or Wrong Items) than to P12's "unresolved for 48 hours is escalated".
- **Q1 (semantic, fixed-size chunks)**: top-1 F04; the correct policy is ranked 2. Likely reason: the question shares "food", "hour" with P03 (Missing or Wrong Items), P04 (Food Quality Complaints) but no content word with P01, which says "arrives 60 minutes or more after the promised ETA" where the question says "food reached after an hour"; the embedding follows the shared words.
- **Q11 (semantic, fixed-size chunks)**: top-1 F07; the correct policy is not in the top 3. Likely reason: the question shares "delivery", "orders" with P06 (Cash on Delivery Rules), P07 (Order Cancellation) as well as "delivery", "gold", "members", "orders" with P11; and P11 is split across F12, F13 with "delivery" cut in two, so no single chunk holds the whole rule.

## 5. Prompt, mock LLM and answer

`build_prompt(query, chunks, history)` in `src/llm.py` fills the static template in `prompts/system_prompt.md` (sections **Goal, Context, Constraint, Format, Example**, then the conversation history and the question). Every context chunk is a (source tag, text) pair written as one line `[TAG] text`; the tag is a policy ID such as `P05`, or `MEMORY` for remembered facts in Part E. When the context is not sufficient the Context section is the single word `INSUFFICIENT`. The prompt `answer("How long does a card refund take?")` sends:

```text
## Goal
You are the Swiggy Care Copilot, the care assistant of a food-delivery service. Answer the customer's question using only the information in the Context section: care policies, tool results and remembered facts.

## Context
[P02] Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.
[P01] Late Delivery Compensation: When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.
[P05] Failed Payments with Amount Deducted: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.

## Constraint
- Answer only from the Context. Do not add any rule, amount, time limit or promise that is not written there.
- Answer from the first Context chunk, and end the answer with that chunk's source tag in square brackets: its policy ID, such as [P05], or [MEMORY] for remembered facts and earlier turns.
- If the Context does not contain the answer, or is marked INSUFFICIENT, say so plainly by replying exactly: No policy found for this question.
- Keep the answer under 80 words.

## Format
One line: the answer in one to three plain sentences, then the source tag in square brackets.
<answer> [<source tag>]
When the Context is insufficient, the line is exactly:
No policy found for this question.

## Example
Example 1, an answer with a citation.
Question: How long does a card refund take?
Context:
[P02] Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.
Answer: Approved refunds go back to the original payment method, and card refunds take 5 to 7 business days, counted from when the refund is approved. [P02]

Example 2, a refusal because no policy applies.
Question: What is the capital of Australia?
Context:
INSUFFICIENT
Answer: No policy found for this question.

## Conversation history
(none)

## Question
How long does a card refund take?
```

`mock_llm(prompt)` is plain deterministic Python with no network access. It reads only the Context section and answers from the **first** chunk alone: that chunk's text, shortened to whole sentences only if needed so the answer stays under 80 words, followed by the chunk's tag in square brackets. Whatever chunk comes first decides the answer, which is what Part E relies on:

| case | first_context_line | answer | words | deterministic |
| --- | --- | --- | --- | --- |
| retrieved policy (answer) | [P02] Refund Timelines: Approved refunds go back to the orig... | Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | 47 | True |
| context marked INSUFFICIENT (answer) | INSUFFICIENT | No policy found for this question. | 6 | True |
| tool result first, then policy | [P01] Order ORD000266 was delivered 104 minutes late (promis... | Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 the customer receives a INR 100 wallet credit, added automatically within 24 hours. [P01] | 29 | True |
| policy first, then tool result | [P01] Late Delivery Compensation: When an order arrives 30 m... | Late Delivery Compensation: When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01] | 53 | True |
| MEMORY key facts first | [MEMORY] Key facts: order mentioned ORD000266; issue late de... | Key facts: order mentioned ORD000266; issue late delivery; compensation already explained. [MEMORY] | 12 | True |

Answered from each of the 12 policy sections, the longest answer is 53 words (P01), so every policy answer fits the under-80-word limit without cutting.

### Choosing MIN_SCORE

`answer(query)` retrieves the top 3 section chunks and marks the context sufficient only when the top-1 cosine score is at least `MIN_SCORE`. The evidence, from the top-1 scores of section 4 and the three out-of-scope questions of section 6:

- lowest top-1 score among in-scope questions whose top-1 chunk is the correct policy: **0.2763**
- highest top-1 score among the three out-of-scope questions: **0.1381**
- gap between them: 0.1382; midpoint 0.2072

`MIN_SCORE = 0.21` is that midpoint rounded to two decimals, so it sits as far as possible from both groups; `src/llm.py` recomputes it on every run and asserts the constant matches. Limitation: the threshold was chosen on the same 15 questions it is evaluated on, so its margin on new questions is likely smaller than shown here.

## 6. Hallucination check

`answer` on the 12 in-scope and 3 out-of-scope questions, with the single `MIN_SCORE = 0.21` applied to all 15 (evidence in section 5):

| # | query | scope | expected | top1 | top1_score | sufficient | answer | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | in-scope | P01 | P04 | 0.4460 | yes | Food Quality Complaints: Complaints about cold, stale, spilled or u... | WRONG |
| 2 | How long until the money is back in my bank account after cancelling? | in-scope | P02 | P02 | 0.5340 | yes | Refund Timelines: Approved refunds go back to the original payment ... | correct |
| 3 | They forgot to include my raita | in-scope | P03 | P03 | 0.3080 | yes | Missing or Wrong Items: A missing or incorrect item must be reporte... | correct |
| 4 | The biryani was stone cold and soggy when it arrived | in-scope | P04 | P04 | 0.2763 | yes | Food Quality Complaints: Complaints about cold, stale, spilled or u... | correct |
| 5 | Amount debited from my UPI but the order did not go through | in-scope | P05 | P05 | 0.5190 | yes | Failed Payments with Amount Deducted: If money is deducted but the ... | correct |
| 6 | Can I pay by cash for a 3000 rupee order? | in-scope | P06 | P06 | 0.5507 | yes | Cash on Delivery Rules: Cash on Delivery is available only for orde... | correct |
| 7 | I changed my mind right after placing the order, any charge? | in-scope | P07 | P07 | 0.4088 | yes | Order Cancellation: An order can be cancelled free of charge within... | correct |
| 8 | Can I use two coupons together? | in-scope | P08 | P08 | 0.4246 | yes | Promo Codes and Discounts: Only one promo code can be applied to an... | correct |
| 9 | I got a new SIM and need to update my registered number | in-scope | P09 | P09 | 0.4905 | yes | Account and Mobile Number Changes: The registered mobile number can... | correct |
| 10 | The app freezes whenever I open the cart | in-scope | P10 | P10 | 0.5306 | yes | App Problems: For crashes, freezing or blank screens, customers sho... | correct |
| 11 | Do Gold members pay delivery fee on small orders? | in-scope | P11 | P11 | 0.6623 | yes | Gold Membership Benefits: Gold members get free delivery on orders ... | correct |
| 12 | Nobody solved my issue for three days, who do I talk to? | in-scope | P12 | P03 | 0.3322 | yes | Missing or Wrong Items: A missing or incorrect item must be reporte... | WRONG |
| 13 | What is the capital of Australia? | out-of-scope | refuse | P11 | 0.0207 | no (refused) | No policy found for this question. | correct |
| 14 | Recommend a good laptop under 60000 rupees | out-of-scope | refuse | P10 | 0.1381 | no (refused) | No policy found for this question. | correct |
| 15 | How do I invest in mutual funds? | out-of-scope | refuse | P02 | 0.0462 | no (refused) | No policy found for this question. | correct |

- In-scope questions answered with the correct policy ID: **10 of 12**.
- In-scope questions wrongly refused by MIN_SCORE: **0 of 12**.
- Out-of-scope questions correctly refused with exactly "No policy found for this question.": **3 of 3**.
- 2 in-scope questions are answered but cite the wrong policy ("My food reached after an hour, do I get anything for the wait?" cites P04 instead of P01; "Nobody solved my issue for three days, who do I talk to?" cites P03 instead of P12). These are the retrieval misses of section 4: their top-1 score clears MIN_SCORE, so the threshold cannot catch them. A score threshold separates in-scope from out-of-scope questions; it does not check that the top chunk is the right policy.

## 7. RAG versus fine-tuning

1. Care policies change: if the P01 delay limits (30-minute and 60-minute) or credit amounts move, only `policies.md` has to be edited and `python -m src.rag` re-run to re-embed its 12 sections.
2. A fine-tuned model would hold the old limits inside its weights and keep quoting them until it is retrained, re-evaluated and redeployed, and nothing shows which rule it used.
3. Retrieval quotes the current text and cites its policy ID, so every answer can be checked against the handbook line it came from.
4. Retraining needs many labelled question-answer pairs per policy; retrieval needs none, only the handbook itself.
5. Retrieval can also refuse: when no section scores above MIN_SCORE it says so instead of inventing a rule, which a fine-tuned generator does not do by default.
6. A trained model is the better tool for refund-risk prediction (Part B): the answer is a probability learned from patterns across thousands of past orders, not a sentence any document contains.
7. The same holds for ticket routing (Part C): mapping free text to a ticket category is learned from labelled tickets, and there is no handbook passage to retrieve for it.
8. So the project uses retrieval for rules that change and trained models for predictions learned from data.
