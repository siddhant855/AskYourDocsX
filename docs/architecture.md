# How a question reaches its evidence

AskYourDocsX keeps the original upload, split, embed, retrieve and answer workflow. The retrieval stage now returns identifiable evidence. A user can ask about a newly uploaded policy without training a model on the policy, compare it with another version and inspect the exact text behind an answer.

## 1. Ingest once per collection

The browser sends bytes to Streamlit. `Session.process_file` checks simple limits and hashes the original bytes with SHA-256. A renamed copy with identical bytes is skipped. Two files with the same name but different content have different IDs. An edited file is a new version until the user removes the old one. A batch is built separately and becomes searchable only on success. Adding a file reuses older matrices. Removing one reconstructs the small indexes from the remaining matrices without running the encoder again.

`read_data` emits immutable blocks, each with a real source location. PDFs use one-based physical pages, including any skipped blanks in the count. A printed page label may differ. A Word heading, Markdown section, worksheet or row is used where available. Rows count original spreadsheet or CSV records, including the header. The first nonempty row supplies column names. XLSX formulas are never evaluated. A formula without a cached value can be missing. Password-protected PDFs are rejected. Optional OCR handles images and textless pages only. Ordinary uploads need no temporary documents. Tesseract's wrapper may create and clean its own temporary working files.

The recursive splitter looks for a paragraph boundary, newline, sentence break or space in that order, then falls back to a character cut. Fixed mode uses character windows. Semantic mode compares adjacent normalized sentence embeddings and starts a new group below the similarity threshold, subject to the length and overlap constraints. Long sentences are sampled for boundary selection. All strategies preserve source boundaries. A heading prefix counts against the size. A soft minimum influences boundary selection, so short rows and final tails survive. A model tokenizer check and size cap constrain document embeddings. Overlap is reduced when necessary to make progress. Exact equal bodies at the same source location are deduplicated. Identical text on separate pages or in separate documents remains traceable.

## 2. Candidate retrieval

The bi-encoder independently maps text to a fixed-length vector. A document matrix can be reused for many questions. BGE adds its retrieval instruction to queries only. MiniLM does not use that instruction. A model or chunking change rebuilds from parsed blocks. A ranking change normally needs no rebuilding. A BM25-only collection builds dense vectors when first required.

For nonzero vectors $x$ and $y$, cosine similarity is $x^T y/(\|x\|_2\|y\|_2)$. After L2 normalization the inner product equals cosine. `IndexFlatIP` compares every row exactly, which is simple and practical for the configured maximum of 2,000 chunks. At 384 float32 dimensions one 2,000-row matrix needs about 2.93 MiB. FAISS keeps its own copy. Models, text, temporary arrays and concurrent sessions consume additional memory.

BM25 indexes case-folded words, numbers and identifiers such as E-17. It visits only postings for unique question terms. With term frequency $f$, document frequency $df$, passage count $N$, passage length $L$ and average length $A$, each matching term contributes

$$\log(1+(N-df+0.5)/(df+0.5))\;\frac{f(k_1+1)}{f+k_1(1-b+bL/A)}.$$

The defaults are $k_1=1.5$ and $b=0.75$. Rare codes can remain discriminative even where meaning-based search conflates similar instructions. Conversely a synonym can retrieve a dense match with no exact term overlap.

## 3. Fusion and reranking

Each branch contributes a one-based rank for each unique passage. Weighted reciprocal rank fusion assigns $\sum_i w_i/(k+r_i)$ over the lists containing the passage. The default is equal weight, $k=60$ and 20 candidates from each branch. A missing entry contributes zero. This avoids adding incomparable raw BM25 and cosine scores. A large constant favours consensus, which can also displace a good single-branch result.

The optional cross-encoder jointly attends to a question and one passage, repeating work for each candidate. It scores the first 15 fused entries in batches by default. The resulting logits determine order and have no probability interpretation. Long pairs can be truncated by its tokenizer. The first five ranked chunks are offered to the context builder. If scoring fails or times out, the UI reports a fallback to fusion. Benchmark reranking failures are recorded separately and excluded from quality averages. One bounded worker serializes model calls. A timeout stops waiting, while an already running native operation may still complete.

## 4. Conversation, generation and citations

Follow-up detection uses pronouns and short comparative phrases. For “How does that compare with the previous year?” it can carry forward “What was revenue in 2024?” and add 2023 as a search cue. It looks back through up to three questions by default and stops at a standalone question. This deterministic rewrite avoids a second hosted call. It can attach the wrong topic or fail to resolve implied entities. Disable it for independent questions. Only the last 30 turns are held for display.

`build_context` assigns S1, S2 and so on after deduplication. It skips passages that will not fit. The budget uses UTF-8 bytes plus 128 for framing as a conservative approximation for byte-level BPE, reserving output capacity. It is separate from provider-reported usage. Question, filenames and selected passages are encoded as JSON. The system instruction treats them as data, requires units and explicit conflict handling and permits an UNKNOWN response.

The Groq HTTP stream is buffered one line at a time. A returned claim must have the form `S1,S2|The supported statement.` Only references from this request are accepted. The renderer builds source labels from the original metadata. An optional check requires at least 45% overlap among distinct words longer than two characters and checks numeric strings. This heuristic can reject valid arithmetic or accept reversed claims. Source IDs establish provenance. A human still needs to judge entailment. Rejected lines do not enter the displayed answer. If no valid claim remains, the user sees an insufficient-evidence message.

## 5. Isolation, scale and measurement

Session state owns raw extracted text, vectors, metadata, history, feedback and comparison results. Process-level caches contain model resources only. Changes invalidate chat and comparison results. Connected clients check expiry every minute and again on access. Disconnected sessions use Streamlit's retention setting. Deletion drops application references. It provides no guarantee of immediate memory erasure or deletion from a hosted inference provider. Avoid private data on a shared demo.

The current process has no accounts, durable document store or global abuse quota. A multi-replica version would need authenticated collection ownership, session affinity or a tenant-filtered index, quotas and a deletion policy covering replicas and backups. For much larger corpora, test approximate FAISS indexes against exact search before accepting recall loss. Profile contention, model memory and tail latency before adding workers.

The evaluator uses one corpus and the same question IDs for every method. Distinct passage labels support deterministic rank metrics, while optional generation metrics are evidence-overlap diagnostics. See [evaluation](evaluation.md) for limitations and measured trade-offs.
