# Source audit

The starting point was the clean public main branch at `4d5e4a3c5ef4c23235157899e21a6dd211421545`. An independent GitHub archive matched the checkout. All source, configuration and documentation files were read. Generated binaries were inventoried and checked as bytes without importing stale bytecode, unpickling a docstore or opening the old FAISS index.

| Evidence at baseline | Effect | Change in this working tree |
|---|---|---|
| `app.py` modified the import path, wrote named files with deletion disabled and processed every selected file on each rerun | Disk residue and repeated embedding work | In-memory loaders, explicit submission, content digest and session state |
| `ask_question` accepted a common index path before upload | Stale or cross-session reads were possible | Require a valid index in the current workspace. Clear history on collection changes |
| `vectore_base.py` enabled dangerous deserialization and imported unused helpers | Untrusted local state could reach a pickle reader | Only in-memory native FAISS indexes and typed metadata. No index import or persistence path |
| `retreiver.py` returned only passage text | Original filename and page could not reach the answer | Retain full chunk records through ranking and map validated IDs back to sources |
| `embedding.py` constructed a MiniLM wrapper per call | Repeated setup and uncertain similarity conventions | Cache pinned resources, batch inference, validate dimensions and normalize both sides |
| `load_data.py` depended on path suffixes and loaders with optional dependencies | Incomplete type checks, inconsistent decoding and difficult error recovery | Validate size, names and formats. Parse document bytes and bound Office, PDF, table and OCR work |
| `text_splitter.py` had one fixed configuration | No way to test size or compare boundaries | Retain recursive 500/100 defaults and add fixed and semantic strategies |
| `llm.py` used one prompt string, returned unchecked text and set a fixed model | No traceable citations or explicit treatment of document instructions | Separate roles, validated sentence stream, bounded retries, configurable model and an abstention path |
| Requirements lacked pins and an explicit dependency for the old DOCX loader | Reproduction depended on ambient packages | Direct library calls, per-platform CPU lock files and separate optional dependencies |
| README named AskYourDocs and asserted speed, deployment and rate limiting without supporting evidence in the code | Misleading portfolio claims | Correct name, measured retrieval results, synthetic screenshots and explicit limitations |

The original internal imports matched their oddly spelled modules. No missing project module was confirmed. There was no test suite, benchmark harness or CI configuration in the starting tree. The new implementation preserves the original user workflow. Earlier path-based Python functions are replaced by session methods so they cannot reopen shared state.

## Historical data warning

Commit `4174843` added generated artifacts under `core/faissIndex/` and `main/faissIndex/`. The latter was deleted in `dc165a3`. Both historical pickle locations contain markers for page text and metadata. Treat them as potentially sensitive, even if their source was a test document. No sensitive text is reproduced here. Eight tracked bytecode files and the two current index files were removed from the local Git index using `git rm --cached`. The files remain on the local filesystem and are excluded from the deliverable and Docker context.

A pattern scan of tracked text over the five revisions and of binary artifacts found no matching common API token prefixes. This is a limited check. It cannot establish that all historical data is safe. The repository owner should privately identify what was indexed and decide whether past disclosure warrants a separate response. No credential changes, pushes, history edits or hosted settings changes were made.
