# Part I: Complete Revised NeurIPS Report Manuscript

> **Note to LaTeX Builder (GPT/Codex)**: Do not alter the factual claims, numbers, or evidentiary boundaries in Part I. Follow Part II strictly to migrate this text into `neurips_2026_for_aiaa4051.sty` (`[empty,final]`), format all tables with `booktabs`, and generate the specified vector figures. Leave the `Author Contributions` and `AI Usage Disclosure` placeholders intact for manual completion by the team.

---

# GroupMem: Auditing and Structuring Multi-Party Conversational Memory under a Unified Source-Message Protocol

**[Author Block Placeholder — Fill with team members' names, student IDs, emails, and affiliations using `\And` in `neurips_2026_for_aiaa4051.sty`]**

## Abstract

Question answering over long-horizon group conversations requires recovering not only topically relevant text, but also its structural provenance—who spoke, in which channel or project phase, and under what temporal state. We present **GroupMem**, an empirical audit and unified retrieval architecture for multi-party conversational memory evaluated on GroupMemBench under a strictly controlled local protocol (Qwen3-8B for answering and judging, E5-small-v2 for embeddings, and a fixed top-10 original-message context). Starting from a systematic failure diagnosis of 38 failed baseline records on a stratified development sample, we find that structural misattribution (speaker, group, opinion, reply, and temporal errors) accounts for 36.84% of all errors (41.18% of non-judge task failures), while reading/reasoning failures account for 28.95%. Motivated by this diagnosis, GroupMem unifies online lexical/dense retrieval, bounded reply expansion, public-metadata-scoped fusion (`hybrid-meta`), and four adapted offline memory families—Dense X, RAPTOR, LightMem, and HippoRAG 2—behind a common source-message interface. On 536 held-out test questions, adding a metadata-scoped lexical branch improves content-only hybrid retrieval from 164 (30.60%) to 177 (33.02%) correct answers (+35 gains, 22 losses; net +2.43 percentage points, exact two-sided McNemar $p=0.111$), and same-pool metadata reranking lifts Dense X from 156 to 167 ($p=0.0895$) and HippoRAG 2 from 166 to 167 ($p=1.00$). However, no configuration surpasses the strong lexical BM25 baseline (178/536, 33.21%). Development-set ablations further reveal that offline abstraction (summaries, sleep consolidation, and native-unit contexts) frequently degrades accuracy relative to raw source messages under matched token budgets, while accounting for the majority of our 102.70 recorded GPU-hours. Together, these results characterize both the conditional utility and the displacement risks of public conversational metadata, highlighting a sharp quality-versus-cost gap between lightweight online retrieval and heavy offline memory construction.

---

## 1 Introduction

Long-term conversational memory enables language-model agents to answer questions grounded in interaction histories that far exceed a single context window. While retrieval-augmented generation (RAG) provides a standard mechanism for selecting relevant passages prior to generation [1], multi-party group chats introduce structural ambiguities that flat document collections rarely exhibit. Across parallel channels and evolving project phases, semantically similar statements may belong to different speakers, audiences, or decision timelines. GroupMemBench formalizes these challenges through synthetic multi-channel histories and six memory-oriented question categories [2].

Standard content-based retrievers—such as BM25 for lexical matching [3] and E5 for dense semantic similarity [4]—provide essential reference points, yet both operate over flattened message text. Appending speaker, channel, and timestamp headers only *after* retrieval cannot rescue a target message that was never ranked into the top-$K$ context. Conversely, aggressively compressing or rewriting group chats into offline propositions, hierarchical summaries, or consolidated facts risks stripping away the exact phrasing, speaker attribution, and temporal cues needed for multi-party reasoning.

In this work, we conduct a disciplined, end-to-end study of speaker- and group-aware conversational memory under a unified local evaluation protocol. Rather than treating retrieval and memory architectures as incompatible black boxes, we introduce **GroupMem**, a modular architecture that normalizes every message with its public conversational fields and routes interchangeable online retrievers and offline memory indexes through a shared source-projection, prompt-construction, and judging contract. Crucially, our investigation is driven by a structured failure audit of baseline errors rather than ad-hoc method stacking. Our contributions are threefold:

1. **Structured Baseline Audit (Section 3):** We reproduce BM25 and local E5-dense baselines across all 715 GroupMemBench questions and audit a stratified 24-question (38-failure) development sample, quantifying the split between structural retrieval failures (F1–F6), generic retrieval misses (F7), reader/reasoning errors (F8), and judge disputes (F9).
2. **Unified Architecture & Dual Metadata Interventions (Section 4):** We integrate online lexical/dense retrieval, bounded reply expansion, and four adapted memory families (Dense X, RAPTOR, LightMem, HippoRAG 2) under a single top-10 source-message contract, contrasting *pool-expanding* metadata fusion (`hybrid-meta`) against *fixed-pool* metadata reranking for indexed memories.
3. **Controlled Empirical & Efficiency Findings (Sections 5–7):** Across 536 held-out test questions, 32 development conditions, and 102.70 recorded GPU-hours, we demonstrate that public metadata yields conditional gains paired with non-trivial evidence displacement, that raw source messages outperform abstracted memory units under matched 3,500-token budgets, and that lightweight lexical/hybrid paths dominate heavy offline LLM memory builders in quality per GPU-hour.

---

## 2 Related Work and Positioning

Retrieval-augmented generation [1] traditionally retrieves unstructured text chunks using sparse lexical scoring (BM25 [3]) or dense bi-encoders (E5 [4]), often combining ranked lists via reciprocal rank fusion (RRF [5]). To overcome the granularity and reasoning limits of flat chunking, recent memory architectures transform raw histories offline into richer representations: **Dense X** decomposes passages into atomic propositions [6]; **RAPTOR** builds recursive abstractive summary trees via UMAP and Gaussian mixture clustering [7]; **LightMem** applies compression, topic segmentation, and offline sleep consolidation over short- and long-term fact stores [8]; and **HippoRAG 2** constructs phrase-passage knowledge graphs traversed via personalized PageRank [9].

GroupMemBench [2] shifts this setting to multi-party group chats where provenance (speaker, role, channel, phase, topic, reply links, and timestamps) is central to correctness. Existing memory systems rarely evaluate how offline abstraction interacts with multi-party provenance under a strictly identical downstream reader and context budget. GroupMem bridges this gap by adapting Dense X, RAPTOR, LightMem, and HippoRAG 2 to a shared source-message projection interface powered by local Qwen3-8B [10] and E5-small-v2 [4]. We emphasize that our local open-model implementations and source-projection adapters are controlled architectural adaptations rather than exact reproductions of each paper's original commercial-model setup; all underlying algorithms retain their original attribution.

---

## 3 Baseline Reproduction and Failure Diagnosis

### 3.1 Controlled Local Protocol

We evaluate on GroupMemBench (commit `461f00c`), which spans four enterprise domains—Finance, Technology, Healthcare, and Manufacturing—each containing 30,000 visible messages (120,000 total) and 715 questions (214, 213, 130, and 158 per domain). Using seed 42, we construct a fixed domain- and category-stratified split into **179 development** and **536 held-out test** questions. Both partitions query the full visible history of their respective domains because released questions do not include query timestamps; thus, our test split evaluates held-out questions rather than unseen conversations.

To ensure fair comparison without paid APIs, all experiments share a single local backbone: **Qwen3-8B** (revision `b968826`, non-thinking mode, temperature 0.2, top-$p$ 1.0, seed 42) for both answering (512-token limit) and benchmark-style LLM judging (256-token limit), and **E5-small-v2** (revision `ffb93f3`) for dense embeddings. During indexing, baselines encode message content only; during querying, public `asking_user_id` is prefixed when present (without hard speaker filtering). After retrieval, top-10 unique source messages are formatted with their public metadata headers (`user`, `speaker_role`, `channel`, `phase_name`, `topic`, `timestamp`, `reply_to`, `msg_node`) and passed to the answer model. Reference answers enter only the judge prompt. Official accuracy counts only strict `Correct` judgments; unparseable or truncated responses remain in the denominator.

### 3.2 Baseline Performance and Complementarity

Across all 715 questions, BM25 achieves **32.73%** (234/715) versus **28.53%** (204/715) for E5-dense (+4.20 pp, exact two-sided McNemar $p=0.0371$). On the 536 held-out test questions, BM25's advantage widens to **33.21%** (178/536) versus **27.24%** (146/536), with 83 BM25-only and 51 Dense-only correct answers (+5.97 pp, $p=0.0072$). On the 179-question dev split, the two are statistically indistinguishable (BM25 31.28% vs. Dense 32.40%; 29 vs. 31 discordant pairs, $p=0.897$). Crucially, the 194 discordant pairs across the full benchmark (112 BM25-only, 82 Dense-only) demonstrate strong complementarity: BM25 excels on exact entities, dates, and `abstention`/`temporal` cues, whereas E5-dense recovers semantically paraphrased evidence in `term_ambiguity` (20.25% vs. 13.92% on test).

### 3.3 Stratified Failure Taxonomy (Dev Audit)

To understand *why* content-only baselines fail before designing repairs, we drew a deterministic quota sample of 24 development questions (one per domain $\times$ category cell with at least one baseline error), yielding 48 baseline outputs and **38 failed records** (21 BM25, 17 Dense; 15.57% of all 244 dev failures). Through AI-assisted source-message auditing of 61 linked messages (note: without independent human adjudication), each failure was assigned a primary taxonomy label (F1–F9) and failure stage.

**Table 1: Primary failure taxonomy on the stratified dev audit ($n=38$ failed records across 24 questions).** Structural errors (F1–F6) comprise 36.84% of all audited failures and 41.18% of non-judge task failures ($n=34$).

| Code | Failure Category | Primary Count | % of Audited ($n=38$) | % of Task Failures ($n=34$) | Any-Label Count |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **F1** | Speaker confusion | 1 | 2.63% | 2.94% | 3 |
| **F2** | Group / channel confusion | 3 | 7.89% | 8.82% | 3 |
| **F3** | Opinion attribution error | 2 | 5.26% | 5.88% | 2 |
| **F4** | Missing reply context | 3 | 7.89% | 8.82% | 3 |
| **F5** | Temporal / update error | 5 | 13.16% | 14.71% | 6 |
| **F6** | Cross-participant reasoning | 0 | 0.00% | 0.00% | 0 |
| *Subtotal* | *Structural (F1–F6)* | *14* | *36.84%* | *41.18%* | *17* |
| **F7** | Other retrieval miss | 9 | 23.68% | 26.47% | 10 |
| **F8** | QA reading / reasoning error | 11 | 28.95% | 32.35% | 11 |
| **F9** | Judge / reference dispute | 4 | 10.53% | — | 4 |

*[Insert Figure 1 here: Failure taxonomy breakdown and stage distribution]*

Two diagnostic findings directly shaped our system design:
1. **Retrieval and structure are major bottlenecks, but not the only ones.** By stage, 36.84% (14/38) of failures occur purely in retrieval, 31.58% (12/38) in QA reading/reasoning, 21.05% (8/38) in mixed retrieval-QA, and 10.53% (4/38) in judge disputes. Even when a target message is retrieved, Qwen3-8B can still misread dates or abstain.
2. **Graph reachability alone is insufficient.** Among 28 audited failures with identifiable positive target messages, baseline top-10 covered 6/28; expanding 2 hops along same-group `reply_to` links raised reachability to 10/28. However, on the 15 BM25-specific dev failures with positive targets, formal bounded reply expansion (`bm25-reply`) moved target top-10 coverage from 4/15 to 5/15 while leaving dev QA accuracy completely unchanged at 56/179 (+0/−0), and an order-aware variant (`bm25-reply-order`) added only +1 question (57/179). Because reply links alone rarely displaced high-scoring lexical distractors from wrong groups or speakers, we pivoted toward explicit **public-metadata scoping** and **structured memory representations**.

---

## 4 GroupMem: Unified Architecture and Memory Paths

GroupMem decouples *how* memories are indexed and ranked from *how* evidence is presented to the reader. Every message is normalized into a domain-scoped record containing `(id, content, speaker, role, group, timestamp, reply_to, phase_name, topic)`. Online retrievers and offline memory indexes act as interchangeable ranking paths that all project their candidates back to unique original source message IDs before entering the shared top-10 QA and judging pipeline (Figure 2).

*[Insert Figure 2 here: Unified GroupMem Architecture Diagram showing the 4-stage shared contract and interchangeable online/offline paths]*

### 4.1 Online Retrieval and Pool-Expanding Metadata Fusion (`hybrid-meta`)

To exploit lexical-semantic complementarity while enforcing multi-party structure, our primary online intervention fuses three ranked lists (depth $\max(50, K) = 50$ each) using equal-weight reciprocal rank fusion ($k=60$):
$$s_{\text{RRF}}(m) = \sum_{l:\, m \in l} \frac{1}{60 + r_l(m)},$$
where $r_l(m)$ is the 1-based rank of message $m$ in list $l$, with ties broken by stable corpus order.

* **Content Hybrid (`hybrid`):** Fuses full-corpus BM25 and E5-dense lists (candidate union $\le 100$).
* **Metadata-Aware Hybrid (`hybrid-meta`):** Adds a third, **metadata-scoped BM25 branch** over the full domain corpus (candidate union $\le 150$). A deterministic query parser matches visible group, phase, and topic names (preferring longest non-overlapping matches) and explicit speaker/role targets (binding first-person pronouns to `asking_user_id` only under personal-state predicates). Matched metadata names are stripped from the residual query, and BM25 scores only messages satisfying the active scope/person mask with a positive residual score. If no valid scoped list is produced, `hybrid-meta` gracefully falls back to the two content branches.

Crucially, `hybrid-meta` is a **pool-expanding** intervention: it can pull a structurally matching message from anywhere in the 30,000-message domain into the top-10 context, even if content-only BM25 and E5 both missed it. For diagnostic comparison on dev, we also implemented bounded reply expansion (`bm25-reply`, protecting top-8 and gating at most 2 tail replacements within 2 same-group hops) and six lexical structure ablations (`bm25-fields`, `bm25-scope`, `bm25-person`, `bm25-time`, `bm25-scope-reply`, `bm25-focus`).

### 4.2 Offline Memory Families and Fixed-Pool Metadata Reranking

To test whether richer offline memory representations outperform message-level retrieval, we adapted four published memory families to the exact same top-10 source-message contract (detailed construction diagrams and hyperparameters are provided in Appendix A):

**Table 2: Summary of online and offline retrieval/memory paths unified in GroupMem.**

| Path Family | Memory Unit | Indexing / Construction | Score Projection to Source Messages | Metadata Intervention |
| :--- | :--- | :--- | :--- | :--- |
| **BM25 / E5** | Raw message | Lexical tokens / E5-small-v2 vectors | Direct 1-to-1 | None (content baselines) |
| **Bounded Reply** | Raw message + reply edges | Same-group `reply_to` graph ($\le 2$ hops) | Direct (protect top-8, replace $\le 2$) | Reply structure only |
| **Hybrid / Hybrid-meta** | Raw message | BM25 + E5 (+ scoped BM25 branch) | Direct RRF ($k=60$, depth 50) | **Pool-expanding** 3rd branch |
| **Dense X** [6] | Atomic propositions | Qwen3-8B extraction + E5 vectors (503 fallbacks) | Max proposition cosine per parent msg | **Fixed-pool** RRF rerank |
| **RAPTOR** [7] | Recursive summary tree | 100-tok leaves, UMAP+GMM, Qwen summaries ($\le 5$ lvls) | Max score propagated from ancestors/leaves | **Fixed-pool** RRF rerank |
| **LightMem** [8] | Consolidated LTM facts | Per-group LLMLingua-2 (.6) + STM + Qwen sleep | Ranked facts expanded to tracked source IDs | **Fixed-pool** RRF rerank |
| **HippoRAG 2** [9] | Phrase-passage graph | Qwen OpenIE + E5 synonym edges + PPR ($\alpha=0.5$) | Passage PPR ranks expanded to source IDs | **Fixed-pool** RRF rerank |

Unlike `hybrid-meta`, metadata integration for all four offline memory families operates as **fixed-pool reranking** (`memory + meta`): each base memory retriever first projects up to 50 unique source messages; the public metadata parser then extracts the matching subsequence *within that same 50-message pool* and fuses the base ranking with the metadata subsequence via RRF ($k=60$). This isolates pure reranking effects (promoting ranks 11–50 into top-10) without altering the underlying memory index's recall ceiling.

---

## 5 Experimental Results

### 5.1 Selection Protocol and Frozen Test Results

To prevent unconstrained test-set tuning, we followed a pre-registered dev-first selection protocol. On November 21, `hybrid-meta` (65/179) outperformed all seven structured dev candidates and `hybrid` (62/179), freezing `hybrid` and `hybrid-meta` for held-out test evaluation. For the offline memory families, selection proceeded in two documented stages due to staggered build completion: on November 25, among the two families with completed dev evaluations (Dense X vs. RAPTOR), Dense X was selected (55 vs. 54 with metadata; 52 vs. 48 base) and frozen for test; on November 28, once all four memory families completed dev evaluation, HippoRAG 2 at synonym threshold 0.90 achieved the highest dev accuracy (59/179 with metadata, 57/179 base) and was frozen for test. Because RAPTOR and LightMem underperformed competing families on dev, we restrict their evaluation to the 179-question dev split. We note transparently that because baseline BM25/Dense test scores existed prior to memory freezes, the cross-family test table reflects sequential frozen evaluations rather than a single simultaneous blind selection.

*[Insert Figure 3 here: Horizontal bar chart of held-out test accuracy (n=536) across all 8 frozen configurations, paired with gain/loss breakdown]*

**Table 3: Held-out test accuracy (%) across all 8 frozen configurations ($n=536$), broken down by question category.** Best score per column is in **bold**.

| Method | Overall ($n=536$) | Multi-hop ($137$) | Update ($80$) | Temporal ($122$) | User-imp. ($36$) | Ambiguity ($79$) | Abstention ($82$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25** | **33.21** (178) | 27.74 | **32.50** | 22.95 | 33.33 | 13.92 | **76.83** |
| **E5 Dense** | 27.24 (146) | 24.82 | 20.00 | 12.30 | 36.11 | 20.25 | 63.41 |
| **Hybrid** | 30.60 (164) | 26.28 | 31.25 | 18.03 | 36.11 | 17.72 | 65.85 |
| **Hybrid-meta** | 33.02 (177) | 27.74 | **32.50** | 19.67 | 33.33 | **25.32** | 69.51 |
| **Dense X** | 29.10 (156) | 22.63 | 13.75 | **31.97** | 27.78 | 17.72 | 62.20 |
| **Dense X + meta** | 31.16 (167) | 24.82 | 13.75 | 31.15 | 30.56 | 20.25 | 69.51 |
| **HippoRAG 2@0.90** | 30.97 (166) | **28.47** | 27.50 | 14.75 | **41.67** | 24.05 | 64.63 |
| **HippoRAG 2@0.90 + meta** | 31.16 (167) | 27.74 | 28.75 | 15.57 | 38.89 | 24.05 | 65.85 |

**Table 4: Paired question-level comparisons on held-out test ($n=536$).** G/L denote gains/losses of Candidate over Control; $p$-values are exact two-sided McNemar tests (uncorrected for multiple comparisons).

| Candidate vs. Control | Gained | Lost | Net $\Delta$ | $\Delta$ pp | Exact McNemar $p$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BM25 vs. E5 Dense | 83 | 51 | +32 | +5.97 | **0.0072** |
| Hybrid-meta vs. E5 Dense | 70 | 39 | +31 | +5.78 | **0.0039** |
| Hybrid-meta vs. Hybrid | 35 | 22 | +13 | +2.43 | 0.1112 |
| Hybrid-meta vs. BM25 | 56 | 57 | −1 | −0.19 | 1.0000 |
| Dense X + meta vs. Dense X | 23 | 12 | +11 | +2.05 | 0.0895 |
| HippoRAG 2 + meta vs. HippoRAG 2 | 12 | 11 | +1 | +0.19 | 1.0000 |

Three core empirical patterns emerge from Tables 3 and 4:
1. **Metadata consistently yields positive net shifts, but with substantial two-way churn and no statistical superiority over BM25.** Adding the scoped branch lifts `hybrid` by +13 questions (35 gains vs. 22 losses, $p=0.111$), driven by `term_ambiguity` (+6 net: 10 gained, 4 lost) and `abstention` (+3 net), as well as strong domain gains in Manufacturing (+8: 36→44/118) and Finance (+7: 53→60/161) offset by slight dips in Technology (−1) and Healthcare (−1). Yet `hybrid-meta` (177) remains one question shy of plain BM25 (178, $p=1.00$), with 56 gains and 57 losses between them.
2. **Pool expansion outperforms fixed-pool reranking, though both hit ceilings.** `Hybrid-meta` (+13) and `Dense X + meta` (+11, $p=0.0895$) recover double-digit net questions, whereas `HippoRAG 2 + meta` moves by only +1 (+12/−11, $p=1.00$). Because fixed-pool reranking cannot rescue evidence outside the base top-50, its impact is bounded by the upstream index's recall.
3. **Distinct representations exhibit specialized category strengths.** Plain BM25 dominates `abstention` (76.83%), `hybrid-meta` leads `term_ambiguity` (25.32%, nearly doubling BM25's 13.92%), `Dense X` surges on `temporal` (31.97% vs. BM25's 22.95%) because atomic propositions isolate standalone date/deadline statements, and `HippoRAG 2` leads `user_implicit` (41.67%) and `multi_hop` (28.47%).

### 5.2 Development-Set Mechanism Ablations: Why Offline Abstraction Underperforms

Our 32 development-set conditions ($n=179$) expose *why* complex offline memory pipelines struggled to beat simple lexical/hybrid retrieval under local 8B models (Table 5):

**Table 5: Key development-set ablations ($n=179$) isolating structural cues, offline abstraction, and context representation.** Note that the 3,500-token native vs. raw-budget comparison uses a separate token-budget protocol and must not be ranked directly against top-10 runs.

| Ablation Group | Condition | Dev Correct / 179 | Accuracy (%) | Key Mechanism Finding |
| :--- | :--- | ---: | ---: | :--- |
| **Lexical Structure** | `bm25` / `bm25-fields` | 56 / 55 | 31.28 / 30.73 | Concatenating metadata into BM25 text hurts (−1) |
| *(Top-10)* | `bm25-scope` / `bm25-person` | 62 / 64 | 34.64 / 35.75 | Scoped RRF (+6) and target person (+8) drive gains |
| | `hybrid` / `hybrid-meta` | 62 / 65 | 34.64 / 36.31 | Best overall dev configuration |
| **Memory Internals** | `densex` vs. `densex-sentences` | 52 vs. 54 | 29.05 vs. 30.17 | LLM propositions do not beat rule-based sentences (−2) |
| *(Top-10)* | `raptor` vs. `raptor-leaf` | 48 vs. 56 | 26.82 vs. 31.28 | Summary propagation degrades leaf-only retrieval (−8) |
| | `lightmem` vs. `lightmem-pre` | 35 vs. 46 | 19.55 vs. 25.70 | Sleep consolidation drops accuracy (−11; multi-hop 12→3) |
| | `hipporag2@0.80` vs. `@0.90` | 49 vs. 57 | 27.37 vs. 31.84 | Tightening synonym edges recovers +8 (+20/−12) |
| **Context Format** | `densex-native` vs. `-raw-budget` | 36 vs. 54 | 20.11 vs. 30.17 | Raw messages beat propositions (−18, $p=0.0175$) |
| *(3,500-token cap)* | `raptor-native` vs. `-raw-budget` | 43 vs. 44 | 24.02 vs. 24.58 | Tree nodes and raw messages tie (−1, $p=1.00$) |
| | `lightmem-native` vs. `-raw-budget` | 27 vs. 43 | 15.08 vs. 24.02 | Raw messages beat consolidated facts (−16, $p=0.0139$) |

* **Naive metadata concatenation fails; structured scoping works.** Simply prepending metadata fields into BM25 text (`bm25-fields`, 55/179) dilutes term statistics, whereas separating a scoped lexical branch via RRF (`bm25-scope` 62, `bm25-person` 64, `hybrid-meta` 65) consistently improves dev accuracy.
* **Offline abstraction introduces severe information loss.** In RAPTOR, propagating scores from abstractive summaries drops dev accuracy by 8 questions relative to leaf-only retrieval (48 vs. 56). In LightMem, sleep consolidation alters the top-10 set on all 179 dev questions (mean overlap 4.14/10) and drops accuracy from 46 to 35—collapsing `multi_hop` from 12/45 to 3/45. In Dense X, Qwen3-8B proposition extraction (52) fails to beat simple regex sentence splitting (54).
* **Raw source messages significantly outperform native abstracted units at equal token budgets.** Under an identical 3,500-token context budget, feeding original source messages (`-raw-budget`) beats feeding native memory units (`-native`) by +18 questions for Dense X ($p=0.0175$) and +16 for LightMem ($p=0.0139$), even though LightMem's native arm packs nearly twice as many units per prompt (median 38 vs. 21 units at ~3,430 tokens). Preserving verbatim conversational context and full provenance headers outweighs higher unit density.

---

## 6 Source-Linked Error and Mechanism Analysis

Aggregate counts conceal why individual answers flip. Tracing full source-to-judgment trajectories across six verified cases illustrates four concrete mechanisms:

1. **Evidence Recovery via Metadata Scoping (`Technology/multi_hop_24`, test; `Healthcare/multi_hop_48`, dev):** In `multi_hop_24`, content-only `hybrid` omits `Msg_27529` (authored by `User_13` in topic *Data Integration Setup*) from top-10 and abstains. `Hybrid-meta` brings `Msg_27529` to rank 5, enabling Qwen3-8B to extract all three required fallback clauses (*exception lane*, *named owner*, *last approved schema-hash*). Similarly, on dev `multi_hop_48`, plain BM25 retrieves a wrong speaker (`Nurse Leader`) and E5-dense retrieves a `Health IT Specialist` from the wrong project; adding the role-scoped branch (`bm25-person` / `hybrid-meta`) lifts the true `Msg_24002` from rank 27 to rank 3/4 and flips the answer to correct.
2. **Evidence Displacement (`Technology/term_ambiguity_30`, test):** Metadata scoping is double-edged. In `term_ambiguity_30`, `Msg_1010`—which explicitly specifies *"QA owns the 5–10 edge cases"*—sits at rank 10 under `hybrid` (answered correctly as `5–10`). Under `hybrid-meta`, competing scoped messages push `Msg_1010` out of the top-10 window, causing the model to abstain.
3. **Reader Interference Despite Rank-1 Evidence (`Healthcare/temporal_23`, test):** In `temporal_23`, the exact deadline message (`Msg_20160`, *2025-07-17 12:00*) holds rank 1 in *both* `hybrid` and `hybrid-meta`. However, `hybrid-meta` introduces `Msg_26744` (a different *noon* deadline from 2025-07-22 in the same group) at rank 5; confronted with conflicting Thursday/noon cues, Qwen3-8B abstains under `hybrid-meta` while answering correctly under `hybrid`.
4. **Judge Variance and Sleep Attenuation (`Finance/term_ambiguity_14`, test; `Technology/multi_hop_30`, dev):** In `term_ambiguity_14`, `Msg_23904` ranks #2 (`hybrid`) and #1 (`hybrid-meta`), and both arms identify `July 29`. The LLM judge accepts `hybrid`'s verbose answer citing passage [2] as equivalent to `2025-07-29`, but rejects `hybrid-meta`'s concise `July 29` for omitting the year—confirming non-trivial judge sensitivity (F9). Finally, in dev `multi_hop_30`, `lightmem-pre` places `Msg_21540` (*offline retry cutoff and stale replay rejection*) at rank 10 and answers verbatim; after sleep consolidation, `Msg_21540` drops completely outside the top-50 projection, and the model hallucinates an unrelated replay policy.

---

## 7 Computational Efficiency, Cost, and Limitations

### 7.1 Resource Accounting and Quality-versus-Cost Trade-offs

We measure GPU cost as non-overlapping single-GPU process wall-clock residence (including model loading, CPU waits, and recorded retries). Across all archived project stages, our verified lower bound is **102.70 GPU-hours**—exceeding the Topic 12 `< 50 GPU hours` guideline. Breaking this total down transparently reveals that **online evaluation was lightweight, while offline LLM memory construction and recovery drove the budget overrun** (Table 6).

*[Insert Figure 4 here: Quality vs. Computational Cost scatter/bar breakdown showing Online Lightweight vs. Offline Heavy Memory Families]*

**Table 6: Non-overlapping GPU-hour accounting (verified lower bound: 102.70 GPU-h) and offline build costs.** Note: the two left-hand views partition the same 102.70 GPU-h total and must not be summed.

| Execution Stage View | GPU-h | Method Family View | GPU-h | Offline Build Scale (4 Domains, 120k Msgs) |
| :--- | ---: | :--- | ---: | :--- |
| Baseline 715 full (BM25 + E5) | 3.59 | Early main (BM25/E5/reply/struct) | 13.35 | BM25: 2.6s CPU; E5: ~62s/worker |
| Frozen test runs (Hybrid/DenseX/Hippo) | 10.83 | Dense X (all stages) | 8.95 | 500,286 units; 40.5M tokens; 503 fallbacks |
| Dev QA & exploratory evaluation | 15.10 | RAPTOR (all stages) | 4.46 | 139k leaves + 12.5k summaries; 10.6M tokens |
| Pilots, debugging & preflight | 2.41 | HippoRAG 2 (all stages) | 31.33 | Full OpenIE + PPR (dedup build tokens N/A) |
| Offline build, recovery & mixed export | 70.77 | LightMem (all stages) | 43.23 | 127k post-sleep facts; 99.3M tokens |
| **Total Recorded Lower Bound** | **102.70** | *Subset: 20 non-zero exit stages* | *26.44* | *All 10,016 saved QA records: 0 errors, 0 unclear* |

**Efficiency Choices and Quality-vs.-Cost Takeaway:**
* **Bounded online design:** We deliberately capped RRF candidate depth at 50, reply expansion at 2 hops (worst-case 720 edge checks, $\le 2$ tail replacements), and answer/judge outputs at 512/256 tokens. On held-out test, adding the metadata branch increased wall-clock time from **1.75 GPU-h** (`hybrid`, 537 answer calls incl. 1 retry) to **2.20 GPU-h** (`hybrid-meta`, +25.5%) in exchange for +13 correct answers.
* **Sharp efficiency inversion:** BM25 required ~2.6 seconds of CPU indexing and 1.66 GPU-hours for all 715 QA+judge calls yet achieved the highest test accuracy (**33.21%**). By contrast, LightMem (43.23 GPU-h, 99.3M build tokens) and HippoRAG 2 (31.33 GPU-h) consumed orders of magnitude more compute while failing to surpass BM25 or `hybrid-meta`.
* **Timing measurement boundary:** Across all 10,016 saved QA records, call errors and unclear judgments are 0/0 (answer truncations: 5 for BM25, 10 for E5-dense, 5 for `hybrid-meta` on test). Online retrieval latency averages 0.114s/q for BM25, 0.013s/q for cached E5-dense, and 0.192s/q for `hybrid-meta`. For offline memory families, logged `retrieval_seconds` (`0.0000s`) reflects only in-memory lookup of pre-exported rankings and excludes upstream graph/tree search; we therefore do not claim zero online latency for offline memory methods.

### 7.2 Limitations

Our findings are bounded by five methodological constraints: (1) we evaluate on a single synthetic benchmark where dev and test questions share underlying domain histories, limiting statistical independence across questions; (2) all results use one local 8B backbone (Qwen3-8B), one embedding model (E5-small-v2), and a single generation seed; (3) public group/phase fields in GroupMemBench are cleaner than noisy real-world chat logs; (4) automated LLM judging exhibits sensitivity to answer verbosity and date formatting (Section 6), and our 38-failure dev audit relied on AI-assisted source review without independent human adjudication; and (5) historical experiments executed across specific archived commits prior to repository refactoring, so total GPU-hours represent a verified lower bound rather than an exhaustive telemetry trace.

---

## 8 Conclusion

GroupMem provides a unified, source-traceable testbed for auditing multi-party conversational memory under a strictly controlled local protocol. Our baseline audit confirms that structural misattribution is a primary failure mode, yet our frozen test evaluations and dev ablations reveal a nuanced reality: public-metadata-scoped fusion recovers concrete multi-hop and disambiguation evidence (+13 over content hybrid) while also displacing useful passages and falling just short of BM25 (177 vs. 178). Meanwhile, heavy offline LLM memory builders (Dense X, RAPTOR, LightMem, HippoRAG 2) incur massive construction costs and—when abstracted away from raw messages—frequently degrade accuracy. For practical multi-party memory agents under tight compute budgets, preserving raw source messages with lightweight, precision-gated structural retrieval remains a remarkably strong baseline.

---

## Author Contributions
*[Placeholder — To be completed by team members before final submission, per syllabus §6.]*

## AI Usage Disclosure
*[Placeholder — To be completed by team members before final submission, per syllabus Course AI Policy.]*

---

## References
*(Keep the exact 10 BibTeX entries from `reference.bib` / the previous draft: [1] Lewis et al. 2020, [2] Yang et al. 2026 GroupMemBench, [3] Robertson & Zaragoza 2009, [4] Wang et al. 2022 E5, [5] Cormack et al. 2009 RRF, [6] Chen et al. 2024 Dense X, [7] Sarthi et al. 2024 RAPTOR, [8] Fang et al. 2026 LightMem, [9] Jiménez Gutiérrez et al. 2025 HippoRAG 2, [10] Yang et al. 2025 Qwen3.)*

---
---

# Part II: LaTeX & Figure Reconstruction Instructions (For GPT / Codex)

> **Goal**: Migrate Part I into the instructor-provided NeurIPS 2026 template (`AIAA_4051_report.zip`: `neurips_2026_for_aiaa4051.sty`, `main.tex`, `reference.bib`) and generate 4 publication-grade vector figures (PDF, 300+ DPI / vector text) that fit the 5.5-inch single-column text width cleanly, targeting **7–8 pages of main text** (excluding References and Appendix).

## 1. LaTeX Template & Formatting Rules (`neurips_2026_for_aiaa4051.sty`)

1. **Preamble Setup**:
   - Use `\documentclass{article}` and `\usepackage[empty,final]{neurips_2026_for_aiaa4051}` exactly as in the instructor's `main.tex`.
   - **Do NOT** load `fullpage`, do **NOT** override margins, paper size (`letterpaper`, 5.5 × 9 in text box), or line spacing (10pt/11pt Times).
   - Load standard packages: `booktabs`, `graphicx`, `amsmath`, `amssymb`, `hyperref`, `xcolor`, `microtype`, `multirow`, `array`, `subcaption`.
   - Keep `natbib` default citation style (`\citep{}` / `\citet{}` or numeric `\cite{}` matching `reference.bib`).
2. **Tables (`booktabs` Standard)**:
   - Convert all 6 Markdown tables in Part I into LaTeX `table` environments (`[t]` or `[htbp]`) using `\toprule`, `\midrule`, `\bottomrule` (zero vertical lines `|`).
   - Place table captions **above** tables (NeurIPS convention) and figure captions **below** figures.
   - For wide tables (Table 3: 8 methods × 7 columns; Table 5: Dev ablations; Table 6: Cost breakdown), use `\small` or `\footnotesize` and `\setlength{\tabcolsep}{4pt}` so they fit strictly within `\textwidth` (5.5 in) without overfull `\hbox` warnings.
3. **Page Budget & Appendix**:
   - Main body (Title through Conclusion + Placeholders) must land cleanly within **7–8 pages**.
   - Place `\bibliographystyle{plainnat}` (or `unsrtnat`) and `\bibliography{reference}` immediately after the placeholders.
   - Start `\appendix` on a new page (`\newpage`) containing:
     - **Appendix A**: Detailed offline memory path hyperparameters & the archived individual method diagrams (if desired).
     - **Appendix B**: Complete 32-condition dev table and 4-domain test breakdown (`Finance 161, Healthcare 97, Manufacturing 118, Technology 160`).
     - **Appendix C**: Full verbatim transcripts (question, source message, top-10 IDs, model outputs, judge outputs) for the 6 case studies in Section 6 (sourced from `cases_full_evidence.md`).

## 2. Vector Figure Specifications (Replace the 11 Fragmented Diagrams with 4 High-Impact Figures)

All figures must be exported as **vector PDF** (`.pdf`) using Matplotlib (`rcParams['font.family'] = 'serif'` or clean sans-serif matching NeurIPS, font size 8–9 pt at final 5.5-inch width so text is never tiny or clipped). Use a cohesive colorblind-safe palette:
- **Slate Gray** (`#64748B`): Content-only baselines / base memory paths
- **Deep Teal** (`#0F766E`): Metadata-aware variants (`hybrid-meta`, `+ meta`, gains)
- **Muted Amber/Orange** (`#D97706`): Losses / displacement / offline build overhead
- **Navy** (`#1E293B`): Primary text & accents

### Figure 1 (`fig/failure_taxonomy.pdf`) — Section 3.3
- **Layout**: 1×2 side-by-side panels (`figsize=(5.5, 2.2)`).
- **Left Panel**: Horizontal bar chart of the 38 audited dev failures by primary label (F1–F9):
  - Group F1–F6 (Structural, teal/navy highlight): F5 Temporal (5), F2 Group (3), F4 Reply (3), F3 Opinion (2), F1 Speaker (1), F6 Cross-part. (0) — bracketed as *"Structural: 14/38 (36.8%)"*.
  - F7 Other Retrieval (9, slate), F8 QA Reading/Reasoning (11, amber), F9 Judge Dispute (4, light gray).
- **Right Panel**: Stacked or horizontal bar showing failure stages: Retrieval (14, 36.8%), QA (12, 31.6%), Mixed (8, 21.1%), Evaluation (4, 10.5%).

### Figure 2 (`fig/groupmem_architecture.pdf`) — Section 4
- **Layout**: Single clean, compact vector diagram (TikZ or SVG→PDF, `width=\textwidth`, height ~2.0–2.3 in).
- **Structure (Left to Right)**:
  1. **Input**: Domain Corpus (30k normalized msgs with public metadata) + Public Query (`question` + optional `asking_user_id`).
  2. **Interchangeable Path Box** (split into two clean rows):
     - *Online Paths*: BM25, E5-Dense, Bounded Reply, **Hybrid + Scoped Meta Branch (Pool-Expanding RRF, $k=60$)**.
     - *Offline Memory Paths*: Dense X (Propositions), RAPTOR (Summary Tree), LightMem (Sleep LTM), HippoRAG 2 (PPR Graph) $\rightarrow$ **Source Projection (Top-50) + Fixed-Pool Meta Rerank**.
  3. **Shared Contract**: Top-10 Unique Source Messages (with `[user / channel / timestamp / ...]` headers) $\rightarrow$ **Qwen3-8B Answer** (512 tok) $\rightarrow$ **Qwen3-8B Judge** (256 tok, Gold Answer enters here only).

### Figure 3 (`fig/test_results_and_churn.pdf`) — Section 5.1
- **Layout**: 1×2 side-by-side panels (`figsize=(5.5, 2.6)`).
- **Left Panel**: Horizontal bar chart of Held-Out Test Accuracy (`n=536`, x-axis 0% to 40%) for all 8 frozen methods:
  - BM25 `33.21% (178)`, Hybrid-meta `33.02% (177)` [teal], Dense X+meta `31.16% (167)` [teal], HippoRAG 2+meta `31.16% (167)` [teal], HippoRAG 2 `30.97% (166)`, Hybrid `30.60% (164)`, Dense X `29.10% (156)`, E5 Dense `27.24% (146)`.
- **Right Panel**: Diverging horizontal bar chart of `Hybrid-meta` vs. `Hybrid` question-level gains (teal, right) and losses (amber, left) across the 6 categories, with net $\Delta$ annotated on the far right:
  - Ambiguity: −4 / +10 (net +6)
  - Abstention: −1 / +4 (net +3)
  - Multi-hop: −8 / +10 (net +2)
  - Temporal: −1 / +3 (net +2)
  - Update: −2 / +3 (net +1)
  - User-implicit: −6 / +5 (net −1)

### Figure 4 (`fig/quality_vs_cost.pdf`) — Section 7.1
- **Layout**: 1×2 side-by-side panels (`figsize=(5.5, 2.3)`).
- **Left Panel (Quality vs. Family Compute)**: Scatter plot (log-scale x-axis for total family GPU-hours, y-axis for Held-out Test Accuracy %; for dev-only families RAPTOR/LightMem, plot as hollow markers or annotate dev accuracy clearly in a separate legend/callout):
  - BM25 (~1.66h, 33.21%), E5 Dense (~1.93h, 27.24%), Hybrid-meta (~2.20h test / 13.35h early main, 33.02%), Dense X+meta (8.95h, 31.16%), HippoRAG 2+meta (31.33h, 31.16%). Add a subtle shaded region or annotation showing *"Lightweight Online Pareto Frontier"* vs. *"Heavy Offline LLM Builders"*.
- **Right Panel (102.70 GPU-h Breakdown)**: Horizontal stacked or sorted bar chart of the 5 mutually exclusive stages: Offline Build/Recovery/Export (70.77h, amber), Dev QA & Exploration (15.10h, slate), Frozen Test Runs (10.83h, teal), Baseline 715 Full (3.59h, navy), Pilots/Debug (2.41h, light gray). Mark the 50 GPU-h vertical dashed reference line clearly.

## 3. Final Compilation Checklist for GPT / Codex
- Run `pdflatex` $\rightarrow$ `bibtex` $\rightarrow$ `pdflatex` $\rightarrow$ `pdflatex` with zero undefined references (`??`) and zero overfull `\hbox` > 5pt.
- Verify that the instructor's sample CoT figures (`fig/cot-examples.pdf`, `fig/new-pull-figure-landscape.pdf`) are **NOT** included anywhere in the compiled PDF.
- Verify that `Author Contributions` and `AI Usage Disclosure` remain visible as clean section stubs at the end of the main text before References.