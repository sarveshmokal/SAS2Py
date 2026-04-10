# Project Learnings and Future Scope

## Key Learnings

### 1. Dataset Diversity Matters More Than Size

With only 164 SAS→Python translation pairs, we achieved 100% syntax validity and 62.49% CodeBLEU on the Qwen 1.5B model. The critical factor was not the number of examples but their diversity — covering PROC SQL, PROC SORT, DATA steps, macros, remote execution wrappers, and various SAS-specific constructs. Redundant or repetitive examples inflated the count without improving translation quality.

### 2. Small Models Can Compete With Larger Ones When Fine-Tuned Well

The Qwen2.5-Coder 1.5B model (2.9 GB) outperformed the much larger DeepSeek 6.7B and Llama 3.1 8B on syntax validity despite having 4–5x fewer parameters. This demonstrates that for domain-specific tasks like code translation, a well-tuned small model with the right training data can match or exceed larger models, while requiring significantly fewer compute resources.

### 3. Post-Processing Dramatically Improves Output Quality

The 8-step post-processing pipeline improved syntax validity from ~70% to 95% and CodeBLEU from 0.3058 to 0.3730 (+22%). The most impactful steps were FIM token truncation (removing model artifacts), SAS code leak removal (models sometimes echoed SAS instead of translating), and trailing explanation removal (Llama frequently appended natural language after the code).

### 4. Hybrid RAG Outperforms Vector-Only Retrieval

Combining pgvector cosine similarity search with PostgreSQL full-text search (tsvector) retrieved more relevant examples than either method alone. Vector search captures semantic similarity ("this code does a similar operation"), while full-text search catches exact keyword matches ("both use PROC SQL with GROUP BY"). The deduplication and merge strategy ensures the best examples surface regardless of which method found them.

### 5. Not Every Translation Benefits From RAG

Some SAS constructs are simple enough that RAG examples add noise rather than value. For straightforward translations like `proc sort data=x; by y; run;`, the model already knows the pattern. In these cases, the RAG examples can actually confuse the model by introducing unrelated business logic. A potential improvement is adaptive RAG — only retrieving examples when the similarity score exceeds a higher threshold.

### 6. Industry Exposure as MSc Students

This project provided valuable exposure to enterprise software engineering practices — working with real Deutsche Bank SAS analytics code, understanding production deployment concerns (multi-user thread safety, persistent services, tunneling infrastructure), and experiencing the full ML lifecycle from data acquisition through deployment. The gap between academic exercises and industry-grade systems became clear through challenges like late data delivery, infrastructure connectivity issues, and the need for robust error handling.

---

## Future Scope

### Short-Term Improvements

**Expand RAG Dataset (164 → 1,000+ examples)**
The current 164 examples cover the most common SAS constructs but miss many edge cases. Expanding to 1,000+ diverse examples — particularly for complex macros, nested subqueries, and multi-step DATA operations — would significantly improve retrieval quality and translation accuracy.

**Upgrade Embedding Model**
The current general-purpose `all-mpnet-base-v2` embedding model doesn't understand code structure. Switching to a code-specific model like CodeBERT or UniXcoder would produce embeddings that better capture programming constructs, improving RAG retrieval relevance.

**Improve SAS Macro Resolution**
Complex SAS macros with nested calls, conditional logic, and dynamic variable resolution are not fully handled. Adding a macro pre-processor that expands macros before translation would improve accuracy for enterprise SAS codebases.

### Medium-Term Improvements

**Multi-Block and Whole-File Translation**
Currently, the system translates individual code snippets. Supporting multi-block translation (understanding dependencies between consecutive SAS steps) and whole-file translation would make the tool practical for real migration projects.

**Feedback-Driven Retraining**
The system already collects user feedback (thumbs up/down) linked to each translation via the `feedback` table. This data can be used to identify weak translations and create targeted training examples, closing the feedback loop for continuous model improvement.

**Advanced Retrieval Strategies**
Implement more sophisticated RAG retrieval — for example, retrieving examples based on the AST structure of the SAS code rather than just text similarity. This would find structurally similar code even when variable names and comments are completely different.

### Long-Term Vision

**Multi-Model Ensemble**
Currently, models are hot-swapped (one active at a time). A future version could run multiple models in parallel, compare their outputs, and select the best translation — or combine them using a voting mechanism.

**Batch Migration Mode**
Support translating entire directories of SAS files in one operation, maintaining cross-file dependencies and generating a complete Python project structure.

**Multiple Output Targets**
Extend beyond pandas-based Python to support PySpark, R, and SQL as output targets, making the tool useful for a broader range of migration scenarios.

**Execution Sandboxing**
Add a safe execution environment that runs the generated Python code and compares its output against the original SAS output, providing runtime validation beyond syntax checking.

---

## Project Timeline

| Phase | Period | Key Activities |
|-------|--------|---------------|
| Planning & Research | Nov–Dec 2025 | Literature review, architecture design, dataset specification |
| Data Acquisition | Dec 2025–Jan 2026 | SAS code samples from Deutsche Bank (arrived later than expected) |
| Dataset Curation | Jan 2026 | Manual SAS→Python translation, validation, JSON formatting |
| Model Training | Jan–Feb 2026 | LoRA fine-tuning of 3 models, ~6-7 hyperparameter iterations each |
| System Development | Feb 2026 | Backend, frontend, RAG pipeline, post-processor, deployment |
| Testing & Deployment | Feb–Mar 2026 | Integration testing, Docker deployment, Cloudflare tunneling |
| Documentation | Mar 2026 | Code cleanup, GitHub repository preparation, documentation |
