# Research

## Related Papers

Key papers that informed the design and development of SAS2Py.

### Code Translation and Migration

| Paper | Year | Relevance to SAS2Py |
|-------|------|---------------------|
| [Codex: Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (Chen et al., OpenAI) | 2021 | Foundation for using LLMs for code generation. Demonstrated that fine-tuned models can generate functionally correct code. Informed our decision to use fine-tuned LLMs rather than rule-based translation. |
| [CodeBLEU: a Method for Automatic Evaluation of Code Synthesis](https://arxiv.org/abs/2009.10297) (Ren et al.) | 2020 | The evaluation metric we use to measure translation quality. Combines BLEU, weighted BLEU, syntax match, and dataflow match for code-specific evaluation. |
| [StarCoder: May the Source Be with You!](https://arxiv.org/abs/2305.06161) (Li et al., BigCode) | 2023 | Large-scale code LLM training insights. Informed our understanding of how pre-training data (including PySpark) creates biases that fine-tuning must overcome (our DeepSeek PySpark issue). |
| [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al.) | 2021 | The fine-tuning method used for all three models. Showed that low-rank adapter matrices can match full fine-tuning at a fraction of the compute cost. |

### Retrieval-Augmented Generation

| Paper | Year | Relevance to SAS2Py |
|-------|------|---------------------|
| [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (Lewis et al., Meta) | 2020 | Foundation for our RAG pipeline. Demonstrated that combining retrieval with generation improves factual accuracy — we applied this to code translation. |
| [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084) (Reimers & Gurevych) | 2019 | The embedding approach we use (all-mpnet-base-v2) for vector similarity search in the RAG pipeline. |

### SAS to Python Migration (Domain-Specific)

| Paper / Resource | Year | Relevance |
|-----------------|------|-----------|
| [SAS to Python: A Comparison of Programming Frameworks](https://support.sas.com/content/dam/SAS/support/en/sas-global-forum-proceedings/2019/3105-2019.pdf) (SAS Global Forum) | 2019 | Documents the mapping between SAS and Python/pandas constructs. Used as reference for our dataset creation and validation. |

> **To add papers:** Place PDF files in `research/related_papers/` and update this table.

---

## Competitor Analysis

Existing tools and approaches for SAS-to-Python code translation, and how SAS2Py compares.

### Commercial Tools

| Tool | Approach | Pros | Cons | How SAS2Py Differs |
|------|----------|------|------|---------------------|
| **SAS CodeConverter** (SAS Institute) | Rule-based transpilation | Official SAS product, handles SAS-specific semantics | Limited to SAS ecosystem, not open-source, expensive licensing | We use AI (LLMs) which can handle non-standard code patterns and German variable names |
| **SPROCKET** (World Programming) | Rule-based with manual review | Handles complex SAS programs | Requires manual intervention, proprietary | Our system is fully automated with user feedback loop |

### Open-Source / Academic

| Tool | Approach | Pros | Cons | How SAS2Py Differs |
|------|----------|------|------|---------------------|
| **ChatGPT / GPT-4** (general prompting) | Zero-shot LLM prompting | No training needed, handles many languages | No SAS-specific fine-tuning, no RAG context, inconsistent output format, no post-processing | We fine-tune specifically for SAS→Python with RAG examples from real Deutsche Bank code |
| **saspy** (SAS Institute) | Python interface to SAS | Runs SAS from Python | Not actual translation — still requires SAS runtime | We generate pure Python that runs independently |
| **pandas equivalents** (community) | Manual mapping guides | Well-documented patterns | Not automated, requires manual rewriting | We automate the translation with AI |

### Academic Research

| Project | Approach | How SAS2Py Differs |
|---------|----------|---------------------|
| Rule-based transpilers | AST parsing → pattern matching → code generation | Our LLM approach handles non-standard code, comments, and variable naming conventions that rule-based systems miss |
| General code translation (TransCoder, CodeT5) | Unsupervised or supervised translation between programming languages | These focus on common languages (Java↔Python, C++↔Python). No existing model specifically targets SAS→Python |

### SAS2Py's Unique Contributions

1. **Domain-specific fine-tuning:** Three models specifically fine-tuned on real-world SAS analytics code from Deutsche Bank
2. **Hybrid RAG:** Combines vector similarity + full-text search for better retrieval than vector-only approaches
3. **8-step post-processing:** Addresses LLM-specific issues (FIM tokens, SAS code leaks, prompt echoes) that no competitor handles
4. **Multi-model hot-swapping:** Users can switch between 3 models at runtime based on their needs
5. **Enterprise SAS patterns:** Handles German variable names, rsubmit wrappers, macro definitions, and Deutsche Bank-specific constructs

> **To add research:** Place PDF files in `research/related_papers/` and update this document.
