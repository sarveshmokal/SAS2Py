# Competitor Analysis: SAS-to-Python Translation Tools

## Overview

This document analyzes existing approaches for automated SAS-to-Python code translation, identifying their strengths, limitations, and how SAS2Py addresses the gaps in the current landscape.

## 1. SAS2PY (sas2py.com) — Commercial Rule-Based Platform

**Type:** Rule-based parser with optional GenAI

**What it does:**
- Enterprise-grade migration platform supporting Base SAS, DI Studio, Enterprise Guide, Enterprise Miner, and Viya
- Converts SAS to Python, PySpark, Snowpark, SQL for Snowflake, Databricks, BigQuery, Redshift, and Microsoft Fabric
- Includes dependency mapping, visual lineage, data validation, and regression testing
- On-premise deployment option for sensitive environments
- Optional AI assistant (Merlin AI) for interactive code assistance

**Strengths:**
- Most comprehensive commercial solution available
- Full macro expansion into reusable Python functions
- End-to-end migration pipeline with audit trails
- Claims up to 75% cost savings on SAS license retirement

**Limitations:**
- Proprietary and commercial (not open-source)
- Requires enterprise licensing — not accessible for academic or small-scale use
- Rule-based core means unseen SAS patterns may not translate correctly
- No published academic evaluation metrics (CodeBLEU, syntax validity)

**Gap SAS2Py addresses:** Open-source, academic-grade system with published evaluation metrics. Uses fine-tuned LLMs that can generalize to unseen patterns rather than relying solely on predefined rules.

---

## 2. Semantic Designs — Custom Translation Service

**Type:** Parser-based commercial service

**What it does:**
- Custom-configured migration tools with deep language understanding
- Uses compiler-grade SAS parser (SAS Front End) that understands variable types, scoping, and context
- Produces maintainable Python code rather than line-by-line transliteration
- Infers variable types based on usage patterns since SAS lacks explicit type declarations

**Strengths:**
- Compiler-level understanding of SAS semantics
- Type inference for SAS variables (arrays, numbers, strings, records)
- Context-aware translation produces readable, maintainable code
- Demonstrated on production SAS programs (166-line example published)

**Limitations:**
- Commercial service requiring custom engagement per project
- No self-service tool or API available
- Translation quality depends on manual configuration per codebase
- No published quantitative evaluation or benchmarks

**Gap SAS2Py addresses:** Self-service web interface with API. Real-time translation without project-specific configuration. Published evaluation metrics on real Deutsche Bank SAS code.

---

## 3. Reveal Global Consulting — LLM-Based Translation Product

**Type:** LLM-based automated translation

**What it does:**
- LLM-based product for automated SAS-to-Python translation
- Supporting the U.S. Census Bureau's migration of SAS programs to Python
- Debuted at FedCASIC conference (April 2025) and Joint Statistical Meeting (August 2025)
- Designed for scaling automated translation across large codebases

**Strengths:**
- Uses LLMs similar to our approach
- Applied to real government-scale SAS codebases (U.S. Census Bureau)
- Cost-effective compared to manual translation
- Academic presentation at statistical conferences

**Limitations:**
- Product not publicly available (government contract)
- No published technical details on model architecture, training data, or evaluation metrics
- Unknown whether models are fine-tuned specifically for SAS or use general-purpose LLMs
- No open-source component

**Gap SAS2Py addresses:** Fully open-source with published architecture, training methodology, and evaluation results. Three fine-tuned models compared against each other with quantitative metrics.

---

## 4. Brillio (AWS Marketplace) — Cloud-Based GenAI Conversion

**Type:** GenAI-powered cloud service on AWS

**What it does:**
- SAS to Python code conversion powered by GenAI
- Runs on AWS infrastructure (S3, Lambda, AWS Bedrock)
- Classifies SAS code into groups (ETL, EDA, ML, General) before translation
- Maintains functionality during conversion

**Strengths:**
- Cloud-native, scalable architecture
- Code classification before translation (ETL vs. ML vs. General)
- Available on AWS Marketplace for easy deployment
- Leverages AWS Bedrock foundation models

**Limitations:**
- Requires AWS infrastructure and associated costs
- Uses general-purpose foundation models (not fine-tuned for SAS)
- No published evaluation metrics or benchmarks
- Cloud-only — no on-premise option for sensitive banking data
- Code classification may misidentify complex multi-purpose SAS programs

**Gap SAS2Py addresses:** On-premise deployment suitable for banking environments with data sensitivity requirements. Fine-tuned models specifically trained on SAS-Python pairs. Published benchmark results on real banking SAS code.

---

## 5. Azure OpenAI GPT-4 — General-Purpose LLM Approach

**Type:** General-purpose LLM via Azure API

**What it does:**
- Uses GPT-4 through Azure OpenAI for SAS-to-Python conversion
- System message customization to control translation behavior
- Can handle macro variables, data steps, PROC steps, and predict functions
- Supports iterative refinement through natural language instructions

**Strengths:**
- Most capable general-purpose LLM for code understanding
- Natural language control over translation behavior (e.g., "use predict_proba instead of predict")
- No training required — works out of the box
- Handles a wide range of SAS constructs

**Limitations:**
- Requires Azure subscription and API costs per token
- Not fine-tuned for SAS — hallucinations on complex constructs (MERGE with IN=, macro expansion, SAS/CONNECT)
- No built-in RAG for domain-specific examples
- No post-processing pipeline for output cleanup
- Data privacy concerns — code sent to external API
- Microsoft acknowledges "expert review might be necessary for complex SAS programs"

**Gap SAS2Py addresses:** Domain-specific fine-tuning eliminates common hallucinations. Hybrid RAG pipeline provides relevant examples. Eight-step post-processing improves syntax validity from 70% to 95%. On-premise deployment keeps code private.

---

## 6. CodeConvert.ai / CodePorting.ai — Online Converter Tools

**Type:** Web-based AI code converters

**What they do:**
- Free online tools for instant SAS-to-Python conversion
- Support multiple language pairs (not SAS-specific)
- Simple paste-and-convert interface
- Some offer YAML-based customization (CodePorting.ai)

**Strengths:**
- Free and immediately accessible
- No setup required
- Support many programming language pairs

**Limitations:**
- Generic — not specialized for SAS-to-Python
- No domain-specific training or examples
- No evaluation of output quality
- No handling of SAS-specific constructs (library references, informats, macro variables)
- No post-processing or validation
- Code sent to external servers (privacy concerns)
- Quality inconsistent across different SAS constructs

**Gap SAS2Py addresses:** Purpose-built for SAS-to-Python with fine-tuned models. Validated on real banking SAS code. RAG provides domain-specific context. Post-processing ensures syntactic validity.

---

## 7. BeOptimized — Manual Translation Consulting

**Type:** Human consulting service

**What it does:**
- Manual SAS-to-Python translation by expert consultants
- Deep understanding of both SAS and Python ecosystems
- Quality assurance through human review

**Strengths:**
- Highest quality translations from domain experts
- Complete understanding of business logic and context
- Handles any complexity level

**Limitations:**
- Expensive and slow (hours per program)
- Does not scale to large codebases
- Knowledge bottleneck — dependent on individual experts
- No automation or reproducibility

**Gap SAS2Py addresses:** Automated translation in seconds rather than hours. Consistent output quality. Scalable to large codebases. Human review only needed for complex edge cases.

---

## Comparative Summary

| Tool | Type | Open Source | Fine-Tuned | RAG | Post-Processing | Banking Validated | On-Premise |
|------|------|:-----------:|:----------:|:---:|:---------------:|:-----------------:|:----------:|
| SAS2PY (commercial) | Rule-based + GenAI | No | N/A | No | Yes | Unknown | Yes |
| Semantic Designs | Parser-based | No | N/A | No | Yes | Unknown | Yes |
| Reveal Global | LLM-based | No | Unknown | Unknown | Unknown | No (Census) | Unknown |
| Brillio (AWS) | GenAI cloud | No | No | No | Unknown | No | No |
| Azure OpenAI GPT-4 | General LLM | No | No | No | No | No | No |
| CodeConvert.ai | Generic AI | No | No | No | No | No | No |
| BeOptimized | Human | N/A | N/A | N/A | N/A | Unknown | Yes |
| **SAS2Py (Ours)** | **Fine-tuned LLM + RAG** | **Yes** | **Yes (3 models)** | **Yes (Hybrid)** | **Yes (8-step)** | **Yes (Deutsche Bank)** | **Yes** |

## Key Differentiators of SAS2Py

1. **Open-source and reproducible:** Full codebase, training scripts, datasets, and evaluation results publicly available
2. **Domain-specific fine-tuning:** Three LLMs (Qwen 1.5B, DeepSeek 6.7B, Llama 8B) fine-tuned specifically on SAS-Python translation pairs using LoRA
3. **Hybrid RAG pipeline:** Combines pgvector cosine similarity with PostgreSQL full-text search for context-aware translations
4. **Quantitative evaluation:** Published CodeBLEU (62.49%), syntax validity (100%), AST match (80.35%) metrics
5. **Real-world validation:** Tested on 14 production SAS programs from Deutsche Bank AG
6. **On-premise deployment:** Docker-based system suitable for banking environments with data privacy requirements
7. **Post-processing pipeline:** Eight-step pipeline improving syntax validity from 70% to 95%

## Research Gap

No existing tool combines all three: (1) domain-specific LLM fine-tuning, (2) hybrid RAG retrieval, and (3) systematic post-processing for SAS-to-Python translation. SAS2Py is the first open-source system to address this gap with published evaluation on real banking production code.

---

*Last updated: March 2026*
*Author: Swathi Chandrashekargiri, SRH University Heidelberg*
