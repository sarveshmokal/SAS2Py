# Known Limitations

This document lists all known limitations of the SAS2Py system as of the current release. These limitations are documented to help users set correct expectations, assist the Deutsche Bank technical team in planning integration, and guide the next cohort in prioritizing improvements.

------------------------------------------------------------------------

## 1. Dataset Limitations

### Small training dataset

The system was trained on 164 SAS-to-Python translation pairs. While the dataset was curated for diversity, this is a small dataset by ML standards. Consequence: the models may not generalize well to SAS patterns that are not represented in the training data.

### German-specific content

The training data originates from Deutsche Bank and contains German variable names, comments, and business terminology (e.g., Kundenbasis, Produkteinteilung, Wöchentliches Monitoring). Models may perform better on German-language SAS code than on SAS code with English or other language variable names, as the training distribution is skewed toward German.

### No multi-step or multi-file translations

Each training example is a single, self-contained code block. The dataset does not include multi-step workflows where one SAS step depends on the output of a previous step, or whole-file translations with cross-block dependencies.

### No synthetic or augmented data pairs

Only instruction paraphrasing augmentation was used (varying the prompt wording). No synthetic SAS-Python pairs were generated. The Python translations were manually written by team members, limiting scale.

------------------------------------------------------------------------

## 2. Translation Limitations

### Single-block translation only

The system translates one SAS code block at a time. It cannot translate an entire SAS program file that contains multiple steps with dependencies between them. For example, a sequence of DATA step followed by PROC SQL that references the DATA step output must be translated block by block manually.

### Limited SAS construct coverage

Well-supported constructs:
- PROC SQL (SELECT, CREATE TABLE, JOIN, GROUP BY, subqueries)
- PROC SORT
- PROC EXPORT / PROC IMPORT
- DATA steps (SET, MERGE, IF-THEN-ELSE, DO loops)
- SAS macros (%macro, %mend, %let, %if)
- PROC MEANS, PROC FREQ, PROC SUMMARY (basic usage)

Poorly supported or unsupported constructs:
- Complex statistical procedures (PROC GLM, PROC MIXED, PROC LOGISTIC, PROC REG)
- SAS/IML (matrix programming)
- SAS/GRAPH and ODS output
- Hash objects
- PROC TRANSPOSE with complex operations
- SAS formats with deeply nested VALUE statements
- PROC REPORT with complex column definitions
- SAS Connect / RSUBMIT with complex remote execution logic (basic wrappers are stripped, but complex remote logic is not translated)

### SAS macro limitations

Simple macro definitions are translated correctly. However, the system does not fully resolve:
- Nested macro calls (%macro calling another %macro)
- Dynamic macro variable resolution at runtime
- Macros with conditional compilation (%if/%then inside macro definitions)
- The SAS macro processor's two-pass compilation model

### No SAS-specific semantic understanding

The system does not understand SAS-specific computational semantics:
- The Program Data Vector (PDV) model (how SAS processes observations)
- RETAIN statement behavior (variable persistence across observations)
- BY-group processing (FIRST. and LAST. variables)
- Automatic variables (_N_, _ERROR_, _INFILE_)
- SAS date value system (SAS dates are days since 1960-01-01)
- Missing value handling (SAS treats missing values differently from Python NaN)

These constructs may be translated syntactically but the generated Python may not produce identical results to the original SAS code.

### DeepSeek PySpark bias

The DeepSeek Coder 6.7B model has a pre-training bias toward PySpark code. Despite the force_pandas mitigation (prepending an instruction to use only pandas), the model occasionally generates PySpark imports or SparkSession calls instead of pandas operations.

------------------------------------------------------------------------

## 3. Model Limitations

### No execution validation

The system checks Python syntax validity (AST parsing) but does not execute the generated code. There is no guarantee that syntactically valid code produces correct output. A translation may parse correctly but produce different results than the original SAS code.

### Hallucination and fabrication

Like all LLMs, the models may generate plausible-looking but incorrect code. Common patterns:
- Inventing column names that do not exist in the referenced dataset
- Adding unnecessary import statements
- Generating code for a different but similar-looking operation
- Truncating long translations mid-statement

### Context window limitation

All models use a maximum context window of 4096 tokens (input + output). Very long SAS programs may be truncated, resulting in incomplete translations. The RAG examples consume part of this window, leaving less space for long inputs.

### Single model at a time

Only one model is loaded on the GPU at a time. Model switching requires unloading the current model and loading the new one, which takes 5-15 seconds depending on model size. During this time, translations are blocked for all users.

### No model ensembling

The three models cannot be combined to produce a consensus translation. Each model generates independently, and there is no mechanism to compare or merge outputs across models automatically.

------------------------------------------------------------------------

## 4. RAG Limitations

### Small retrieval corpus

The RAG database contains 164 examples. For common SAS patterns this provides useful context, but for unusual or complex constructs, no relevant example may be retrieved.

### General-purpose embedding model

The embedding model (all-mpnet-base-v2) is a general-purpose sentence transformer, not a code-specific model. It understands natural language similarity but does not capture code structure well. Two SAS programs that perform the same operation with different syntax may not be recognized as similar.

### Fixed retrieval strategy

The system always retrieves 2-3 RAG examples regardless of the query complexity. Simple translations may receive irrelevant examples that add noise, while complex translations may need more context than 2-3 examples provide. There is no adaptive retrieval based on query difficulty.

### No negative example filtering

The RAG pipeline does not filter out poor-quality or misleading examples. If the database contains an incorrect translation pair, it may be retrieved and influence the model's output.

------------------------------------------------------------------------

## 5. Infrastructure Limitations

### No persistent tunnel

The production deployment uses Cloudflare quick tunnels, which generate a new URL on every restart. This requires manually updating the frontend container's SAS2PY_API environment variable in Portainer after every backend restart.

### Single server, single GPU

The system runs on a single server with one GPU. There is no load balancing, failover, or horizontal scaling. If the server goes down, the service is unavailable.

### No authentication

The API has no authentication or authorization. Anyone with the URL can submit SAS code for translation, switch models, and access system statistics. This is acceptable for a university PoC but would need to be addressed for production use.

### No rate limiting

There is no rate limiting on the API. A single user could monopolize the GPU with repeated translation requests, blocking other users.

### No HTTPS on backend

The backend API serves HTTP only. HTTPS is handled by the Cloudflare tunnel for external access, but internal communication between the frontend Docker container and the backend is unencrypted.

### Process persistence

The backend must be started manually after server restarts. There is no systemd service, cron job, or container orchestration to automatically restart the backend.

------------------------------------------------------------------------

## 6. Evaluation Limitations

### Small test set

Evaluation is performed on 20 held-out test examples. This is too small for statistically significant claims about translation quality. Results may vary significantly with different test examples.

### No runtime correctness testing

CodeBLEU, syntax validity, and AST match measure code similarity, not correctness. Two programs can have high CodeBLEU similarity but produce different outputs. True functional correctness would require executing both the SAS and Python code and comparing results.

### No human evaluation at scale

Human evaluation was limited to the team members reviewing generated translations. No formal human evaluation study with independent raters was conducted.

### Reproducibility variance

GPU training is not fully deterministic. Results may vary by 1-5% across runs on the same hardware, and more on different hardware. See docs/REPRODUCIBILITY.md for details.

------------------------------------------------------------------------

## 7. Scope Limitations

### Python output only

The system only generates pandas-based Python code. It does not support alternative targets such as PySpark, R, SQL, or other languages.

### No batch processing

Users must submit one code block at a time through the web interface. There is no batch mode for migrating multiple files or an entire SAS codebase in one operation.

### No version control integration

The system does not integrate with Git, CI/CD pipelines, or code review tools. Generated translations must be manually copied and committed.

### No feedback loop closed

User feedback (thumbs up/down) is collected and stored in PostgreSQL but is not yet used for model improvement. The feedback-driven retraining pipeline is planned but not implemented.

------------------------------------------------------------------------

## Addressing These Limitations

See docs/LEARNINGS.md for the planned future improvements that address many of these limitations, including:
- Expanding the dataset to 1,000+ examples
- Upgrading to a code-specific embedding model
- Adding execution sandboxing for runtime validation
- Supporting multi-block and whole-file translation
- Implementing feedback-driven retraining
- Adding batch migration mode

------------------------------------------------------------------------
