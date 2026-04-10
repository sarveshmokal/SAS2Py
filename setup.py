"""
SAS2Py — Multi-Model SAS to Python Translator

Install in development mode:
    pip install -e .

Install with all dependencies:
    pip install -e ".[all]"
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

# Core dependencies required for the backend API
core_deps = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.1",
    "pydantic>=2.10.0",
    "pydantic-settings>=2.6.0",
    "psycopg2-binary>=2.9.10",
    "pgvector>=0.3.6",
    "torch>=2.6.0",
    "transformers>=4.47.0",
    "sentence-transformers>=3.3.0",
    "accelerate>=1.2.0",
    "peft>=0.18.0",
    "pandas>=2.2.0",
    "numpy>=2.2.0",
    "python-dotenv>=1.0.0",
    "requests>=2.32.0",
    "python-multipart>=0.0.20",
]

# Frontend dependencies
frontend_deps = [
    "streamlit>=1.40.0",
]

# Testing dependencies
test_deps = [
    "pytest>=8.3.0",
    "pytest-asyncio>=0.25.0",
    "httpx>=0.28.0",
]

# Code quality tools
dev_deps = [
    "black>=24.10.0",
    "flake8>=7.1.0",
]

setup(
    name="sas2py",
    version="1.0.0",
    author="Sarvesh Uday Mokal, Swathi Chandrashekargiri, "
           "Kotrashetti Basavraj Chandrashekar, Tanuj Agarwal, Akshata Hate",
    description="AI-powered SAS to Python code translator using fine-tuned LLMs and hybrid RAG",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/SRH-Heidelberg-University-ADSA/SAS2Py",
    packages=find_packages(exclude=["tests", "tests.*", "experiments", "experiments.*"]),
    python_requires=">=3.11",
    install_requires=core_deps,
    extras_require={
        "frontend": frontend_deps,
        "test": test_deps,
        "dev": dev_deps,
        "all": core_deps + frontend_deps + test_deps + dev_deps,
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Software Development :: Code Generators",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    keywords="sas python translation llm rag fine-tuning code-generation",
    project_urls={
        "Bug Tracker": "https://github.com/SRH-Heidelberg-University-ADSA/SAS2Py/issues",
        "Documentation": "https://github.com/SRH-Heidelberg-University-ADSA/SAS2Py/tree/main/docs",
        "Live Demo": "https://sas2py-translator.app.data-lab.site/",
    },
)
