# AI-Powered Airflow Assistant

## Overview

This project is a Retrieval-Augmented Generation (RAG) application built using Python, Gemini API, ChromaDB, Sentence Transformers, and Streamlit.

The application allows users to ask questions about Apache Airflow documentation and generate Airflow DAG code using natural language prompts.

## Features

* Ask questions about Apache Airflow
* Generate Airflow DAGs
* Semantic search using vector embeddings
* ChromaDB vector database
* Gemini-powered responses
* Streamlit web interface

## Technology Stack

* Python
* Streamlit
* Gemini API
* ChromaDB
* Sentence Transformers
* PyPDF

## Project Workflow

PDF → Chunking → Embeddings → ChromaDB → Retrieval → Gemini → Answer

## Example Questions

* What is Apache Airflow?
* What are the advantages of Airflow?
* What are the limitations of Airflow?
* Create an Airflow DAG with extract, transform and load tasks.

## How to Run

1. Install dependencies:

pip install -r requirements.txt

2. Create vectors:

python create_vectors.py

3. Start the application:

streamlit run app.py
