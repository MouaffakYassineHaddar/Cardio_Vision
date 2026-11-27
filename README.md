# CardioVision AI

**An Explainable Multi-Agent AI Assistant for ECG Analysis**

CardioVision AI is a research prototype designed to assist with ECG analysis by combining signal-processing tools, deep learning, Retrieval-Augmented Generation (RAG), and a multi-agent architecture.

The system provides an interactive Streamlit interface for ECG-related questions and clinical case exploration. It retrieves information from medical guidelines and clinical cases to generate evidence-informed responses.

> **Disclaimer:** CardioVision AI is an academic research prototype. It is not a medical device and must not be used as a substitute for professional medical diagnosis or clinical decision-making.

## Key Features

- **Multi-agent architecture:** Specialized agents collaborate to analyze requests and produce structured responses.
- **Medical RAG:** Retrieval from medical guidelines and ECG clinical cases.
- **ECG signal analysis:** Feature extraction and rule-based analysis of ECG signal measurements.
- **ECG image classification:** A fine-tuned InceptionV3 model for multi-label ECG image classification.
- **Clinical case exploration:** Retrieval and analysis of relevant clinical examples.
- **Conversation memory:** Supports follow-up questions using previous consultation context.
- **Explainable responses:** Combines retrieved evidence, extracted measurements, and generated explanations.

## System Architecture

The project uses LangGraph to coordinate specialized agents:

- **Clinical Agent:** Coordinates clinical reasoning and analysis.
- **Literature Agent:** Retrieves relevant information from the medical knowledge base using RAG.
- **Signal Agent:** Analyzes ECG signal measurements using dedicated tools.
- **Code Agent:** Handles code-related analysis tasks.
- **Web Agent:** Supports web-based information retrieval.
- **Synthesizer Agent:** Combines the agents' outputs into a structured response.
- **Critic Agent:** Reviews and evaluates generated responses.

The orchestrator manages the execution flow, including parallel and sequential agent operations.

## ECG Image Classification

The image-classification component uses a fine-tuned **InceptionV3** model for multi-label ECG image classification.

The implementation is based on the [PhysioNet Challenge 2024 DSAIL repository](https://github.com/physionetchallenges/python-example-2024).

The model predicts the following classes:

- NORM
- Acute MI
- Old MI
- STTC
- CD
- HYP
- PAC
- PVC
- AFIB/AFL
- TACHY
- BRADY

The model outputs are predictions and should not be interpreted as calibrated clinical probabilities or definitive diagnoses.

**Note:** ECG image classification and CSV-based signal analysis are separate components. The CSV signal-analysis workflow extracts measurements and applies rules; it does not run the InceptionV3 image classifier.

## Retrieval-Augmented Generation (RAG)

The RAG component uses a medical knowledge base containing:

- Medical guidelines, including ESC/AHA-related resources.
- ECG clinical cases, including resources based on the PTB-XL dataset.

The retrieval system uses vector databases and embedding models to find relevant evidence for the agents.

Retrieved information is provided to the language models to support evidence-informed responses.

## Language Models

The application supports language models through external providers.

The NVIDIA model is configured through `NVIDIA_PRIMARY_MODEL`, with the default:

`nvidia/nemotron-3-super-120b-a12b`

The configuration can be adjusted locally. Groq models are also supported where configured.

API credentials must be provided through environment variables or local secret configuration. **Never publish API keys or private credentials.**

## Technologies

- **Programming:** Python
- **Interface:** Streamlit
- **Multi-agent orchestration:** LangGraph
- **RAG and vector storage:** ChromaDB
- **Deep Learning:** PyTorch, TensorFlow/Keras
- **Computer Vision:** InceptionV3
- **Language Models:** NVIDIA NIM, Groq
- **Medical data:** PTB-XL and medical ECG resources

## Project Structure

```text
cardio_vision_ai/
├── agents/
├── memory/
├── orchestrator/
├── rag/
├── tools/
├── evaluation/
├── scripts/
├── app.py
├── streamlit_app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/cardio-vision-ai.git
cd cardio-vision-ai
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and add the API credentials required by your local configuration.

Do not commit `.env` or any file containing secrets.

### 5. Run the application

Check the project's Streamlit entry point and launch it. For example:

```bash
streamlit run app.py
```

## Evaluation

The project includes evaluation resources and scripts to assess agent responses and RAG-based retrieval.

Evaluation data and results should be interpreted in the context of an academic prototype. They do not establish clinical validity or safety.

## Limitations

- Generated responses may contain errors or incomplete information.
- Model predictions are not definitive medical diagnoses.
- Results depend on the quality and coverage of the available knowledge base.
- Clinical use requires independent validation by qualified medical professionals.

## Acknowledgements

- [PhysioNet Challenge 2024 – DSAIL](https://github.com/physionetchallenges/python-example-2024)
- PTB-XL ECG dataset and related research resources.
- Medical guideline resources used in the research knowledge base.

## Project Status

Academic research project — under development.