# 🧠 Siva Word GPT

### A Personal AI Chatbot Powered by a Custom Word-Level Transformer

Siva Word GPT is a personal AI chatbot developed using Python and PyTorch. It combines a custom Transformer language model with a personal knowledge retrieval system to answer questions about stored personal information.

The project demonstrates how a small GPT-style Transformer can be built and trained from scratch.

##  Features

- **Custom Transformer:** Word-level GPT architecture built using PyTorch.
- **Personal Knowledge Retrieval:** Retrieves answers from a structured personal Q&A dataset.
- **Hybrid Chat System:** Combines retrieval and Transformer text generation.
- **Streamlit Interface:** Interactive chatbot interface.
- **Custom Tokenizer:** Converts text into word-level token IDs.
- **Model Training:** Supports training a Transformer from scratch.
- **Accuracy Testing:** Includes a script to evaluate retrieval performance.

##  Architecture

The project contains the following components:

1. **Dataset:** Stores personal question-and-answer records.
2. **Tokenizer:** Converts words into numerical token IDs.
3. **Transformer:** Learns word relationships and generates text.
4. **Retrieval System:** Finds relevant answers from stored knowledge.
5. **Hybrid Chat:** Controls answer selection.
6. **Streamlit App:** Provides the user interface.

##  Technologies Used

- Python
- PyTorch
- Streamlit
- JSON
- Regular Expressions
- SequenceMatcher

##  Project Structure

```text
Siva-Word-GPT/
│
├── siva_app.py
├── hybrid_chat.py
├── model_architecture.py
├── model_architecture_v1_backup.py
│
├── train_model_v2.py
├── build_tokenizer.py
├── create_dataset.py
│
├── chat.py
├── test_model_v2.py
├── test_architecture_v2.py
├── test_retrieval_accuracy.py
├── check_sequences.py
├── inspect_training.py
│
├── siva_word_config.json
├── siva_word_config_v2.json
│
├── .gitignore
└── README.md
```

##  Model Configuration

| Parameter | Value |
|---|---:|
| Model Type | Word-Level Transformer |
| Embedding Dimension | 128 |
| Attention Heads | 4 |
| Transformer Layers | 4 |
| Block Size | 64 |
| Vocabulary Size | 288 |
| Parameters | Approximately 874K |
| Pretrained Weights | No |
| Training Framework | PyTorch |

##  Retrieval Test Results

The initial retrieval evaluation produced:

| Metric | Result |
|---|---:|
| Total Questions | 148 |
| Correct Answers | 148 |
| Incorrect Answers | 0 |
| Not Found | 0 |
| Retrieval Accuracy | **100%** |

**Note:** This result is based on testing the original dataset questions. It does not represent accuracy on unseen questions or differently worded questions.

##  Installation

Clone the repository:

```bash
git clone https://github.com/sivacodes-dev/Siva-Word-GPT.git
```

Navigate into the project:

```bash
cd Siva-Word-GPT
```

Create a virtual environment:

```bash
python -m venv siva_env
```

Activate it on Windows:

```powershell
siva_env\Scripts\activate
```

Install dependencies:

```bash
pip install torch streamlit
```

## ▶️ Run the Application

```bash
streamlit run siva_app.py
```

Open the local application:

```text
http://localhost:8501
```

##  Testing

Test the Transformer:

```bash
python test_model_v2.py
```

Test retrieval performance:

```bash
python test_retrieval_accuracy.py
```

##  Privacy

Personal datasets, trained model weights, tokenizer files, and local environment files are excluded from this GitHub repository through `.gitignore`.

The repository does not contain all files required to run the complete trained model. These files must be provided locally.

##  Project Goal

The goal of Siva Word GPT is to understand the fundamentals of GPT architecture, build a Transformer language model from scratch, and combine it with a knowledge retrieval system to create a personal AI assistant.

##  Developer

**Sivashanmuganathan V**

- GitHub: [@sivacodes-dev](https://github.com/sivacodes-dev)
- Project: Siva Word GPT

---
