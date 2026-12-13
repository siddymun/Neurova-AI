
# Neurova AI

### AI Voice Assistant with Web Interface, Deep Learning and Data Mining

Neurova AI is an intelligent conversational assistant that combines Natural Language Processing (NLP), Deep Learning, Machine Learning, and Generative AI within an interactive web interface.

## Features

- Interactive AI chat interface
- Voice input and speech-to-text recognition
- Feedforward Neural Network (FNN)
- Long Short-Term Memory (LSTM)
- Intent classification and confidence scores
- FNN and LSTM comparison
- Classical machine learning model comparison
- Hyperparameter tuning
- Model performance visualization
- Qwen conversational AI integration
- Conversation history
- Customized dark-themed interface

## Technologies Used

- Python
- PyTorch
- Scikit-learn
- Streamlit
- Pandas and NumPy
- Matplotlib and Seaborn
- SpeechRecognition
- Ollama and Qwen 2.5
- HTML and CSS
- Git and GitHub

## Model Architecture

### Feedforward Neural Network (FNN)

The FNN converts text into numerical features using TF-IDF and classifies user intentions through fully connected neural network layers.

### Long Short-Term Memory (LSTM)

The LSTM processes sequential text using tokenization, word embeddings, and recurrent neural network layers to identify user intentions.

### Qwen Conversational AI

Qwen 2.5 generates natural language responses through a locally running Ollama server.

## Intent Categories

- Greeting
- Exit
- Thanks
- Help
- Save Note
- Set Reminder
- Ask Question

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/siddymun/Neurova-AI.git
cd Neurova-AI
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Install Ollama

Download Ollama from:

https://ollama.com/download

Download the Qwen model:

```bash
ollama pull qwen2.5:0.5b
```

Ensure Ollama is running before using Qwen Chat.

### 5. Run the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

## Application Modes

- FNN: Intent classification using FNN.
- LSTM: Intent classification using LSTM.
- Compare Both: Compare predictions from both models.
- Qwen Chat: Natural conversational AI responses.

## Limitations

- Live internet information is not currently supported.
- Speech recognition may require an internet connection.
- Note and reminder intents are recognized but full task automation is not implemented.

## Future Scope

- Text-to-speech responses
- Real-time web search
- Weather API integration
- Automated reminders and note management
- Unified intent classification and conversational AI

## Project Purpose

This project was developed for academic purposes to demonstrate the practical application of Python, Artificial Intelligence, Machine Learning, Deep Learning, and Natural Language Processing.
