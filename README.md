# J.A.R.V.I.S. – Intelligent AI-Based Personal and Student Productivity Assistant

J.A.R.V.I.S. is an AI-powered personal and student productivity assistant designed to help users manage everyday tasks, organize academic activities, and interact with an intelligent conversational assistant.

The project combines Natural Language Processing, a generative AI model, a Flask backend, and a web-based frontend to provide an interactive productivity experience.

## Features

- **AI Chat Assistant:** Answers questions and supports natural conversations.
- **Voice Interaction:** Supports speech recognition and text-to-speech through the browser.
- **User Authentication:** Registration and login functionality.
- **Conversational Memory:** Maintains recent conversation context.
- **Student Profile:** Stores student-related information for personalized assistance.
- **Notes Management:** Supports creating, viewing, and deleting notes.
- **Assignment Management:** Helps organize and manage academic assignments.
- **Study Planner:** Generates AI-assisted study plans.
- **MongoDB Integration:** Stores user information, notes, assignments, conversations, and study plans.

## Technologies Used

| Component | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, Flask |
| Database | MongoDB |
| Machine Learning | Scikit-learn, TF-IDF, Linear SVM |
| Generative AI | NVIDIA API |
| AI Model | GLM-5.3-Flash |
| API Integration | OpenAI-compatible Python SDK |
| Voice Features | Browser Speech Recognition and Speech Synthesis |

## Project Structure

```text
jarvis-ai/
│
├── backend/
│   ├── app.py
│   ├── app_conversational_memory.py
│   ├── app_assign.py
│   ├── app_std_profile.py
│   ├── app_study.py
│   ├── app_tool_calling.py
│   ├── intent_model.pkl
│   ├── vectorizer.pkl
│   └── responses.pkl
│
├── frontend/
│   ├── index.html
│   ├── dashboard.html
│   ├── style.css
│   └── script.js
│
├── ml/
│   └── dataset.json
│
├── .gitignore
└── README.md
```

*The structure above describes the main project files; additional files may be present.*

## AI Integration

J.A.R.V.I.S. uses the NVIDIA API with the GLM-5.3-Flash model for generative AI functionality.

- API Provider: NVIDIA
- Model: `z-ai/glm-5.3-flash`
- API Endpoint: `https://integrate.api.nvidia.com/v1`

The API is used for conversational responses and AI-assisted study-plan generation.

The API key is loaded through an environment variable rather than being stored directly in the source code.

## Database

MongoDB is used to store application data, including:

- User accounts
- Conversation context
- User notes
- Student profiles
- Assignments
- Study plans

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd jarvis-ai
```

### 2. Set up the Python environment

```bash
cd backend
python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

Install the Python packages required by the project.

```bash
pip install flask pymongo openai scikit-learn
```

Install any additional dependencies required by your backend files.

### 4. Configure the NVIDIA API key

In PowerShell:

```powershell
$env:NVIDIA_API_KEY = "YOUR_NVIDIA_API_KEY"
```

Generate your API key through the [NVIDIA API Catalog](https://build.nvidia.com/).

**Important:** Never publish your actual API key on GitHub.

### 5. Start MongoDB

Make sure MongoDB is installed and running locally.

The application uses:

```text
mongodb://localhost:27017/
```

Database:

```text
jarvis_db
```

### 6. Run the Flask backend

```powershell
py app_conversational_memory.py
```

### 7. Open the frontend

Open the frontend login page (`frontend/index.html`) in your browser and use the application.

Ensure the frontend API base URL matches the address and port used by your Flask backend.

## Security

- API keys should be stored in environment variables.
- Virtual environments should not be uploaded to GitHub.
- Local configuration files containing secrets should be excluded using `.gitignore`.

## Future Enhancements

- Improved AI-based task automation.
- More advanced voice interaction.
- Better personalized recommendations.
- Calendar and reminder integration.
- Enhanced mobile responsiveness.
- Additional student productivity features.

## Project Goal

The goal of J.A.R.V.I.S. is to build an intelligent assistant that combines conversational AI, machine learning, and productivity tools into a single application to support personal and academic activities.