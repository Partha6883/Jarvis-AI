from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
import bcrypt
from datetime import datetime
import pickle
import random
import re
import os
import json
from google import genai
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

client = MongoClient("mongodb://localhost:27017/")
db = client["jarvis_db"]

users_collection = db["users"]
commands_collection = db["commands"]
context_collection = db["user_context"]
notes_collection = db["user_notes"]

with open(os.path.join(BASE_DIR, "intent_model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

with open(os.path.join(BASE_DIR, "responses.pkl"), "rb") as f:
    responses_map = pickle.load(f)

dataset_path = os.path.join(BASE_DIR, "..", "ml", "dataset.json")

with open(dataset_path, "r", encoding="utf-8") as f:
    dataset = json.load(f)

training_patterns = []
training_intents = []

for item in dataset["intents"]:
    for pattern in item["patterns"]:
        training_patterns.append(pattern)
        training_intents.append(item["tag"])

pattern_vectors = vectorizer.transform(
    [re.sub(r"[^a-z0-9\s]", "", p.lower()) for p in training_patterns]
)

gemini_api_key = os.getenv("GEMINI_API_KEY")
client_ai = genai.Client(api_key=gemini_api_key) if gemini_api_key else None
LLM_MODEL = "gemini-3-flash-preview"


def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text


def get_local_intent(command):
    cleaned = preprocess(command)
    command_vector = vectorizer.transform([cleaned])

    similarities = cosine_similarity(
        command_vector,
        pattern_vectors
    )[0]

    best_index = similarities.argmax()
    best_similarity = similarities[best_index]

    if best_similarity >= 0.55:
        return training_intents[best_index]

    return None


def ask_llm(command, user_name):
    if client_ai is None:
        return "Gemini AI is not configured."

    try:
        response = client_ai.models.generate_content(
            model=LLM_MODEL,
            contents=(
                "You are JARVIS, a helpful personal and student AI assistant. "
                f"The user's name is {user_name}. "
                "Answer the user's question clearly and naturally. "
                "Keep the response concise unless more detail is requested.\n\n"
                f"User question: {command}"
            )
        )

        return response.text

    except Exception:
        return "I am currently unable to generate an AI response."


@app.route("/")
def home():
    return jsonify({
        "message": "JARVIS Backend Running"
    })


@app.route("/register", methods=["POST"])
def register():
    data = request.json

    name = data.get("name")
    email = data.get("email")
    password = data.get("password")

    if not name or not email or not password:
        return jsonify({
            "error": "All fields required"
        }), 400

    if users_collection.find_one({"email": email}):
        return jsonify({
            "error": "User already exists"
        }), 400

    hashed_password = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    )

    users_collection.insert_one({
        "name": name,
        "email": email,
        "password": hashed_password
    })

    return jsonify({
        "message": "User registered successfully"
    })


@app.route("/login", methods=["POST"])
def login():
    data = request.json

    email = data.get("email")
    password = data.get("password")

    user = users_collection.find_one({
        "email": email
    })

    if not user:
        return jsonify({
            "error": "User not found"
        }), 404

    if not bcrypt.checkpw(
        password.encode("utf-8"),
        user["password"]
    ):
        return jsonify({
            "error": "Invalid credentials"
        }), 401

    return jsonify({
        "message": "Login successful"
    })


@app.route("/command", methods=["POST"])
def handle_command():
    data = request.json

    email = data.get("email")
    command = data.get("command")

    if not email or not command:
        return jsonify({
            "error": "Email and command are required"
        }), 400

    user = users_collection.find_one({
        "email": email
    })

    if not user:
        return jsonify({
            "error": "User not found"
        }), 404

    intent = get_local_intent(command)

    previous_context = context_collection.find_one({
        "email": email
    })

    if intent == "project_info":

        response = (
            "This is a full stack AI assistant named JARVIS. "
            "It uses Flask, MongoDB, TF-IDF with Support Vector Machine "
            "for intent classification, browser Speech API for voice "
            "interaction, and a Gemini LLM layer for open-ended questions."
        )

    elif intent == "followup_time":

        if (
            previous_context
            and previous_context.get("last_intent") == "time"
        ):
            response = (
                f"Today's date is "
                f"{datetime.now().strftime('%Y-%m-%d')}"
            )
        else:
            response = "Could you clarify what you mean?"

    elif intent == "add_note":

        note_text = command.lower()

        trigger_words = [
            "add note",
            "save note",
            "create note",
            "write note",
            "remember this",
            "store note",
            "note this",
            "make a note",
            "add a reminder",
            "save a reminder"
        ]

        for word in trigger_words:
            if word in note_text:
                note_text = note_text.replace(
                    word,
                    ""
                ).strip()

        if not note_text:
            response = "Please specify what note you want to add."
        else:
            notes_collection.insert_one({
                "email": email,
                "note": note_text,
                "created_at": datetime.utcnow()
            })

            response = f"Note added: {note_text}"

    elif intent == "view_notes":

        user_notes = list(
            notes_collection.find({
                "email": email
            })
        )

        if not user_notes:
            response = "You have no saved notes."
        else:
            notes_text = ", ".join(
                note["note"]
                for note in user_notes
            )

            response = f"Your notes are: {notes_text}"

    elif intent == "delete_note":

        note_text = command.lower()

        trigger_words = [
            "delete note",
            "remove note",
            "erase note",
            "clear note",
            "delete reminder",
            "remove reminder",
            "erase reminder",
            "clear reminder"
        ]

        for word in trigger_words:
            if word in note_text:
                note_text = note_text.replace(
                    word,
                    ""
                ).strip()

        result = notes_collection.delete_one({
            "email": email,
            "note": note_text
        })

        if result.deleted_count > 0:
            response = "Note deleted successfully."
        else:
            response = "Note not found."

    elif intent in responses_map:

        template = random.choice(
            responses_map[intent]
        )

        response = template.format(
            name=user["name"],
            time=datetime.now().strftime("%H:%M:%S"),
            date=datetime.now().strftime("%Y-%m-%d"),
            day=datetime.now().strftime("%A")
        )

    else:

        response = ask_llm(
            command,
            user["name"]
        )

        intent = "llm"

    context_collection.update_one(
        {"email": email},
        {
            "$set": {
                "last_intent": intent,
                "last_command": command,
                "updated_at": datetime.utcnow()
            }
        },
        upsert=True
    )

    commands_collection.insert_one({
        "email": email,
        "command": command,
        "intent": intent,
        "response": response,
        "timestamp": datetime.utcnow()
    })

    return jsonify({
        "response": response
    })


if __name__ == "__main__":
    app.run(debug=True)