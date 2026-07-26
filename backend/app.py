from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
import bcrypt
from datetime import datetime
import pickle
import random
import re

app = Flask(__name__)
CORS(app)

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")
db = client["jarvis_db"]
users_collection = db["users"]
commands_collection = db["commands"]
context_collection = db["user_context"]
notes_collection = db["user_notes"]

# Load ML model
with open("intent_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("responses.pkl", "rb") as f:
    responses_map = pickle.load(f)

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

user_context = {}

@app.route("/")
def home():
    return jsonify({"message": "JARVIS Backend Running "})


#  REGISTER
@app.route("/register", methods=["POST"])
def register():
    data = request.json
    name = data.get("name")
    email = data.get("email")
    password = data.get("password")

    if not name or not email or not password:
        return jsonify({"error": "All fields required"}), 400

    if users_collection.find_one({"email": email}):
        return jsonify({"error": "User already exists"}), 400

    hashed_password = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())

    users_collection.insert_one({
        "name": name,
        "email": email,
        "password": hashed_password
    })

    return jsonify({"message": "User registered successfully "})


# LOGIN
@app.route("/login", methods=["POST"])
def login():
    data = request.json
    email = data.get("email")
    password = data.get("password")

    user = users_collection.find_one({"email": email})
    if not user:
        return jsonify({"error": "User not found"}), 404

    if not bcrypt.checkpw(password.encode("utf-8"), user["password"]):
        return jsonify({"error": "Invalid credentials"}), 401

    return jsonify({"message": "Login successful "})


# COMMAND
@app.route("/command", methods=["POST"])
def handle_command():
    data = request.json
    email = data.get("email")
    command = data.get("command")

    user = users_collection.find_one({"email": email})
    if not user:
        return jsonify({"error": "User not found"}), 404

    cleaned = preprocess(command)
    X = vectorizer.transform([cleaned])
    intent = str(model.predict(X)[0])

    # Fetch previous context BEFORE updating
    previous_context = context_collection.find_one({"email": email})

    # INTENT HANDLING BLOCK
    if intent == "project_info":
        response = (
            "This is a full stack AI assistant named Jarvis. "
            "It uses Flask as backend, MongoDB for database storage, "
            "TF-IDF with Support Vector Machine for intent classification, "
            "and browser Speech API for voice input and output. "
            "Currently, it supports 18 structured intents, persistent memory, "
            "voice switching, and task management features."
        )

    elif intent == "followup_time":
        if previous_context and previous_context.get("last_intent") == "time":
            response = f"Today's date is {datetime.now().strftime('%Y-%m-%d')}"
        else:
            response = "Could you clarify what you mean?"

    elif intent == "add_note":
        note_text = command.lower()

        trigger_words = [
            "add note", "save note", "create note", "write note",
            "remember this", "store note", "note this",
            "make a note", "add a reminder", "save a reminder"
        ]

        for word in trigger_words:
            if word in note_text:
                note_text = note_text.replace(word, "").strip()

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
        user_notes = list(notes_collection.find({"email": email}))

        if not user_notes:
            response = "You have no saved notes."
        else:
            notes_text = ", ".join([note["note"] for note in user_notes])
            response = f"Your notes are: {notes_text}"

    elif intent == "delete_note":
        note_text = command.lower()

        trigger_words = [
            "delete note", "remove note", "erase note", "clear note",
            "delete reminder", "remove reminder", "erase reminder", "clear reminder"
        ]

        for word in trigger_words:
            if word in note_text:
                note_text = note_text.replace(word, "").strip()

        result = notes_collection.delete_one({
            "email": email,
            "note": note_text
        })

        if result.deleted_count > 0:
            response = "Note deleted successfully."
        else:
            response = "Note not found."

    elif intent in responses_map:
        template = random.choice(responses_map[intent])
        response = template.format(
            name=user["name"],
            time=datetime.now().strftime('%H:%M:%S'),
            date=datetime.now().strftime('%Y-%m-%d'),
            day=datetime.now().strftime('%A')
        )

    else:
        response = "I did not understand that."

    # UPDATE CONTEXT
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

    # STORE COMMAND HISTORY
    commands_collection.insert_one({
        "email": email,
        "command": command,
        "response": response,
        "timestamp": datetime.utcnow()
    })

    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)