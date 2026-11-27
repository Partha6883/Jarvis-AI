from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
import bcrypt
from datetime import datetime, timedelta
from bson import ObjectId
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
profiles_collection = db["student_profiles"]
assignments_collection = db["assignments"]
study_plans_collection = db["study_plans"]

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
LLM_MODEL = "gemini-3.7-flash"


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


def ask_llm(command, user_name, profile=None, email=None):
    if client_ai is None:
        return "Gemini AI is not configured."

    # These functions are exposed to Gemini as tools. Each function is scoped
    # to the authenticated user's email from the Flask request, not model input.
    def add_note(note: str):
        note = str(note).strip()
        if not note:
            return {"success": False, "message": "The note cannot be empty."}
        notes_collection.insert_one({
            "email": email,
            "note": note,
            "created_at": datetime.utcnow()
        })
        return {"success": True, "message": f"Note saved: {note}"}

    def list_notes():
        notes = list(notes_collection.find({"email": email}).sort("created_at", -1).limit(50))
        return {
            "notes": [item.get("note", "") for item in notes],
            "count": len(notes)
        }

    def delete_note(note: str):
        note = str(note).strip()
        if not note:
            return {"success": False, "message": "Specify which note to delete."}
        result = notes_collection.delete_one({
            "email": email,
            "note": {"$regex": f"^{re.escape(note)}$", "$options": "i"}
        })
        return {
            "success": bool(result.deleted_count),
            "message": "Note deleted." if result.deleted_count else "No exact matching note was found."
        }

    def add_assignment(title: str, subject: str = "General", due_date: str = ""):
        title = str(title).strip()
        subject = str(subject or "General").strip() or "General"
        if not title:
            return {"success": False, "message": "Assignment title is required."}
        parsed_due = None
        if str(due_date).strip():
            parsed_due = parse_due_date(str(due_date))
            if parsed_due is None:
                return {"success": False, "message": "Use a due date such as today, tomorrow, Friday, or YYYY-MM-DD."}
        assignments_collection.insert_one({
            "email": email,
            "title": title,
            "subject": subject,
            "description": "",
            "due_date": parsed_due,
            "completed": False,
            "created_at": datetime.utcnow(),
            "completed_at": None
        })
        return {
            "success": True,
            "message": f'Assignment "{title}" saved.',
            "due_date": parsed_due.strftime("%Y-%m-%d") if parsed_due else None
        }

    def list_assignments(status: str = "all"):
        status = str(status or "all").lower().strip()
        allowed = {"all", "pending", "completed", "overdue"}
        if status not in allowed:
            return {"success": False, "message": "Status must be all, pending, completed, or overdue."}
        items = list(assignments_collection.find({"email": email}).sort("due_date", 1).limit(100))
        results = []
        for item in items:
            current_status = assignment_status(item)
            if status != "all" and current_status != status:
                continue
            results.append({
                "title": item.get("title", ""),
                "subject": item.get("subject", "General"),
                "due_date": item["due_date"].strftime("%Y-%m-%d") if item.get("due_date") else None,
                "status": current_status
            })
        return {"assignments": results, "count": len(results)}

    def complete_assignment(title: str):
        title = str(title).strip()
        if not title:
            return {"success": False, "message": "Assignment title is required."}
        item = assignments_collection.find_one({
            "email": email,
            "title": {"$regex": f"^{re.escape(title)}$", "$options": "i"},
            "completed": {"$ne": True}
        })
        if not item:
            return {"success": False, "message": f'No pending assignment exactly matching "{title}" was found.'}
        assignments_collection.update_one(
            {"_id": item["_id"], "email": email},
            {"$set": {"completed": True, "completed_at": datetime.utcnow()}}
        )
        return {"success": True, "message": f'Assignment "{item["title"]}" marked completed.'}

    def delete_assignment(title: str):
        title = str(title).strip()
        if not title:
            return {"success": False, "message": "Assignment title is required."}
        result = assignments_collection.delete_one({
            "email": email,
            "title": {"$regex": f"^{re.escape(title)}$", "$options": "i"}
        })
        return {
            "success": bool(result.deleted_count),
            "message": "Assignment deleted." if result.deleted_count else "No exact matching assignment was found."
        }

    def create_study_plan(instructions: str = ""):
        plan, error = generate_study_plan(email, user_name, str(instructions or ""))
        if error:
            return {"success": False, "message": error}
        return {"success": True, "study_plan": plan}

    tools = [
        add_note,
        list_notes,
        delete_note,
        add_assignment,
        list_assignments,
        complete_assignment,
        delete_assignment,
        create_study_plan
    ]

    try:
        response = client_ai.models.generate_content(
            model=LLM_MODEL,
            contents=(
                "You are JARVIS, a helpful personal and student AI assistant. "
                f"The user's name is {user_name}. "
                f"Student profile and relevant context: {json.dumps(profile or {}, ensure_ascii=False, default=str)}. "
                "You can use the provided tools to manage this user's notes, assignments, and study plan. "
                "When the user asks to save, list, delete, complete, or create something, use the relevant tool "
                "instead of merely claiming the action was done. Only report an action as successful if the tool "
                "result confirms it. Ask a brief clarifying question if a required title or note is missing. "
                "Never claim that reminders or notifications were scheduled. "
                "Answer clearly and naturally, and keep replies concise unless more detail is requested.\n\n"
                f"User request: {command}"
            ),
            config={"tools": tools}
        )
        return response.text or "I couldn't produce a response. Please try again."

    except Exception:
        return "I am currently unable to process that request. Please try again."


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


@app.route("/profile", methods=["GET", "PUT"])
def student_profile():
    if request.method == "GET":
        email = request.args.get("email", "").strip().lower()
    else:
        data = request.get_json(silent=True) or {}
        email = str(data.get("email", "")).strip().lower()

    if not email:
        return jsonify({"error": "Email is required"}), 400

    user = users_collection.find_one({"email": email})
    if not user:
        return jsonify({"error": "User not found"}), 404

    allowed_fields = {
        "course", "branch", "semester", "subjects",
        "learning_goals", "daily_study_hours", "response_style"
    }

    if request.method == "GET":
        profile = profiles_collection.find_one({"email": email}, {"_id": 0, "email": 0})
        return jsonify({"profile": profile or {}})

    updates = {
        key: value for key, value in data.items()
        if key in allowed_fields
    }

    if not updates:
        return jsonify({"error": "Provide at least one profile field"}), 400

    if "semester" in updates:
        try:
            updates["semester"] = int(updates["semester"])
            if updates["semester"] < 1:
                raise ValueError
        except (TypeError, ValueError):
            return jsonify({"error": "Semester must be a positive number"}), 400

    if "daily_study_hours" in updates:
        try:
            updates["daily_study_hours"] = float(updates["daily_study_hours"])
            if not 0 <= updates["daily_study_hours"] <= 24:
                raise ValueError
        except (TypeError, ValueError):
            return jsonify({"error": "Daily study hours must be between 0 and 24"}), 400

    if "subjects" in updates and not isinstance(updates["subjects"], list):
        return jsonify({"error": "Subjects must be a list"}), 400

    profiles_collection.update_one(
        {"email": email},
        {"$set": {**updates, "updated_at": datetime.utcnow()}},
        upsert=True
    )

    profile = profiles_collection.find_one({"email": email}, {"_id": 0, "email": 0})
    return jsonify({"message": "Student profile saved successfully", "profile": profile})



@app.route("/assignments", methods=["GET", "POST"])
def assignments():
    if request.method == "GET":
        email = request.args.get("email", "").strip().lower()
        if not email:
            return jsonify({"error": "Email is required"}), 400
        if not users_collection.find_one({"email": email}):
            return jsonify({"error": "User not found"}), 404
        status_filter = request.args.get("status", "all").lower()
        items = list(assignments_collection.find({"email": email}).sort("due_date", 1))
        results = []
        for item in items:
            status = assignment_status(item)
            if status_filter != "all" and status != status_filter:
                continue
            results.append({
                "id": str(item["_id"]),
                "title": item.get("title", ""),
                "subject": item.get("subject", "General"),
                "description": item.get("description", ""),
                "due_date": item["due_date"].isoformat() if item.get("due_date") else None,
                "status": status,
                "created_at": item["created_at"].isoformat() if item.get("created_at") else None
            })
        return jsonify({"assignments": results})

    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    title = str(data.get("title", "")).strip()
    if not email or not title:
        return jsonify({"error": "Email and title are required"}), 400
    if not users_collection.find_one({"email": email}):
        return jsonify({"error": "User not found"}), 404
    due_date = None
    if data.get("due_date"):
        due_date = parse_due_date(str(data["due_date"]))
        if due_date is None:
            return jsonify({"error": "Invalid due_date. Use YYYY-MM-DD, today, tomorrow, or a weekday."}), 400
    doc = {
        "email": email,
        "title": title,
        "subject": str(data.get("subject", "General")).strip() or "General",
        "description": str(data.get("description", "")).strip(),
        "due_date": due_date,
        "completed": False,
        "created_at": datetime.utcnow(),
        "completed_at": None
    }
    result = assignments_collection.insert_one(doc)
    return jsonify({"message": "Assignment created", "id": str(result.inserted_id), "title": title}), 201


@app.route("/assignments/<assignment_id>/complete", methods=["PATCH"])
def complete_assignment(assignment_id):
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    if not email:
        return jsonify({"error": "Email is required in the JSON body"}), 400
    if not users_collection.find_one({"email": email}):
        return jsonify({"error": "User not found"}), 404
    try:
        oid = ObjectId(assignment_id)
    except Exception:
        return jsonify({"error": "Invalid assignment ID"}), 400
    result = assignments_collection.update_one({"_id": oid, "email": email}, {"$set": {"completed": True, "completed_at": datetime.utcnow()}})
    if not result.matched_count:
        return jsonify({"error": "Assignment not found"}), 404
    return jsonify({"message": "Assignment marked as completed"})


@app.route("/assignments/<assignment_id>", methods=["DELETE"])
def delete_assignment(assignment_id):
    email = request.args.get("email", "").strip().lower()
    if not email:
        data = request.get_json(silent=True) or {}
        email = str(data.get("email", "")).strip().lower()
    if not email:
        return jsonify({"error": "Email is required"}), 400
    try:
        oid = ObjectId(assignment_id)
    except Exception:
        return jsonify({"error": "Invalid assignment ID"}), 400
    result = assignments_collection.delete_one({"_id": oid, "email": email})
    if not result.deleted_count:
        return jsonify({"error": "Assignment not found"}), 404
    return jsonify({"message": "Assignment deleted"})


def parse_due_date(value):
    value = value.strip().lower().rstrip(".,!? ")
    now = datetime.now()

    if value in ("today",):
        return now.replace(hour=23, minute=59, second=0, microsecond=0)
    if value in ("tomorrow", "tmrw"):
        return (now + timedelta(days=1)).replace(hour=23, minute=59, second=0, microsecond=0)

    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d-%m-%y"):
        try:
            return datetime.strptime(value, fmt).replace(hour=23, minute=59, second=0, microsecond=0)
        except ValueError:
            pass

    weekdays = {name.lower(): idx for idx, name in enumerate(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    )}
    if value in weekdays:
        days_ahead = (weekdays[value] - now.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        return (now + timedelta(days=days_ahead)).replace(hour=23, minute=59, second=0, microsecond=0)
    return None


def assignment_status(item):
    if item.get("completed"):
        return "completed"
    if item.get("due_date") and item["due_date"] < datetime.now():
        return "overdue"
    return "pending"


def handle_assignment_command(command, email):
    text = command.strip()
    lower = text.lower()

    # List assignments
    if any(phrase in lower for phrase in [
        "my assignments", "list assignments", "show assignments",
        "view assignments", "what assignments", "assignments due",
        "pending assignments", "overdue assignments"
    ]):
        items = list(assignments_collection.find({"email": email}).sort("due_date", 1))
        if "pending" in lower:
            items = [x for x in items if assignment_status(x) == "pending"]
        elif "overdue" in lower:
            items = [x for x in items if assignment_status(x) == "overdue"]
        if not items:
            return {"intent": "assignment_list", "response": "You have no matching assignments."}
        parts = []
        for item in items:
            due = item.get("due_date")
            due_text = due.strftime("%d %b %Y") if due else "No due date"
            parts.append(f'{item["title"]} ({item.get("subject", "General")}) - due {due_text}, {assignment_status(item)}')
        return {"intent": "assignment_list", "response": "Your assignments: " + "; ".join(parts)}

    # Complete assignment: supports "Mark X completed" and "Mark assignment X as completed"
    complete_match = re.match(
        r"^(?:please\s+)?(?:complete|finish|mark)(?:\s+my)?(?:\s+assignment)?\s+(.+?)\s*$",
        text, flags=re.I
    )
    if complete_match and any(word in lower for word in ["complete", "finish", "mark"]):
        name = complete_match.group(1).strip(" :.-")
        name = re.sub(r"^(?:assignment\s+)", "", name, flags=re.I)
        name = re.sub(r"\s+(?:as\s+)?completed\.?$", "", name, flags=re.I).strip(" :.-")
        name = re.sub(r"^(?:as\s+)?completed\s+", "", name, flags=re.I).strip(" :.-")
        if name and name.lower() not in {"assignment", "my assignment"}:
            item = assignments_collection.find_one({
                "email": email,
                "title": {"$regex": f"^{re.escape(name)}$", "$options": "i"},
                "completed": {"$ne": True}
            })
            if not item:
                item = assignments_collection.find_one({
                    "email": email,
                    "title": {"$regex": re.escape(name), "$options": "i"},
                    "completed": {"$ne": True}
                })
            if item:
                assignments_collection.update_one(
                    {"_id": item["_id"], "email": email},
                    {"$set": {"completed": True, "completed_at": datetime.utcnow()}}
                )
                return {"intent": "assignment_complete", "response": f'Assignment "{item["title"]}" marked as completed.'}
            return {"intent": "assignment_complete", "response": f'I couldn\'t find a pending assignment matching "{name}".'}

    # Delete assignment
    delete_match = re.match(r"^(?:please\s+)?(?:delete|remove)\s+(?:my\s+)?(?:assignment\s+)?(.+)$", text, flags=re.I)
    if delete_match and "assignment" in lower:
        name = re.sub(r"^assignment\s+", "", delete_match.group(1), flags=re.I).strip(" :.-")
        result = assignments_collection.delete_one({
            "email": email,
            "title": {"$regex": re.escape(name), "$options": "i"}
        })
        return {"intent": "assignment_delete", "response": "Assignment deleted." if result.deleted_count else f"I couldn't find an assignment matching {name}."}

    # Create assignment, including natural phrasing like "Create an assignment called X due Friday"
    create_match = re.match(
        r"^(?:please\s+)?(?:add|create|make|save)\s+(?:a\s+|an\s+|my\s+)?assignment\b(.*)$",
        text, flags=re.I
    )
    if create_match:
        details = create_match.group(1).strip(" :.-")
        details = re.sub(r"^(?:called|named)\s+", "", details, flags=re.I)
        details = re.sub(r"^(?:with\s+title\s+)", "", details, flags=re.I)

        due_match = re.search(r"\b(?:due|by)\s+(.+)$", details, flags=re.I)
        due_date = None
        if due_match:
            due_date = parse_due_date(due_match.group(1).strip())
            if due_date is None:
                return {"intent": "assignment_add", "response": "I couldn't understand that due date. Use today, tomorrow, a weekday like Friday, or YYYY-MM-DD."}
            details = details[:due_match.start()].strip()

        title = re.sub(r"^(?:called|named)\s+", "", details, flags=re.I).strip(" :.-")
        title = re.sub(r"\s+(?:for|in)\s+(?:the\s+)?subject\s+.+$", "", title, flags=re.I).strip()
        if not title:
            return {"intent": "assignment_add", "response": "Please provide an assignment title, for example: Create an assignment called DBMS lab due Friday."}

        doc = {
            "email": email,
            "title": title,
            "subject": "General",
            "description": "",
            "due_date": due_date,
            "completed": False,
            "created_at": datetime.utcnow(),
            "completed_at": None
        }
        assignments_collection.insert_one(doc)
        due_text = due_date.strftime("%d %b %Y") if due_date else "not specified"
        return {"intent": "assignment_add", "response": f'Assignment "{title}" saved. Due date: {due_text}.'}

    if "assignment" in lower and any(word in lower for word in ["plan", "study", "prepare", "what should", "which should", "help me"]):
        return {"intent": "assignment_question", "response": None}
    return None


def is_study_plan_request(command):
    text = command.lower()
    phrases = [
        "study plan", "study schedule", "plan my studies",
        "create a study plan", "make a study plan",
        "prepare a timetable", "study timetable",
        "plan my week", "weekly study plan",
        "daily study plan", "organize my study"
    ]
    return any(phrase in text for phrase in phrases)


def generate_study_plan(email, user_name, extra_instructions=""):
    if client_ai is None:
        return None, "Gemini AI is not configured."

    profile = profiles_collection.find_one(
        {"email": email}, {"_id": 0, "email": 0, "updated_at": 0}
    ) or {}

    assignments = list(
        assignments_collection.find({"email": email}).sort("due_date", 1)
    )
    pending_assignments = []
    for item in assignments:
        if assignment_status(item) != "completed":
            pending_assignments.append({
                "title": item.get("title", ""),
                "subject": item.get("subject", "General"),
                "description": item.get("description", ""),
                "due_date": item["due_date"].strftime("%Y-%m-%d")
                    if item.get("due_date") else None,
                "status": assignment_status(item)
            })

    context = {
        "student_profile": profile,
        "pending_assignments": pending_assignments,
        "additional_instructions": extra_instructions
    }

    prompt = (
        "You are JARVIS, a practical student study planner. "
        f"The student's name is {user_name}. Use the provided profile and assignments. "
        "Create a realistic 7-day study plan. Respect daily_study_hours when available. "
        "Prioritize overdue and soon-due assignments, include subject revision, "
        "short breaks, and a daily achievable goal. If profile fields are missing, "
        "state reasonable assumptions instead of inventing personal details. "
        "Return a readable day-by-day plan with time blocks and a short priority list. "
        "Do not claim that assignments are completed or that reminders were scheduled.\\n\\n"
        f"Student data: {json.dumps(context, ensure_ascii=False, default=str)}"
    )

    try:
        result = client_ai.models.generate_content(
            model=LLM_MODEL,
            contents=prompt
        )
        plan_text = result.text or "I couldn't generate a study plan. Please try again."
        study_plans_collection.insert_one({
            "email": email,
            "plan": plan_text,
            "profile_snapshot": profile,
            "assignments_snapshot": pending_assignments,
            "created_at": datetime.utcnow()
        })
        return plan_text, None
    except Exception:
        return None, "I am unable to generate a study plan right now. Please try again."


@app.route("/study-plan", methods=["POST", "GET"])
def study_plan():
    if request.method == "GET":
        email = request.args.get("email", "").strip().lower()
        if not email:
            return jsonify({"error": "Email is required"}), 400
        if not users_collection.find_one({"email": email}):
            return jsonify({"error": "User not found"}), 404
        latest = study_plans_collection.find_one(
            {"email": email}, sort=[("created_at", -1)]
        )
        if not latest:
            return jsonify({"study_plan": None, "message": "No study plan saved yet."})
        return jsonify({
            "study_plan": latest.get("plan", ""),
            "created_at": latest["created_at"].isoformat()
                if latest.get("created_at") else None
        })

    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    instructions = str(data.get("instructions", "")).strip()
    if not email:
        return jsonify({"error": "Email is required"}), 400
    user = users_collection.find_one({"email": email})
    if not user:
        return jsonify({"error": "User not found"}), 404
    plan, error = generate_study_plan(email, user["name"], instructions)
    if error:
        return jsonify({"error": error}), 503 if "Gemini" in error or "unable" in error else 400
    return jsonify({"message": "Study plan generated and saved.", "study_plan": plan})


def is_study_request(command):
    text = command.lower()

    keywords = [
        "study plan",
        "study schedule",
        "semester exam",
        "prepare for my exams",
        "daily study hours",
        "plan my studies",
        "help me study",
        "exam preparation"
    ]

    return any(word in text for word in keywords)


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

    assignment_result = handle_assignment_command(command, email)
    intent = get_local_intent(command)

    if is_study_plan_request(command):
        intent = "study_plan"
    elif assignment_result and assignment_result.get("response") is not None:
        intent = assignment_result["intent"]
    elif assignment_result and assignment_result.get("intent") == "assignment_question":
        intent = "assignment_question"
    elif is_study_request(command):
        intent = "llm"

    previous_context = context_collection.find_one({
        "email": email
    })

    if intent == "study_plan":
        response, plan_error = generate_study_plan(email, user["name"], command)
        if plan_error:
            response = plan_error

    elif assignment_result and assignment_result.get("response") is not None:
        response = assignment_result["response"]

    elif intent == "project_info":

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

        student_profile_data = profiles_collection.find_one(
            {"email": email},
            {"_id": 0, "email": 0, "updated_at": 0}
        ) or {}
        if intent == "assignment_question" or "assignment" in command.lower():
            assignment_items = list(assignments_collection.find({"email": email}).sort("due_date", 1))
            student_profile_data["assignments"] = [
                {
                    "title": item.get("title", ""),
                    "subject": item.get("subject", "General"),
                    "due_date": item["due_date"].strftime("%Y-%m-%d") if item.get("due_date") else None,
                    "status": assignment_status(item)
                }
                for item in assignment_items
            ]

        response = ask_llm(
            command,
            user["name"],
            student_profile_data,
            email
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