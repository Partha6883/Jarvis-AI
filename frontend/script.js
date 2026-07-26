const BASE_URL = "http://127.0.0.1:5000";

let selectedGender = "female";
let availableVoices = [];

window.speechSynthesis.onvoiceschanged = () => {
    availableVoices = window.speechSynthesis.getVoices();
};

window.speechSynthesis.onvoiceschanged = () => {
    console.log("Voices loaded:", window.speechSynthesis.getVoices());
};

function login() {
    const email = document.getElementById("email").value;
    const password = document.getElementById("password").value;

    fetch(BASE_URL + "/login", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ email, password })
    })
    .then(res => res.json())
    .then(data => {
        if (data.message) {
            localStorage.setItem("email", email);
            window.location.href = "dashboard.html";
        } else {
            document.getElementById("message").innerText = data.error;
        }
    });
}

function sendCommand() {
    const commandInput = document.getElementById("command");
    const command = commandInput.value;
    const email = localStorage.getItem("email");

    fetch(BASE_URL + "/command", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ email, command })
    })
    .then(res => res.json())
    .then(data => {
        const chatBox = document.getElementById("chat-box");

        chatBox.innerHTML += `<div class="user-message">${command}</div>`;
        chatBox.innerHTML += `<div class="bot-message">${data.response}</div>`;
        speak(data.response);

        commandInput.value = "";
        chatBox.scrollTop = chatBox.scrollHeight;
    });
}

// Voice Recognition
function startVoice() {
    const recognition = new (window.SpeechRecognition || window.webkitSpeechRecognition)();
    recognition.lang = "en-US";
    recognition.start();

    recognition.onresult = function(event) {
        const transcript = event.results[0][0].transcript;
        document.getElementById("command").value = transcript;
        sendCommand();
    };

    recognition.onerror = function(event) {
        console.error("Voice recognition error", event);
    };
}

// Text to Speech
function speak(text) {
    const speech = new SpeechSynthesisUtterance(text);

    if (availableVoices.length === 0) {
        availableVoices = window.speechSynthesis.getVoices();
    }

    let selectedVoice = null;

    for (let voice of availableVoices) {
        const name = voice.name.toLowerCase();

        if (selectedGender === "female") {
            if (
                name.includes("zira") ||
                name.includes("aria") ||
                name.includes("samantha") ||
                name.includes("female") ||
                name.includes("google uk english female")
            ) {
                selectedVoice = voice;
                break;
            }
        }

        if (selectedGender === "male") {
            if (
                name.includes("david") ||
                name.includes("male") ||
                name.includes("google uk english male")
            ) {
                selectedVoice = voice;
                break;
            }
        }
    }

    // Fallback
    if (!selectedVoice && availableVoices.length > 0) {
        selectedVoice = availableVoices[0];
    }

    speech.voice = selectedVoice;
    speech.pitch = selectedGender === "female" ? 1 : 0.8;
    speech.rate = 0.95;
    speech.volume = 1;

    window.speechSynthesis.speak(speech);
}

function setVoicePreference() {
    const select = document.getElementById("voiceSelect");
    selectedGender = select.value;
}