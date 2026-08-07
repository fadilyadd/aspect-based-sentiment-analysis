"""
server.py — AI Resume Screener (Stub)
Port: 5011
"""
from flask import Flask, jsonify
app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "incomplete", "message": "Project incomplete — data/model missing"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5011, debug=False)
