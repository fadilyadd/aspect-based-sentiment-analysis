"""
server.py — CNN Image Classification (Stub)
Port: 5014
Requires trained .pt checkpoint.
"""
from flask import Flask, jsonify
app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "incomplete", "message": "Project incomplete — trained checkpoint missing"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5014, debug=False)
