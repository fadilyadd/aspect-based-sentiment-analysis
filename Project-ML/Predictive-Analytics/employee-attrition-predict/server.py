"""
server.py — Employee Attrition Predict (Stub)
Port: 5012
"""
from flask import Flask, jsonify
app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "incomplete", "message": "Project incomplete — data/model missing"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5012, debug=False)
