"""Flask API for chatbot-open-domain."""
from flask import Flask, request, jsonify
from src.pipeline import predict_queries

app = Flask(__name__)
PROJECT = "chatbot-open-domain"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/chat", methods=["POST"])
def chat_route():
    data = request.get_json() or {}
    queries = data.get("queries", [])
    if not queries and data.get("query"):
        queries = [data["query"]]
    if not queries:
        return jsonify({"error": "no query provided"}), 400
    results = predict_queries(queries)
    return jsonify({"responses": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7042, debug=False)