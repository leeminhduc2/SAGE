import argparse
import json
import os
import tempfile
import subprocess
from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context

app = Flask(__name__)

# Prefer the project-local venv interpreter if available
VENV_PYTHON = os.path.join(os.getcwd(), ".venv", "Scripts", "python.exe")
PYTHON_BIN = VENV_PYTHON if os.path.exists(VENV_PYTHON) else "python"


def run_ppi(cmd_args):
    proc = subprocess.run(
        [PYTHON_BIN, "ppi_accuracy.py", *cmd_args],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def save_upload(field_name):
    file = request.files.get(field_name)
    if not file:
        return None
    suffix = os.path.splitext(file.filename)[1] or ".tsv"
    fd, path = tempfile.mkstemp(prefix=f"{field_name}_", suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(file.read())
    return path


def build_args_from_form(form):
    args = []

    def add_arg(flag, key=None):
        val = form.get(key or flag.lstrip("-"))
        if val is not None and val != "":
            args.extend([flag, val])

    add_arg("--model_path")
    add_arg("--sep")
    add_arg("--max_labeled_samples")
    add_arg("--labeled_label_column")
    add_arg("--unlabeled_label_column")
    add_arg("--answer_column")
    add_arg("--max_unlabeled_eval_samples")
    add_arg("--max_unlabeled_print_samples")
    add_arg("--model_path_context")
    add_arg("--model_path_answer")

    for flag in [
        "--labeled_has_label",
        "--unlabeled_has_label",
        "--use_answer",
    ]:
        val = form.get(flag.lstrip("-"))
        if val is not None and val != "":
            args.extend([flag, val])
    return args


@app.route("/run-ppi", methods=["POST"])
def run_ppi_route():
    unlabeled_path = save_upload("unlabeled_file")
    labeled_path = save_upload("labeled_file")
    if not unlabeled_path or not labeled_path:
        return jsonify({"error": "Both unlabeled_file and labeled_file (.tsv) are required"}), 400

    args = build_args_from_form(request.form)
    args.extend(["--unlabeled_file", unlabeled_path, "--labeled_file", labeled_path])

    rc, stdout, stderr = run_ppi(args)
    return jsonify(
        {
            "returncode": rc,
            "stdout": stdout,
            "stderr": stderr,
            "tmp_unlabeled": unlabeled_path,
            "tmp_labeled": labeled_path,
        }
    )


@app.route("/run-ppi-stream", methods=["POST"])
def run_ppi_stream():
    unlabeled_path = save_upload("unlabeled_file")
    labeled_path = save_upload("labeled_file")
    if not unlabeled_path or not labeled_path:
        return jsonify({"error": "Both unlabeled_file and labeled_file (.tsv) are required"}), 400

    args = build_args_from_form(request.form)
    args.extend(["--unlabeled_file", unlabeled_path, "--labeled_file", labeled_path])
    cmd = [PYTHON_BIN, "ppi_accuracy.py", *args]

    def generate():
        yield f"event: meta\ndata: {json.dumps({'cmd': cmd})}\n\n"
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            buffer = ""
            while True:
                chunk = proc.stdout.read(1024)
                if not chunk:
                    break
                buffer += chunk.replace("\r", "\n")
                lines = buffer.split("\n")
                buffer = lines.pop()
                for line in lines:
                    if line == "":
                        continue
                    yield f"event: log\ndata: {line}\n\n"
            if buffer.strip():
                yield f"event: log\ndata: {buffer.strip()}\n\n"
        finally:
            proc.wait()

        done_payload = {
            "returncode": proc.returncode,
            "tmp_unlabeled": unlabeled_path,
            "tmp_labeled": labeled_path,
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")


@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(".", "index.html")


@app.route("/UI.js", methods=["GET"])
def serve_ui_js():
    return send_from_directory(".", "UI.js")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=True)
