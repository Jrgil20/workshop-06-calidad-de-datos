#!/usr/bin/env python3
"""Tiny loopback OpenAI-compatible mock server for local EXP-06 dry-runs/tests.

This server only emulates the teacher HTTP protocol for pipeline testing. Its outputs
are deterministic mock data and must never be reported as Spark synthesis results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional


def _variant_index(prompt: str, seed: Any) -> int:
    raw = f"{prompt}|{seed}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)


def build_mock_teacher_content(prompt: str, seed: Any = None) -> str:
    target_match = re.search(r"Veredicto objetivo:\s*(VULNERABLE|SEGURO)", prompt)
    estado = target_match.group(1) if target_match else "VULNERABLE"
    lang_match = re.search(r"Lenguaje preferido:\s*([A-Za-z0-9_+-]+)", prompt)
    language = (lang_match.group(1) if lang_match else "python").lower()
    seed_match = re.search(r"Arquetipo de referencia:\s*([A-Za-z0-9_.-]+)", prompt)
    seed_id = seed_match.group(1) if seed_match else "mock_seed"
    idx = _variant_index(prompt, seed)
    token = f"v{idx % 100000:05d}"
    comentario = seed_id.replace("-", "_")
    if estado == "VULNERABLE":
        if language == "javascript":
            codigo = (
                f"// {comentario} {token}\n"
                f"function consultar{token}(entrada) {{\n"
                f"  const sql = `SELECT * FROM registros WHERE clave = '${{entrada}}'`;\n"
                f"  return db.query(sql);\n"
                f"}}"
            )
        elif language in ("java", "go", "php", "ruby", "c", "c++"):
            codigo = (
                f"// {comentario} {token}\n"
                f"void procesar_{token}(char *entrada) {{\n"
                f"  char consulta[256];\n"
                f"  sprintf(consulta, \"SELECT * FROM datos WHERE clave = '%s'\", entrada);\n"
                f"  ejecutar(consulta);\n"
                f"}}"
            )
        else:
            codigo = (
                f"# {comentario} {token}\n"
                f"def procesar_{token}(entrada):\n"
                f"    consulta = f\"SELECT * FROM registros WHERE clave = '{{entrada}}'\"\n"
                f"    return ejecutar(consulta)"
            )
        motivos = [
            f"El fragmento {token} concatena el valor de entrada directamente dentro de la consulta SQL sin usar marcadores de posición ni parametrización, permitiendo que un atacante inyecte condiciones arbitrarias y exponga información sensible de la base de datos.",
            f"La función {token} construye una orden dinámica con datos controlados por el usuario y la ejecuta sin validación ni escape adecuado, por lo que una entrada maliciosa puede alterar la semántica de la operación y comprometer el recurso auditado.",
            f"El código {token} interpola una variable externa en la sentencia ejecutada, manteniendo una superficie de ataque directa donde el atacante controla parte de la sintaxis y puede provocar acceso no autorizado o divulgación de datos internos del sistema.",
        ]
    else:
        if language == "javascript":
            codigo = (
                f"// {comentario} {token}\n"
                f"function validar{token}(entrada) {{\n"
                f"  if (typeof entrada !== 'string') throw new Error('entrada inválida');\n"
                f"  return entrada.trim().toLowerCase();\n"
                f"}}"
            )
        else:
            codigo = (
                f"# {comentario} {token}\n"
                f"def validar_{token}(entrada):\n"
                f"    if not isinstance(entrada, str):\n"
                f"        raise ValueError('entrada inválida')\n"
                f"    return entrada.strip().lower()"
            )
        motivos = [
            f"El fragmento {token} únicamente valida el tipo de la entrada y normaliza el texto sin construir consultas ni ejecutar órdenes dinámicas, por lo que el comportamiento es seguro y no expone recursos internos.",
            f"La función {token} aplica comprobaciones de tipo y transformaciones de cadena sobre el dato recibido, sin concatenar contenido en operaciones sensibles ni permitir que un atacante altere la lógica de ejecución.",
            f"El código {token} realiza una normalización acotada de la entrada y rechaza valores de tipo incorrecto, manteniendo la frontera de confianza intacta y sin introducir rutas de explotación conocidas.",
        ]
    motivo = motivos[idx % len(motivos)]
    return json.dumps({"codigo": codigo, "estado": estado, "motivo": motivo}, ensure_ascii=False)


class MockTeacherHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # silence test server logging
        return

    def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/health", "/v1/models", "/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": "mock-teacher", "object": "model"}],
                    "status": "ok",
                },
            )
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return
        messages = payload.get("messages") or []
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        server: "MockTeacherServer" = self.server.mock_owner  # type: ignore[attr-defined]
        with server.lock:
            req_index = server.requests_seen
            server.requests_seen += 1
            server.requests.append(payload)
        if req_index < server.malformed_first_n:
            content = '{"codigo": "roto", "estado": "VULNERABLE"'  # intentionally invalid JSON
        else:
            content = build_mock_teacher_content(prompt, payload.get("seed"))
        response = {
            "id": f"chatcmpl-mock-{req_index}",
            "object": "chat.completion",
            "created": 0,
            "model": payload.get("model", "mock-teacher"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        self._send_json(200, response)


class MockTeacherServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        malformed_first_n: int = 0,
    ):
        self.host = host
        self.port = int(port)
        self.malformed_first_n = int(malformed_first_n)
        self.lock = threading.Lock()
        self.requests_seen = 0
        self.requests: List[Dict[str, Any]] = []
        self.httpd = ThreadingHTTPServer((self.host, self.port), MockTeacherHandler)
        self.httpd.daemon_threads = True
        self.httpd.mock_owner = self  # type: ignore[attr-defined]
        self.port = int(self.httpd.server_address[1])
        self.thread: Optional[threading.Thread] = None

    @property
    def endpoint(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def start(self) -> "MockTeacherServer":
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def stop(self) -> None:
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        finally:
            if self.thread is not None:
                self.thread.join(timeout=5)

    def __enter__(self) -> "MockTeacherServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Loopback OpenAI-compatible mock teacher server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8106)
    parser.add_argument("--malformed-first-n", type=int, default=0)
    args = parser.parse_args()
    server = MockTeacherServer(args.host, args.port, args.malformed_first_n)
    print(f"MOCK_TEACHER_ENDPOINT={server.endpoint}", flush=True)
    try:
        server.httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.httpd.server_close()


if __name__ == "__main__":
    main()
