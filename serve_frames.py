"""Simple HTTP server with CORS headers for Label Studio."""
from http.server import HTTPServer, SimpleHTTPRequestHandler
import os

class CORSHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def log_message(self, format, *args):
        pass  # suppress noise

frames_dir = os.path.join(os.path.dirname(__file__), "frames")
os.chdir(frames_dir)
print(f"Serving frames/ on http://localhost:8082  (CORS enabled)")
HTTPServer(("", 8082), CORSHandler).serve_forever()
