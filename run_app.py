"""Launch the interactive interface:  python run_app.py [port]"""
import sys, webbrowser
from src.app import serve
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8050
webbrowser.open(f"http://127.0.0.1:{port}")
serve(port)
