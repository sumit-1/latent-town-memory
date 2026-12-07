"""Python side of the Godot frame server (godot_town/main.gd). Spike: step, get RGB frame + state."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import time

import numpy as np

GODOT = os.environ.get("GODOT_BIN", "godot")   # path to the Godot 4.6 executable
PROJECT = str(Path(__file__).resolve().parents[1] / "godot_town")


class GodotTown:
    def __init__(self, port=11008, size=128, launch=True):
        self.size = size
        self.proc = None
        if launch:
            self.proc = subprocess.Popen([GODOT, "--path", PROJECT, "--resolution", f"{size}x{size}", "--", "--port", str(port)],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            try:
                self.s = socket.create_connection(("127.0.0.1", port), timeout=30)
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("could not connect to Godot")
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _recv(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.s.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Godot closed the connection")
            buf += chunk
        return bytes(buf)

    def _cmd(self, line):
        self.s.sendall((line + "\n").encode())
        (n,) = struct.unpack("<I", self._recv(4))
        st = json.loads(self._recv(n))
        img = np.frombuffer(self._recv(self.size * self.size * 3), np.uint8).reshape(self.size, self.size, 3)
        return img, st

    def reset(self, seed):
        """-> frame, state, world (river, road graph, bridges, buildings, props)."""
        img, out = self._cmd(f"reset {seed}")
        return img, out["state"], out["world"]

    def step(self, a):
        img, out = self._cmd(f"step {a}")
        return img, out["state"]

    def close(self):
        self.s.close()
        if self.proc:
            self.proc.kill()


