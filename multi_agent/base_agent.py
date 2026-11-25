"""
multi_agent/base_agent.py - Base class of all agents
====================================================
Shared work (BENZETTA Sami, BOUCHATAL Zakaria, HASSINE Imane)

An agent has a name, a responsibility, the message types it listens to, a
state (idle / working / done / error) and an activity history.
`receive` isolates failures: an exception becomes an ERROR message instead
of stopping the whole system.
"""
from __future__ import annotations

import logging
import time
import traceback
from abc import ABC, abstractmethod
from typing import Any

from multi_agent.communication import Message, MessageBus, MessageType


class BaseAgent(ABC):
    subscriptions: tuple[MessageType, ...] = ()
    description: str = ""

    def __init__(self, name: str, bus: MessageBus) -> None:
        self.name, self.bus = name, bus
        self.status = "idle"
        self.activity: list[dict[str, Any]] = []
        self.last_output: dict[str, Any] = {}
        self.logger = logging.getLogger(name)
        for t in self.subscriptions:
            bus.subscribe(t, self)

    def send(self, msg_type: MessageType, payload: dict, correlation_id: str, data_time: str | None = None) -> None:
        self.bus.publish(Message(self.name, msg_type, payload, correlation_id, data_time))

    def receive(self, message: Message) -> None:
        self.status = "working"
        t0 = time.perf_counter()
        try:
            self.handle(message)
            self.status, ok, err = "done", True, None
        except Exception as exc:
            self.status, ok, err = "error", False, f"{type(exc).__name__}: {exc}"
            self.logger.error("Error in %s: %s\n%s", self.name, err, traceback.format_exc())
            self.send(MessageType.ERROR, {"agent": self.name, "error": err}, message.correlation_id, message.data_time)
        self.activity.append({"received": message.msg_type.value, "from": message.sender, "ok": ok, "error": err,
                              "duration_ms": round((time.perf_counter() - t0) * 1000, 1)})

    @abstractmethod
    def handle(self, message: Message) -> None:
        """Logic specific to the agent."""

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "status": self.status,
                "listens_to": [t.value for t in self.subscriptions], "n_activities": len(self.activity)}
