"""
multi_agent/communication.py - Messages and communication bus
=============================================================
Shared work (BENZETTA Sami, BOUCHATAL Zakaria, HASSINE Imane)

Agents never call each other directly:
- an agent SUBSCRIBES to message types: bus.subscribe(type, agent)
- an agent PUBLISHES a message        : bus.publish(message)
- the bus delivers messages in arrival order (FIFO queue) and logs them;
  this log is shown in the dashboard.
"""
from __future__ import annotations

import logging
import uuid
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol

logger = logging.getLogger("bus")


class MessageType(str, Enum):
    START = "START"                       # user / dashboard -> Agent 1
    DATA_READY = "DATA_READY"             # Agent 1 -> Agent 2
    FEATURES_READY = "FEATURES_READY"     # Agent 2 -> Agents 3, 4, 5
    FORECAST = "FORECAST"                 # Agent 3 -> Agents 5, 6
    TRAFFIC_IMPACT = "TRAFFIC_IMPACT"     # Agent 4 -> Agent 6
    RISK_ASSESSMENT = "RISK_ASSESSMENT"   # Agent 5 -> Agent 6
    ASSESSMENT = "ASSESSMENT"             # Agent 6 -> system / dashboard
    ERROR = "ERROR"                       # any agent -> Agent 6


@dataclass
class Message:
    """sender: who sends · msg_type: type · payload: structured content ·
    correlation_id: identifier of the analysis cycle · data_time: time of the
    HISTORICAL data analysed (never the current clock time)."""
    sender: str
    msg_type: MessageType
    payload: dict[str, Any]
    correlation_id: str
    data_time: str | None = None
    msg_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def summary(self) -> dict[str, Any]:
        d = asdict(self)
        d["msg_type"] = self.msg_type.value
        d["payload_keys"] = sorted(self.payload.keys())
        d.pop("payload")
        return d


class Subscriber(Protocol):
    name: str

    def receive(self, message: Message) -> None: ...


class MessageBus:
    def __init__(self, max_messages: int = 10_000) -> None:
        self._subscribers: dict[MessageType, list[Subscriber]] = defaultdict(list)
        self._queue: deque[Message] = deque()
        self.log: list[Message] = []
        self.max_messages = max_messages      # protection against a loop between agents

    def subscribe(self, msg_type: MessageType, subscriber: Subscriber) -> None:
        if subscriber not in self._subscribers[msg_type]:
            self._subscribers[msg_type].append(subscriber)

    def publish(self, message: Message) -> None:
        self._queue.append(message)

    def run(self) -> int:
        """Delivers messages until the queue is empty."""
        n = 0
        while self._queue:
            msg = self._queue.popleft()
            self.log.append(msg)
            n += 1
            if n > self.max_messages:
                raise RuntimeError("Too many messages: probable loop between agents")
            logger.info("%s -> %s", msg.sender, msg.msg_type.value)
            for sub in self._subscribers.get(msg.msg_type, []):
                sub.receive(msg)
        return n

    def subscriptions(self) -> dict[str, list[str]]:
        return {t.value: [s.name for s in subs] for t, subs in self._subscribers.items()}
