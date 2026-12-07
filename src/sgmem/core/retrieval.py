"""Contracts for ranking visible messages and optional native memory."""

from typing import Protocol, runtime_checkable


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int, *, asking_user_id: str | None = None) -> list[dict]: ...


@runtime_checkable
class TracedRetriever(Retriever, Protocol):
    def retrieve_with_trace(
        self, query: str, top_k: int, *, asking_user_id: str | None = None
    ) -> tuple[list[dict], dict]: ...


@runtime_checkable
class NativeRetriever(Retriever, Protocol):
    def retrieve_native(self, query: str, top_k: int, *, asking_user_id: str | None = None) -> list[dict]: ...


@runtime_checkable
class ClosableRetriever(Retriever, Protocol):
    def close(self) -> None: ...
