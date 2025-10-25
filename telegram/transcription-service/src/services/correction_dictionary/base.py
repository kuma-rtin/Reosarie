"""Repository implementations for data access."""

from abc import ABC

from src.core.interfaces import IDictionaryRepository


class DictionaryRepository(IDictionaryRepository, ABC):
    """Base class for dialect dictionary repository."""
