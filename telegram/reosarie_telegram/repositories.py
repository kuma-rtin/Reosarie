"""Repository implementations for data access."""

import json
from typing import Dict, Optional, List
from pathlib import Path
import aiofiles

from .logging_config import logger
from .interfaces import IDictionaryRepository


class JsonDictionaryRepository(IDictionaryRepository):
    """JSON-based implementation of dialect dictionary repository."""

    def __init__(self, dictionary_path: Path):
        """
        Initialize the dictionary repository.

        Args:
            dictionary_path: Path to the JSON dictionary file
        """
        self.dictionary_path = dictionary_path
        self._cache: Dict[str, str] = {}

    async def initialize(self) -> None:
        """Load dictionary into memory for faster access."""
        try:
            async with aiofiles.open(self.dictionary_path, "r", encoding="utf-8") as f:
                content = await f.read()
                self._cache = json.loads(content)
            logger.info(f"Loaded {len(self._cache)} entries from dictionary")
        except FileNotFoundError:
            logger.warning(f"Dictionary file not found: {self.dictionary_path}")
            self._cache = {}
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing dictionary JSON: {e}")
            self._cache = {}

    async def lookup(self, word: str) -> Optional[str]:
        """
        Look up a single word in the dialect dictionary.

        Args:
            word: The word to look up (lowercase)

        Returns:
            The Standard German equivalent or None if not found
        """
        return self._cache.get(word.lower())

    async def bulk_lookup(self, words: List[str]) -> Dict[str, str]:
        """
        Look up multiple words at once.

        Args:
            words: List of words to look up

        Returns:
            Dictionary mapping dialect words to Standard German
        """
        result = {}
        for word in words:
            translation = await self.lookup(word)
            if translation:
                result[word] = translation
        return result
