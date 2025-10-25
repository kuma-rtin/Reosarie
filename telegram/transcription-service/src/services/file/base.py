"""File upload and management service."""

from abc import ABC

from core.interfaces import IFileUploadService
from src.config import logger


class FileUploadService(IFileUploadService, ABC):
    """
    Base class for managing files that are to be transcribed.

    This class will implement shared logic for file management, as soon there are
    multiple implementations (e.g., local temp dir, cloud storage, etc.).
    """

    def shutdown(self) -> None:
        """
        Shutdown the file service, performing any necessary cleanup.

        This method can be overridden by subclasses to implement specific
        shutdown logic, such as deleting temporary files or closing connections.
        """
        logger.info("Shutting down file upload service and cleaning up...")
        self.cleanup_all(force=True)
        logger.info("File upload service shutdown complete.")
