"""File upload and management service."""

import uuid
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime, timedelta

from fastapi import UploadFile

from src.config import logger

from .base import FileUploadService


class TmpDirFileUploadService(FileUploadService):
    """
    Service for managing file uploads and temporary file storage.

    This service handles:
    - Creating and managing the temporary directory
    - Saving uploaded files with unique identifiers
    - Cleaning up temporary files
    - Optional cleanup of old abandoned files
    """

    def __init__(self, temp_dir: Path, max_age_hours: int = 24):
        """
        Initialize the file upload service.

        Args:
            temp_dir: Directory path for temporary file storage
            max_age_hours: Maximum age in hours for files before cleanup (default: 24)
        """
        self.temp_dir = temp_dir
        self.max_age_hours = max_age_hours

    def initialize(self) -> None:
        """
        Initialize the temporary directory.

        Creates the directory if it doesn't exist and optionally
        cleans up old files from previous runs.
        """
        try:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Temporary directory initialized: {self.temp_dir}")

            # Clean up old files on startup
            self.cleanup_old_files()
        except Exception as e:
            logger.error(f"Failed to initialize temp directory: {e}")
            raise

    async def save_file(self, file: UploadFile, prefix: str = "upload") -> Path:
        """
        Save an uploaded file to the temporary directory.

        Generates a unique filename using UUID to prevent collisions
        and maintains the original file extension.

        Args:
            file: The uploaded file from FastAPI
            prefix: Optional prefix for the filename (default: "upload")

        Returns:
            Path to the saved temporary file

        Raises:
            ValueError: If the file has no filename
            IOError: If saving the file fails
        """
        if not file.filename:
            raise ValueError("Uploaded file has no filename")

        # Generate unique filename
        file_extension = Path(file.filename).suffix
        unique_filename = f"{prefix}_{uuid.uuid4()}{file_extension}"
        temp_file_path = self.temp_dir / unique_filename

        try:
            # Save file
            with open(temp_file_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)

            logger.debug(f"Saved upload to: {temp_file_path}")
            return temp_file_path

        except Exception as e:
            logger.error(f"Failed to save uploaded file: {e}")
            # Clean up partial file if it exists
            if temp_file_path.exists():
                temp_file_path.unlink(missing_ok=True)
            raise IOError(f"Failed to save file: {str(e)}")

    def delete_file(self, file_path: Path) -> bool:
        """
        Delete a temporary file.

        Args:
            file_path: Path to the file to delete

        Returns:
            True if deletion was successful, False otherwise
        """
        try:
            if file_path.exists():
                file_path.unlink()
                logger.debug(f"Deleted temporary file: {file_path}")
                return True
            else:
                logger.warning(f"File not found for deletion: {file_path}")
                return False
        except Exception as e:
            logger.error(f"Failed to delete file {file_path}: {e}")
            return False

    def cleanup_old_files(self, max_age_hours: Optional[int] = None) -> int:
        """
        Clean up old temporary files.

        Removes files older than the specified age. Useful for cleaning
        up files that weren't properly deleted due to crashes or errors.

        Args:
            max_age_hours: Maximum age in hours (uses instance default if None)

        Returns:
            Number of files deleted
        """
        if max_age_hours is None:
            max_age_hours = self.max_age_hours

        if not self.temp_dir.exists():
            return 0

        deleted_count = 0
        cutoff_time = datetime.now() - timedelta(hours=max_age_hours)

        try:
            for file_path in self.temp_dir.iterdir():
                if file_path.is_file():
                    # Check file modification time
                    file_mtime = datetime.fromtimestamp(file_path.stat().st_mtime)

                    if file_mtime < cutoff_time:
                        try:
                            file_path.unlink()
                            deleted_count += 1
                            logger.debug(f"Cleaned up old file: {file_path}")
                        except Exception as e:
                            logger.warning(
                                f"Failed to delete old file {file_path}: {e}"
                            )

            if deleted_count > 0:
                logger.info(f"Cleaned up {deleted_count} old temporary files")

        except Exception as e:
            logger.error(f"Error during cleanup of old files: {e}")

        return deleted_count

    def cleanup_all(self, force: bool = False) -> bool:
        """
        Remove the entire temporary directory.

        This should only be called during shutdown or in special circumstances.
        By default, it requires the force flag to prevent accidental deletion.

        Args:
            force: Must be True to actually delete the directory

        Returns:
            True if deletion was successful, False otherwise
        """
        if not force:
            logger.warning("cleanup_directory called without force=True, skipping")
            return False

        try:
            if self.temp_dir.exists():
                shutil.rmtree(self.temp_dir)
                logger.info(f"Removed temporary directory: {self.temp_dir}")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to remove temp directory: {e}")
            return False

    def get_file_count(self) -> int:
        """
        Get the number of files currently in the temp directory.

        Returns:
            Number of files in the temporary directory
        """
        if not self.temp_dir.exists():
            return 0

        try:
            return sum(1 for item in self.temp_dir.iterdir() if item.is_file())
        except Exception as e:
            logger.error(f"Failed to count files: {e}")
            return 0
