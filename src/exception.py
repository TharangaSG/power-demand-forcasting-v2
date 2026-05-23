import sys
import logging

logger = logging.getLogger(__name__)

def error_message_detail(error, error_detail: sys) -> str:
    """
    Formats a detailed error message with file name and line number where the exception occurred.
    """
    _, _, exc_tb = error_detail.exc_info()
    if exc_tb is not None:
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
        error_message = (
            f"Error occurred in python script name [{file_name}] "
            f"line number [{line_number}] error message [{str(error)}]"
        )
    else:
        error_message = f"Error: {str(error)}"
    return error_message

class CustomException(Exception):
    """
    Custom exception class that generates detailed traceback logging on initialization.
    """
    def __init__(self, error_message, error_detail: sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail=error_detail)
        logger.error(self.error_message)
    
    def __str__(self):
        return self.error_message