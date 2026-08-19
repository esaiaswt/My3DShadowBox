"""Graceful shutdown module for the Streamlit application.

Provides a function to terminate the Streamlit process cleanly
using psutil, with a fallback to os._exit on failure.
"""

import logging
import os
import time

import psutil
import streamlit as st

logger = logging.getLogger("shadowbox")


def shutdown_app():
    """Gracefully terminate the Streamlit application.

    Displays a warning message to the user, then terminates the
    current process via psutil. Falls back to os._exit(0) if
    termination fails.
    """
    logger.warning("Shutdown requested by user")
    st.warning("Shutting down...")
    time.sleep(0.5)
    try:
        pid = os.getpid()
        logger.info(f"Terminating process PID={pid}")
        p = psutil.Process(pid)
        p.terminate()
    except Exception as e:
        logger.error(f"Shutdown failed, forcing exit: {e}")
        os._exit(0)
