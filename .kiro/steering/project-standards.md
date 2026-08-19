## UI: Streamlit

- Please use Streamlit UI

## Anaconda Environment

- Please use Anaconda 'shadowbox' environment
- It should be using Python 3.11

## Shutdown Streamlit Button

- Include one Shutdown App button in Streamlit UI.
- Below is a sample code:

```python
def shutdown_app():
    """Gracefully terminate the Streamlit application."""
    logger.warning("Shutdown requested by user")
    st.warning("Shutting down...")
    time.sleep(0.5)
    try:
        keyboard.press_and_release("ctrl+w")
        pid = os.getpid()
        logger.info(f"Terminating process PID={pid}")
        p = psutil.Process(pid)
        p.terminate()
    except Exception as e:
        logger.error(f"Shutdown failed, forcing exit: {e}")
        os._exit(0)
```

## Dependencies

- Always create a `requirements.txt` file listing all pip dependencies required by the project. This is for `pip install -r requirements.txt`.

## Secrets Management

- Store all API keys and secrets in a `.env` file.
- Add `.env` to `.gitignore` to prevent secrets from being committed.
- Never expose or link any API keys or secrets to the internet.

## Documentation

- Create a `README.md` at the project root.
- Update `README.md` whenever there is a feature change.

## Logging

- Configure a log file using Python's `logging` module for every project.
- Place log statements at key points: function entry/exit, error handling, external API calls, and state changes.
- Use appropriate log levels (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) to support filtering during debugging and troubleshooting.
- Include contextual information in log messages (e.g., relevant variable values, user actions, timestamps).

## Process Progress Updates to User

- For any long-running process, display a progress bar (e.g., `st.progress()`) with a descriptive status message indicating the current step.
- Update the UI frequently enough that the user never perceives the app as stuck or frozen.
- Where possible, show estimated time remaining or a step count (e.g., "Processing 3 of 10 files...").
