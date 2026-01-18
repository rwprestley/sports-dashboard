#!/bin/bash

# Create the folder explicitly
mkdir -p /home/appuser/playwright-browsers

# Tell Playwright to install browsers into this specific, persistent folder
export PLAYWRIGHT_BROWSERS_PATH=/home/appuser/playwright-browsers

# Install chromium and the headless-shell (needed by sofascore-wrapper)
python -m playwright install chromium