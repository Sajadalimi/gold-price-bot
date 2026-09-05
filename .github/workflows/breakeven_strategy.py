name: XAUUSD Back To Breakeven Daily Analysis

on:
schedule:
- cron: “30 5 * * 1-5”
workflow_dispatch:

permissions:
contents: write

jobs:
analyze-xauusd:
runs-on: ubuntu-latest
timeout-minutes: 20

steps:
  - name: Checkout Repository
    uses: actions/checkout@v4
    with:
      fetch-depth: 0
  - name: Set up Python
    uses: actions/setup-python@v5
    with:
      python-version: "3.11"
  - name: Install Dependencies
    run: |
      python -m pip install --upgrade pip
      pip install -r requirements.txt
  - name: Run XAUUSD Strategy
    env:
      BOT_TOKEN: ${{ secrets.BOT_TOKEN }}
      CHAT_ID: ${{ secrets.CHAT_ID }}
    run: python breakeven_strategy.py
  - name: Commit Strategy History
    run: |
      git config --global user.name "GitHub Actions"
      git config --global user.email "actions@github.com"
      git add strategy_history.json
      git diff --cached --quiet || git commit -m "Update XAUUSD strategy history"
      git push
