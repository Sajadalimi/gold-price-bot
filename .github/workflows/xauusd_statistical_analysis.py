name: Gold Statistical Analysis to Telegram

on:
  schedule:
    - cron: "30 8 * * *"  # 12:00 ظهر ایران (UTC+3:30) = 08:30 UTC
  workflow_dispatch: {}

jobs:
  send-analysis:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Run script
        env:
          BOT_TOKEN: ${{ secrets.BOT_TOKEN }}
          CHAT_ID: ${{ secrets.CHAT_ID }}
        run: python xauusd_statistical_analysis.py
