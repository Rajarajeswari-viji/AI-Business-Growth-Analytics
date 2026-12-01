# AI-Driven Business Growth and Market Potential Analytics

A beginner-friendly Streamlit and machine-learning mini project for clothing retail analytics.

## Features
- Revenue, profit, units sold and profit-margin KPIs
- Monthly revenue trend
- Revenue by clothing category and region
- Top-selling products
- Random Forest monthly revenue forecast
- Basic rule-based business growth suggestions
- Optional CSV upload

## Dataset
The included `dataset/clothing_sales.csv` is synthetic sample data for demonstration. It is not real market research.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL shown in the terminal.

## Deploy free using Streamlit Community Cloud
1. Upload this repository to GitHub.
2. Sign in to Streamlit Community Cloud using GitHub.
3. Create an app, select this repository, branch `main`, and main file `app.py`.
4. Deploy.

## CSV columns required
`date, product, category, region, units_sold, unit_price, unit_cost, revenue, profit, marketing_spend`

## Limitations
The included data is synthetic. The forecast is a simple educational baseline, not a guaranteed prediction. Use verified business data and evaluate the model before making real decisions.
