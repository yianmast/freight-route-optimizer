# Freight Route Optimizer

Streamlit prototype for outbound freight from South Chicago. Generate synthetic orders or upload a CSV/XLSX file, choose one of four zones, and compare direct LTL, partial TL, TL, multistop TL and pool-point consolidation.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Upload format

Required columns: `Customer_Name`, `City`, `State`, `ZIP`, `Weight`, `Pallets`, `Cube`, `Cases`. Optional: `Order_ID`, `Latitude`, `Longitude`. Uploaded cities must match the built-in zone locations unless coordinates are provided.

## Notes

This is an approximate, greedy optimizer, not production-grade routing. Distances are great-circle miles multiplied by 1.18. Review assumptions in the app before using estimates for decisions.
