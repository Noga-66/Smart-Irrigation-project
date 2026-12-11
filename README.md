# SmartIrrigate AI - dashboard

## Run
1. `pip install -r requirements.txt`
2. Put these next to `app.py` (or upload the CSV in the sidebar):
   - `POWER_Point_Daily_20230101_20251231_030d33N_031d22E_LST.csv` (NASA POWER daily, unmodified)
   - the `results_300/` and `results_3000/` folders from the notebook (optional, needed for the Results tab, tuned settings and the schedule's algorithm choice)
3. `streamlit run app.py` from this folder.

## What it does
- `core.py`: the notebook's pipeline (ETo, soil water, fuzzy priority, six optimisers). The optimiser and pipeline functions match the notebook.
- `app.py`: pages for the dashboard. The data is checked first; if a check fails (for example -999 values), the dashboard stops, the same as the notebook does.
- Irrigation Schedule uses the notebook's rule: the tuned algorithm with the lowest mean test gap, tuned settings, 5 seeds, 3000 evaluations.

live demo(https://smart-irrigation-project-66.streamlit.app/)
