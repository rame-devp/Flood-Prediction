# Viva notes: how to explain FloodGuard

For the whole team, in plain English. Every number here is also on the website's
**How it works** page. Simple words in Tamil and English: [team guide](TEAM_GUIDE.md).

## Say this first (40 seconds)

> FloodGuard is an AI early-warning prototype for floods in Ampara, Batticaloa and
> Trincomalee. For each village it says how likely flooding is today and in the next
> three days.
>
> It learned from 12 years of satellite radar pictures that show where water covered the
> land. We added rain, river flow and 35 facts about each place, such as height, soil and
> distance to a river.
>
> Two models work together: one machine learning, one deep learning. We tested them on
> years they had never seen. Three days ahead, the system warned about half of the villages
> that really flooded. In this December's floods it was about three quarters. More than half
> of its warnings are false alarms, so the site shows the chance next to every warning.

## Show this (5 minutes)

| | Do this | Say this |
|---|---|---|
| 1 | Double-click `start.bat` | "This one file starts everything. Nobody has to load data by hand." |
| 2 | Point at the first screen | "This line is the answer: the day with the most warnings, and how many villages." |
| 3 | Click **See the 3-day forecast**, then another day | "Red is High, yellow is Medium. The map and the list change with the day." |
| 4 | Click a village in the list | "Four days for one village: the level, the chance, the last satellite picture, the rain, and what to do." |
| 5 | Scroll to **How far can you trust it?** | "We show our own mistakes: how many floods we caught and how many warnings were wrong." |
| 6 | Open **How it works** | "These are all the models we compared, and what the forecast depends on." |

## What happens when you double-click start.bat

1. It checks that Python and its packages are there, and rebuilds the website if its code changed.
2. It starts our server (`backend/app.py`) and opens the browser.
3. The server starts the forecast by itself, now and every 3 hours (`backend/forecast.py`).
4. The forecast script adds any new satellite flood pictures (`scripts/satellite_update.py`, from Copernicus).
5. It downloads the last 30 days of rain and river flow, and the rain forecast (from Open-Meteo).
6. It asks both AI models about 764 villages for 4 days: today and the next 3 (`scripts/live_forecast.py`).
7. It saves the answer in `data/live/`, and the website shows it.

Measured on 25 December from a clean start: site open after 11 seconds, first forecast after 48.
All sources are free and open. No API keys and no passwords are needed.

## How the AI decides

For each village and day, both models get the same facts:

- the 30 days of rain before that day; days that have not happened yet use the rain forecast
- river flow near the village, and in the Mahaweli river upstream at Manampitiya
- what the last satellite picture showed, and how often the village flooded before
- 35 facts about the land: height, slope, soil, trees, buildings, distance to rivers and more
- the time of year

| | Machine learning: LightGBM | Deep learning: two-branch network |
|---|---|---|
| How it works | Many small decision trees; each one corrects the mistakes of those before it | One branch (Bi-LSTM) reads the 30 days in order. The other reads the facts about the place. Then they join |
| Reads the weather as | Totals over 1, 3, 7 and 30 days | A day-by-day story |

**The hybrid** is the average of the two answers. It gives two things:

- **Level** = how much of the village may go under water. Low: under 5%. Medium: 5 to 25%. High: 25% or more.
- **Chance** = how likely it is that at least 5% goes under water.

So a village can be Medium with a 72% chance: flooding is likely, but probably not on a quarter of its land.

## Numbers to remember

| | |
|---|---|
| Villages with a forecast | 764 of 1,101 |
| Satellite record | January 2015 to December 2026 |
| Examples (one village on one date) | 161,718 to learn from (up to 2021), 54,637 to choose the model (2022–2023), 103,926 to test (2024 onward) |
| 3 days ahead: floods caught | 49%. In December 2026: 76% |
| 3 days ahead: warnings that were false alarms | 57%. In December 2026: 59% |
| Simple guess (nothing changes after the last picture) | caught 39%, false alarms 64% |

**Do not say "96% accuracy".** It is true, but it means nothing: 97.5% of the test cases are dry,
so a program that always says "no flood" scores 97.5%. Say how many floods were caught and how
many warnings were wrong.

## Questions they may ask

### About the project

**Your proposal is about flood detection and severity. Why is this an early-warning system?**
The proposal already points there. Its abstract promises a dashboard "to support early-warning",
it asks for forecasts 1 to 3 days ahead, and Section 18.2 lists real-time rain and river data as
the next step. We did that step. It is still a research prototype, as Section 12.7 requires, and
the site says so on every page. Official warnings come from the Disaster Management Centre, 117.

**What is new here?**
Sri Lankan studies usually do one of two things: forecast a river over time, or map which places
are flood-prone. We join the two, for three districts, village by village. We learn from floods a
satellite really saw, and we publish our error rates.

**How is it different from Google Flood Hub or the Irrigation Department?**
[Flood Hub](https://support.google.com/flood-hub?hl=en) covers Sri Lanka too. It forecasts river
levels at points on rivers, up to 7 days ahead, and it is far bigger than our work. The Irrigation
Department's bulletins follow its river gauges. Ours answers a smaller question: which villages may
have water on the land, and how likely is it?

**The study you build on (Kurugama 2024) got F1 0.907. Why is yours 0.52?**
They asked: is this place flood-prone, yes or no? We ask: which villages flood on this date, at
three levels? Only about 2 in 100 of our cases are floods, and F1 drops when the event is rare, so
the two numbers cannot be compared directly. AUC suffers less from that: theirs is 0.970, ours is
0.950. Their Kappa also fell from 0.813 to 0.460 outside their region. Ours stayed about the same
in divisions it had never seen (0.382 and 0.376).

### About the data

**Is any data synthetic?**
No. The Kaggle dataset named in our proposal marks every row as synthetic, so we removed it. Floods
are observed by satellite radar. Rain and river flow are estimates from weather and river models,
not gauge readings. We could not get gauge records, and the site says so.

**Is it really live?**
Yes. Rain, river flow and the forecast are renewed every 3 hours. The satellite passes only every few
days (5, 10, 17 and 22 December), so on the days between, the forecast works from the last picture.

**Why do 337 villages have no forecast?**
Radar cannot see water under thick trees or between buildings. Where too little land is visible, we
show "No AI forecast" instead of guessing.

### About the AI

**Is it AI, or rules you wrote?**
Trained models. Nobody wrote a rule like "over 100 mm means High". An early version of the site had
a hand-made risk score, and we removed it.

**What is a Bi-LSTM?**
A network that reads a list of days in order and remembers what matters. "Bi" means it reads the 30
days forwards and backwards. It never sees the day it is predicting.

**Is deep learning really needed?**
It helps a little. On the test years LightGBM alone scores 0.291 (CSI, the overlap between warnings
and floods), the deep network 0.266, and the two together 0.297. We picked the average on 2022–2023,
and it was also the best of the nine models on 2024–2026.

**The proposal says a stacking model. Where is it?**
We built that too: LightGBM and Bi-LSTM joined by Logistic Regression. It scored lower (0.261), so we
kept the average. The proposal allows "an equivalent fusion layer".

**How do you know the test is fair?**
The models learned from years up to 2021 and were tested on 2024 to 2026. For each past day we used
only the satellite pictures from before it, and the rain forecast that was really published then. One
fifth of the DS divisions was never used for learning; scores there are about the same.

**Why so many false alarms?**
Floods are rare: about 2 in 100 cases. The simple guess does worse, with 64% false alarms. We also only
know the truth when the satellite passes, so a flood that came and drained between two passes counts
as a false alarm.

**Can we trust the chance?**
We checked it on 2026. When it said about 75%, a flood followed 82% of the time. When it said 35%, it
was 34%. When it said 14%, it was 11%.

**What matters most to the forecast?**
The weather of the last 30 days, then what the last satellite picture showed, then how often the
village flooded before. Among the land facts: how much land drains into the place, tree cover and
cropland.

**Why not ask ChatGPT or Gemini?**
They were not trained on our villages' flood record, and we could not measure how often they are
wrong. Our models are trained and tested on that record.

### About problems and limits

**What was the hardest part?**
Two things. First, the dataset in the proposal turned out to be synthetic, so we rebuilt everything
from satellite data. Second, two satellite dates in 2026 came without their usual quality mask and
showed 2 to 5 times too much land. Our cleaning step trusted them and threw away good pictures. We
found it, compared each picture with the village's typical one instead, and gained a quarter more
examples.

**What can it not do?**
It gives no water depth. It misses about half of the floods. It cannot see towns and forest. Rain
comes from the nearest of six towns, so a small local storm can be missed.

**Would you let people depend on it?**
No. It is good for getting ready early, not for deciding whether to stay or leave. That would need
river gauges, field checks and the Disaster Management Centre's approval.

**What if there is no internet?**
The site still opens and shows the last saved forecast with the time it was made. When that forecast
is too old, the site says it is out of date instead of showing it.

**What would you do next?**
Add river gauge readings, get rain for more points, check results with people in the villages, add
Tamil and Sinhala, and send alerts by SMS with the DMC's approval.

**Did you use AI tools to build it?**
Yes, say so plainly. An AI coding assistant (Claude) wrote much of the code and helped draft the
documents. The team chose the problem, the area and the data, insisted on real data, and reviewed and
tested the results. Everyone should give the same answer, and it must match section 8 of the report.

**What did you do yourself?**
Each member: prepare two true sentences about your own part, and one thing you can show.

## The proposal's objectives

| Objective | Status |
|---|---|
| Flood, rain, river and map data for the three districts | Done. River gauges were not available, so river flow is modelled (GloFAS) |
| Place and time features | Done. 35 land factors; rain over 1, 3, 7 and 30 days; 30-day sequences |
| Machine-learning baselines | Done. Logistic Regression, Random Forest, LightGBM, XGBoost, and an ANN |
| LSTM / Bi-LSTM forecasts, 1–3 days | Done. River flow NSE 0.91 / 0.79 / 0.69. Rain was no better than the seasonal average, so the live system uses the weather service's rain forecast |
| Hybrid, compared with the single models | Done. Best of the nine models on 2024–2026 |
| Severity thresholds and rare classes | Done. Low / Medium / High with class weights |
| Tests on unseen places and years | Done. A whole unseen district is harder: macro-F1 falls from 0.67 to 0.53–0.59 |
| SHAP and partial dependence | SHAP done. **Partial-dependence plots and the VIF check (FR-06) are not done yet** |

## Before the viva

- [ ] **Open the site every day until the viva**, with internet, for about a minute. It saves each
      forecast and compares it with the next satellite picture by itself, under **Checked against the
      satellite**. If the satellite keeps its December rhythm, the next pictures come around 29 December
      and 3 January, so you can show real results.
- [ ] Use the laptop where it already works. On a new one, the first start downloads a lot.
- [ ] On the day, start it 5 minutes early. No Wi-Fi in the hall? Use a phone hotspot.
- [ ] Keep the black window open. Closing it stops the site.
- [ ] If it says the port is in use, the site is already running: open http://127.0.0.1:8000.
