# Viva notes: how to explain FloodGuard

For the whole team, in plain English. The test scores are also on the website's
**How it works** page. Simple words in Tamil and English: [team guide](TEAM_GUIDE.md).

**New to this? Learn [Start here](VIVA_START_HERE.md) first:** how to run the site, and the easy questions.

## Say this first (40 seconds)

> FloodGuard is a live AI early-warning system for floods in Ampara, Batticaloa and
> Trincomalee. It watches the rain by satellite, a new picture every 10 minutes. It names the
> villages where flooding is expected today and in the next three days, with the chance for each
> one. When rain starts, it predicts again and sends an alert.
>
> It learned from 12 years of satellite radar pictures that show where water covered the
> land. We added rain, river flow and 35 facts about each place, such as height, soil and
> distance to a river.
>
> Two kinds of AI work together: machine learning and deep learning. We tested them on years
> they had never seen, three days ahead. On 47 dates the system expected flooding in 3 or more
> villages, and on all 47 of them that happened. For a single village, "flooding expected" came
> true 71% of the time.

## Show this (5 minutes)

| | Do this | Say this |
|---|---|---|
| 1 | Double-click `start.bat` | "This one file starts everything. Nobody has to load data by hand." |
| 2 | Point at the first screen | "This line is the answer: the worst day, and in how many villages flooding is expected. The rain under it was measured by satellite a few minutes ago." |
| 3 | Click **Rain now** in the menu | "Rain in each district at this moment, with the time of the picture. Below are the alerts the system has sent by itself." |
| 4 | Scroll to the map, click another day, then **Rain now** on the map | "Red: flooding expected, a chance of 50% or more. Yellow: on alert, 25 to 50%. The map and the list change with the day." |
| 5 | Click a village in the list | "Four days for one village: is flooding expected, how big, the chance, and what to do. And the 13 factors the AI used, three of them live." |
| 6 | Scroll to the rain and river chart | "The weather the AI reads: 30 days of rain and river flow, and the rain expected next." |
| 7 | Scroll to **How far can you trust it?** | "We publish our own test: how often our words came true, how many floods we caught and how many warnings were wrong." |
| 8 | Open **How it works** | "These are all the models we compared, what the forecast depends on, and how it stays live." |

## What happens when you double-click start.bat

1. It checks that Python and its packages are there, and rebuilds the website if its code changed.
2. It starts our server (`backend/app.py`) and opens the browser.
3. The server starts two loops by itself (`backend/forecast.py`). One looks for a new rain picture every
   2 minutes (`core/rain.py`, from NOAA). The other makes the forecast: now, every 3 hours, every 30
   minutes while it rains, and at once when rain starts in a district.
4. The forecast script adds any new satellite flood pictures (`scripts/satellite_update.py`, from Copernicus).
5. It downloads the last 30 days of rain and river flow, and the rain forecast (from Open-Meteo). For the
   last 8 days it averages that rain with what the weather satellites measured.
6. It asks both AI models about 764 villages for 4 days: today and the next 3 (`scripts/live_forecast.py`).
7. It saves the answer in `data/live/`. If something is new, it sends alerts (`backend/alerts.py`).
8. The open website asks the server every 30 seconds and changes by itself. Nobody has to reload it.

Measured on this laptop on 29 December 2026: the site opened after 13 to 17 seconds. The new forecast was
there after 43 seconds. When the site had not run for days it took 140 seconds, because the missed rain
pictures had to be loaded first. So start it once on the morning of the viva.

All sources are free and open. No API keys and no passwords are needed. Only the Telegram alerts need a
key of your own (steps in the [README](../README.md#alerts)).

## What happens when it starts to rain

1. The weather satellites take a picture every 10 minutes. It reaches us about 15 to 20 minutes later.
2. Our server reads the part over the East. Rain has **started** in a district when at least 5% of its
   villages get 1 mm an hour or more, after 6 hours without that.
3. The AI predicts again at once, with the rain that was just measured. That takes one to two minutes.
4. An alert goes out for the district: rain has started, and where flooding is expected, or that none is.
   It pops up on the open site, and goes to browsers with alerts turned on and to the Telegram channel.
5. While it rains, the forecast is made again every 30 minutes. New villages get a new alert.

So an alert usually comes about 25 minutes after the first rain, at the latest after about 40.

## How the AI decides

For each village and day, both models get the same facts:

- the 30 days of rain before that day; days that have not happened yet use the rain forecast
- river flow near the village, and in the Mahaweli river upstream at Manampitiya
- what the last satellite pictures showed: in the village, its ten nearest neighbours, its DS division
  and the whole region
- how often the village flooded before
- 35 facts about the land: height, slope, soil, trees, buildings, distance to rivers and more
- the time of year

| | Machine learning: LightGBM | Deep learning: two-branch network |
|---|---|---|
| How it works | Many small decision trees; each one corrects the mistakes of those before it | One branch (Bi-LSTM) reads the 30 days in order. The other reads the facts about the place. Then they join. We train three copies and average them |
| Reads the weather as | Totals over 1 to 30 days, the wettest day, and how wet the ground still is | A day-by-day story |

**The hybrid** is the average of the two answers: the **chance** that at least 5% of the village's
land goes under water. The words on the site have a fixed meaning:

| Chance | The site says | What happened in the test, 3 days ahead |
|---|---|---|
| 50% or more | Flooding expected | 71% flooded |
| 25 to 50% | On alert | 44% flooded |
| under 25% | No flooding expected | 1.3% flooded |

The **level** is the size of the flood: Medium is 5 to 25% of the village's land, High is 25% or more.

## The 13 factors

The AI uses all 13. Click a village on the site to see its own values.

| | Factor | Where it comes from |
|---|---|---|
| 1 | Rain of the last 7 days | **Live:** weather satellites (NOAA) and the weather model (Open-Meteo) |
| 2 | Rain of the last 30 days | **Live:** the same |
| 3 | Past floods | **Live:** every radar flood picture since 2015 (Copernicus) |
| 4 | Elevation | Copernicus height map |
| 5 | Distance to river | OpenStreetMap |
| 6 | Drainage | Copernicus height map: height above the nearest stream, distance to it, wetness index |
| 7 | Land cover | ESA WorldCover |
| 8 | Soil type | SoilGrids |
| 9 | Plant cover (NDVI) | Sentinel-2 |
| 10 | Surface water (NDWI) | Sentinel-2 |
| 11 | Built-up area | ESA WorldCover |
| 12 | Population density | WorldPop |
| 13 | Roads | OpenStreetMap: distance to a road and road density. No record of road *quality* exists |

It also reads river flow, the last satellite pictures of the village and its neighbours, the time of year,
and more facts about the land, such as slope: 35 land factors in all.

## Numbers to remember

| | |
|---|---|
| Villages with a forecast | 764 of 1,101 |
| Satellite record | January 2015 to December 2026 |
| Examples (one village on one date) | 401,632 in all. 193,688 to make our choices (2019–2023), 103,926 to test (2024 onward) |
| 3 days ahead: dates when it expected flooding in 3 or more villages | 47. On all 47, 3 or more flooded. Over all 160 dates it was 101, so this is not luck |
| 3 days ahead: "flooding expected" came true | 71% of the villages. In December 2026: 52% |
| 3 days ahead: floods caught (expected or on alert) | 46%. In December 2026: 76% |
| 3 days ahead: warnings that were false alarms | 47%. In December 2026: 62% |
| Simple guess (nothing changes after the last picture) | caught 39%, false alarms 64% |

**Do not say "96% accuracy".** It is true, but it means nothing: 97.5% of the test cases are dry,
so a program that always says "no flood" scores 97.5%. Say how many floods were caught and how
many warnings were wrong.

## Questions they may ask

### About the project

**Your proposal is about flood detection and severity. Why is this an early-warning system?**
The proposal already points there. Its abstract promises a dashboard "to support early-warning",
it asks for forecasts 1 to 3 days ahead, and Section 18.2 lists real-time rain and river data as
the next step. We did that step. Official warnings still come from the Disaster Management Centre, 117,
and the site says so on every page.

**Section 12.7 of your proposal says you will label it a research prototype. Why did you not?**
When we wrote that, we planned a dashboard. It now runs live on real data, so "prototype" no longer
describes it. We kept the reason behind that promise: every page says it is not an official warning, we
publish our error rates, and using it to decide about evacuation needs checks and approval by the
Disaster Management Centre.

**What is new here?**
Sri Lankan studies usually do one of two things: forecast a river over time, or map which places
are flood-prone. We join the two, for three districts, village by village. We learn from floods a
satellite really saw, and we publish our error rates.

**How is it different from Google Flood Hub or the Irrigation Department?**
[Flood Hub](https://support.google.com/flood-hub?hl=en) covers Sri Lanka too. It forecasts river
levels at points on rivers, up to 7 days ahead, and it is far bigger than our work. The Irrigation
Department's bulletins follow its river gauges. Ours answers a smaller question: in which villages is
water expected on the land, and with what chance?

**The study you build on (Kurugama 2024) got F1 0.907. Why is yours 0.57?**
They asked: is this place flood-prone, yes or no? We ask: which villages flood on this date, at
three levels? Only about 2 in 100 of our cases are floods, and F1 drops when the event is rare, so
the two numbers cannot be compared directly. AUC suffers less from that: theirs is 0.970, ours is
0.960.

### About the data

**Is any data synthetic?**
No. The Kaggle dataset named in our proposal marks every row as synthetic, so we removed it. Floods
are observed by satellite radar. Rain and river flow are estimates from weather and river models,
not gauge readings. We could not get gauge records, and the site says so.

**Is it really live?**
Yes. The rain over the East is a new satellite picture every 10 minutes, and the site shows its time. The
forecast is made again every 3 hours, every 30 minutes while it rains, and at once when rain starts. The
radar that sees the floods passes only every few days (5, 10, 17, 22 and 29 December), so on the days
between, the AI works from its last picture.

**Is anything on the site not live?**
The land: height, soil, rivers and roads do not change from day to day. And the flood record since 2015, because
it is a record; each new radar picture adds to it.

**How do you measure rain from space?**
Weather satellites see how cold and thick the clouds are, in infrared light. NOAA turns that into mm an hour
([Enterprise Rain Rate](https://registry.opendata.aws/noaa-ghe/)). It is an estimate, so we checked it
against the rain gauges at three weather stations (Batticaloa, Trincomalee and Pottuvil) on 26 days of
December 2026. The gauges had 1,624 mm in all, the satellites 1,663, the weather model 1,232. Day by day the
satellites followed the gauges better than the model did (correlation 0.88 against 0.70).

**Does that measured rain make the forecast better?**
A little, and only for the next day. We forecast the floods of two seasons again (November–December 2025 and
December 2026: 13 satellite dates, 1,012 flooded villages), with models that had learned only from the years
before. In the evening, for the next day, false alarms fell from 413 to 351, and the floods caught from 555
to 534. Two and three days ahead it made no real difference: there, the rain that has not fallen yet decides.
We use it because the weather model sometimes misses a storm that is already falling, and the satellites see
it. The table is on **How it works**, the test is `scripts/check_measured_rain.py`.

**Why do you average the two kinds of rain?**
The AI learned from the weather model's rain, so it expects amounts on that scale. Used as they are, the
satellites' amounts made the forecast worse. So we first bring them to the model's scale, and then take the
average. A fixed correction does not work: the model had more rain than the satellites in 2025, and less in
December 2026.

**Did you use the clouds and the wetness of the soil?**
The clouds, yes: the satellites work out the rain from them. The soil, indirectly: the AI knows the soil type,
and it works out how wet the ground still is from the last 30 days of rain. Measured soil wetness, humidity, wind and air
pressure are free to get too. We have not added them, because each one must first be tested.

**Why do 337 villages have no forecast?**
Radar cannot see water under thick trees or between buildings. Where too little land is visible, we
show "No AI forecast" instead of guessing.

### About the AI

**Can you say for sure that a village will flood?**
No forecast can, not even the weather service's. So our words have a fixed meaning, and we tested how
often each one came true (table above). The [UK flood service](https://check-for-flooding.service.gov.uk/what-to-do-in-a-flood)
works the same way: a flood warning means "flooding is expected", a flood alert means "flooding is possible".

**Has the live system been right so far?**
One check so far, on the site under **Checked against the satellite**. On 29 December the satellite saw 9 flooded
villages. The forecast of two days before had warned 8 of them. It had also warned 15 villages that stayed
dry. One date proves little; that is why we show the test on 160 dates next to it.

**Show us a forecast that went wrong.**
22 December 2026. Three days before, the AI expected flooding in 72 villages, and 20 of them flooded. The
reason was the rain: the weather forecast promised about 100 mm at Kalmunai and Batticaloa for 19 to 21
December, and only about 30 mm fell. When we give the same AI the rain that really fell, it expects 14
villages, and 13 of them flooded. This is also why the site makes a new forecast every 3 hours: one day
ahead it was down to 23 villages, and 15 flooded.

**How did you make it more accurate?**
We looked at where it was wrong and tried each idea on 2019–2023, always on years the model had not
learned from. Three things helped. It now sees more of what the satellite saw: the village's last
pictures, its neighbours, its DS division and the region. It reads the rain over more periods. And we use
smaller, more careful trees, and three networks averaged instead of one. On 2024–2026, three days ahead,
false alarms fell from 57% to 47% of the warnings. Giving as many warnings as before, it would catch 54% of
the floods instead of 49%. On the site it warns less often, so it catches 46%. What did not help: rain for 89
smaller areas, matching similar weather in the past, and a rule that more rain can never lower the chance.

**Is it AI, or rules you wrote?**
Trained models. Nobody wrote a rule like "over 100 mm means High". An early version of the site had
a hand-made risk score, and we removed it.

**What is a Bi-LSTM?**
A network that reads a list of days in order and remembers what matters. "Bi" means it reads the 30
days forwards and backwards. It never sees the day it is predicting.

**Is deep learning really needed?**
Only a little, and we say so. On the years we chose on (2019–2023) the two together score 0.426 and
LightGBM alone 0.417 (PR-AUC: how well flooded villages come out above dry ones). On the test years
they are level: 0.501 and 0.506. A gap that small can be luck. The network alone scores 0.455. We keep it
because it reads the rain day by day, the "temporal" half of our title, and the two together are as good as
the best single model in both periods.

**The proposal says a stacking model. Where is it?**
We built that too: LightGBM and Bi-LSTM joined by Logistic Regression. It scored lower (PR-AUC
0.426 against 0.501), so we kept the average. The proposal allows "an equivalent fusion layer".

**How do you know the test is fair?**
Each year was predicted by models that had learned only from the years before it. For each past day we
used only the satellite pictures from before it, and the rain forecast that was really published then.
We made all our choices on 2019–2023 and then tested on 2024–2026. The models on the site have
learned from every picture up to 22 December 2026.

**Why so many false alarms?**
Floods are rare: about 2 in 100 cases. 54% of our false alarms were near misses: a village
within 5 km was flooded that day. The simple guess does worse, with 64% false alarms. We also only know
the truth when the satellite passes, so a flood that came and drained between two passes counts as a
false alarm.

**Can we trust the chance?**
We checked it on 2024–2026, three days ahead. When it said about 78%, a flood followed 86% of the
time. When it said 59%, it was 65%. When it said 36%, it was 44%. So its chances are a little too low, not too high.

**What matters most to the forecast?**
We mix up one kind of input at a time and measure how much skill is lost (on 2026). Most important is
what the last satellite pictures showed of the village itself. Then the rain of the last 30 days, then the
land, then how often the village flooded before. River flow and the time of year add little. The
neighbours' pictures helped on 2019–2023, but not in 2026.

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
It gives no water depth. Three days ahead it misses 54% of the floods. It cannot see towns and forest. Rain
comes from the nearest of six towns, so a small local storm can be missed. It works only while our
computer is on and has internet.

**How would people get the warning?**
Today: on the site, as a browser notification, and in a private Telegram channel for the team. The public
would need two more things: a server that is always on, and the Disaster Management Centre's agreement.
A wrong alert to thousands of people does harm.

**Would you let people depend on it?**
No. It is good for getting ready early, not for deciding whether to stay or leave. That would need
river gauges, field checks and the Disaster Management Centre's approval.

**What if there is no internet?**
The site still opens and shows the last saved forecast with the time it was made. When that forecast
is too old, the site says it is out of date instead of showing it.

**What would you do next?**
Add the Irrigation Department's river gauge readings, get rain for more points, test soil wetness and
other weather readings, check results with people in the villages, add Tamil and Sinhala, and send alerts
by SMS with the DMC's approval.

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
| Place and time features | Done. 35 land factors; rain totals over 1 to 30 days; 30-day sequences; what the satellite saw last in the village, its neighbours and the region |
| Machine-learning baselines | Done. Logistic Regression, Random Forest, LightGBM, XGBoost, and an ANN |
| LSTM / Bi-LSTM forecasts, 1–3 days | Done. River flow NSE 0.91 / 0.79 / 0.69. Rain was no better than the seasonal average, so the live system uses the weather service's rain forecast |
| Hybrid, compared with the single models | Done. Best of the nine models on 2019–2023; level with LightGBM alone on 2024–2026 |
| Severity thresholds and rare classes | Done. Low / Medium / High. Floods are rare, so they count more while the networks learn |
| Tests on unseen places and years | Done. A whole unseen district is harder: macro-F1 falls from 0.67 to 0.53–0.59 |
| SHAP and partial dependence | Done for the severity map. Partial dependence (six land factors) and the VIF check (FR-06) are in the report, Sections 5.3.3 and 3.5.2. The live forecast is explained by groups of inputs instead |

## Before the viva

- [ ] **Open the site every day until the viva**, with internet, for about a minute. It saves each
      forecast and compares it with the next satellite picture by itself, under **Checked against the
      satellite**. The first real result is there (29 December). If the satellite keeps its December rhythm,
      the next one comes around 3 January.
- [ ] Tell the supervisor now that the word "prototype" from Section 12.7 is gone, and why.
- [ ] Use the laptop where it already works. On a new one, the first start downloads a lot.
- [ ] On the day, start it 5 minutes early. No Wi-Fi in the hall? Use a phone hotspot.
- [ ] Keep the black window open. Closing it stops the site.
- [ ] If it says the port is in use, the site is already running: open http://127.0.0.1:8000.
